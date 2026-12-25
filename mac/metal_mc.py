"""MC-StaticLock (mc_staticlock.py) in Metal: steadies the invented fine detail of a render on surfaces that move. Same maths and the
same interface as mc_staticlock.MCCore.

Per frame: Lucas-Kanade flow between neighbouring SOURCE frames in both directions (4 levels, 4 steps each), flows to the +-4 frames
around by following them, a gate per neighbour and source pixel (there and back again < 1 px, source difference, the render's own coarse
structure), then the gated mean of the neighbours' fine luma detail, moved to this frame. Flow fields are float2 per source pixel."""
import functools, math
import torch
from metal_kernels import _lib, ints

U8 = torch.uint8
_kept = {}


def kept(name, *parts):
    """zeroed buffers [(shape, type), ...] that every shot of a render uses again, cut from one block of memory. PyTorch reserves memory by
    the gigabyte and gives a gigabyte back once nothing in it is in use: buffers made anew at every cut, between short-lived ones, kept
    several of them occupied. forget() at the end of the render"""
    size = lambda s, t: -(-math.prod(s) * t.itemsize // 256) * 256
    n = sum(size(*p) for p in parts); b = _kept.get(name)
    if b is None or len(b) != n: _kept.pop(name, None); b = _kept[name] = torch.empty(n, dtype=U8, device="mps")
    b.zero_(); at, out = 0, []
    for s, t in parts: out.append(b[at:at + math.prod(s) * t.itemsize].view(t).view(s)); at += size(s, t)
    return out


def forget(): _kept.clear()

_COMMON = r"""
#include <metal_stdlib>
using namespace metal;
#define P3 uint3 p [[thread_position_in_grid]]
// picture p of size s = (w, h) at position c, clamped to the border
template <typename T, typename P> inline T bil(P p, float2 c, int2 s) {
    c = clamp(c, float2(0), float2(s - 1)); int2 i = int2(c); float2 f = c - float2(i);
    int x1 = min(i.x + 1, s.x - 1), r0 = i.y * s.x, r1 = min(i.y + 1, s.y - 1) * s.x;
    return mix(mix(T(p[r0 + i.x]), T(p[r0 + x1]), f.x), mix(T(p[r1 + i.x]), T(p[r1 + x1]), f.x), f.y);
}
// the four source pixels behind output pixel o (F.interpolate, bilinear, align_corners=False); k = source / output size
struct Up { int4 o; float2 f; };
inline Up up(int2 o, float2 k, int2 s) {
    float2 c = max((float2(o) + 0.5f) * k - 0.5f, 0.0f); int2 i = int2(c), j = min(i + 1, s - 1);
    return {int4(i.y * s.x + i.x, i.y * s.x + j.x, j.y * s.x + i.x, j.y * s.x + j.x), c - float2(i)};
}
template <typename T, typename P> inline T at(P p, Up u) {
    return mix(mix(T(p[u.o.x]), T(p[u.o.y]), u.f.x), mix(T(p[u.o.z]), T(p[u.o.w]), u.f.x), u.f.y);
}
"""

# separable Gaussian, border repeated; R = radius
_BLUR = _COMMON + r"""
#define ARGS(T) device const T* X [[buffer(0)]], device T* Y [[buffer(1)]], device const float* k [[buffer(2)]], device const int* s [[buffer(3)]], P3
template <typename T> inline T row(device const T* X, device const float* k, int w, int x) {
    T a = 0; for (int t = -R; t <= R; t++) a += k[t + R] * X[clamp(x + t, 0, w - 1)]; return a;
}
template <typename T> inline T col(device const T* X, device const float* k, int w, int h, int y) {
    T a = 0; for (int t = -R; t <= R; t++) a += k[t + R] * X[clamp(y + t, 0, h - 1) * w]; return a;
}
kernel void h1(ARGS(float)) { int o = (p.z * s[1] + p.y) * s[0]; Y[o + p.x] = row(X + o, k, s[0], p.x); }
kernel void h2(ARGS(float2)) { int o = (p.z * s[1] + p.y) * s[0]; Y[o + p.x] = row(X + o, k, s[0], p.x); }
kernel void v1(ARGS(float)) { int o = p.z * s[1] * s[0] + p.x; Y[o + p.y * s[0]] = col(X + o, k, s[0], s[1], p.y); }
kernel void v2(ARGS(float2)) { int o = p.z * s[1] * s[0] + p.x; Y[o + p.y * s[0]] = col(X + o, k, s[0], s[1], p.y); }
// second half of the luma split: L = low-pass; H = Y - L and L again in half precision for the merge of other frames
kernel void split(device const float* T [[buffer(0)]], device const float* Y [[buffer(1)]], device const float* k [[buffer(2)]], device const int* s [[buffer(3)]],
                  device float* L [[buffer(4)]], device half* Hh [[buffer(5)]], device half* Lh [[buffer(6)]], P3) {
    int i = p.y * s[0] + p.x; float l = col(T + p.x, k, s[0], s[1], p.y); L[i] = l; Hh[i] = half(Y[i] - l); Lh[i] = half(l);
}
// gate: X.x = source difference (blurred here), X.y = 1 where there-and-back agrees
kernel void gate_h(ARGS(float2)) { int o = (p.z * s[1] + p.y) * s[0]; Y[o + p.x] = float2(row(X + o, k, s[0], p.x).x, X[o + p.x].y); }
kernel void gate_v(device const float2* X [[buffer(0)]], device float* W [[buffer(1)]], device const float* k [[buffer(2)]], device const int* s [[buffer(3)]],
                   constant float& itau [[buffer(4)]], P3) {
    int o = p.z * s[1] * s[0] + p.x, i = o + p.y * s[0]; float g = saturate(1.0f - col(X + o, k, s[0], s[1], p.y).x * 255.0f * itau); W[i] = X[i].y * g * g;
}
// one Lucas-Kanade step, after the warp: products of the gradients, blurred along the rows ...
#define G 32
kernel void lk_h(device const float* A0 [[buffer(0)]], device const float* A1 [[buffer(1)]], device const float* B [[buffer(2)]], device float* S [[buffer(3)]],
                 device const float* k [[buffer(4)]], device const int* s [[buffer(5)]], uint3 g [[threadgroup_position_in_grid]], uint l [[thread_index_in_threadgroup]]) {
    threadgroup float4 q[G + 2 * R]; threadgroup float r[G + 2 * R];
    int w = s[0], h = s[1], y = g.y; if (y >= h) return;
    device const float* A = (g.z ? A1 : A0) + y * w; device const float* b = B + (g.z * h + y) * w;
    int up = y > 0 ? -w : 0, dn = y < h - 1 ? w : 0;
    for (int i = l; i < G + 2 * R; i += G) {
        int x = clamp(int(g.x) * G + i - R, 0, w - 1), x0 = max(x - 1, 0), x1 = min(x + 1, w - 1);
        float gx = ((A[x1] + b[x1]) * 0.5f - (A[x0] + b[x0]) * 0.5f) * 0.5f, gy = ((A[x + dn] + b[x + dn]) * 0.5f - (A[x + up] + b[x + up]) * 0.5f) * 0.5f, t = b[x] - A[x];
        q[i] = float4(gx * gx, gx * gy, gy * gy, gx * t); r[i] = gy * t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int x = int(g.x) * G + int(l); if (x >= w) return;
    float4 a = 0; float c = 0; for (int t = 0; t <= 2 * R; t++) { a += k[t] * q[l + t]; c += k[t] * r[l + t]; }
    device float* o = S + ((g.z * h + y) * w + x) * 5; o[0] = a.x; o[1] = a.y; o[2] = a.z; o[3] = a.w; o[4] = c;
}
// ... then along the columns, and the 2x2 system solved
kernel void lk_v(device const float* S [[buffer(0)]], device float2* U [[buffer(1)]], device const float* k [[buffer(2)]], device const int* s [[buffer(3)]], P3) {
    int w = s[0], h = s[1], b = p.z * h * w + p.x; float4 a = 0; float yt = 0;
    for (int t = -R; t <= R; t++) { device const float* o = S + (b + clamp(int(p.y) + t, 0, h - 1) * w) * 5; a += k[t + R] * float4(o[0], o[1], o[2], o[3]); yt += k[t + R] * o[4]; }
    float reg = 1e-4f, xx = a.x + reg, yy = a.z + reg, det = xx * yy - a.y * a.y;
    U[b + p.y * w] += clamp(float2(-yy * a.w + a.y * yt, a.y * a.w - xx * yt) / det, -2.0f, 2.0f);
}
"""

_MC = _COMMON + r"""
kernel void half_size(device const float* X [[buffer(0)]], device float* Y [[buffer(1)]], device const int* s [[buffer(2)]], P3) {
    int i = p.y * 2 * s[0] + p.x * 2; Y[p.y * (s[0] / 2) + p.x] = (X[i] + X[i + 1] + X[i + s[0]] + X[i + s[0] + 1]) * 0.25f;
}
kernel void lk_warp(device const float* A0 [[buffer(0)]], device const float* A1 [[buffer(1)]], device const float2* U [[buffer(2)]], device float* B [[buffer(3)]],
                    device const int* s [[buffer(4)]], P3) {
    int i = (p.z * s[1] + p.y) * s[0] + p.x; B[i] = bil<float>(p.z ? A0 : A1, float2(p.xy) + U[i], int2(s[0], s[1]));
}
kernel void flow_up(device const float2* X [[buffer(0)]], device float2* Y [[buffer(1)]], device const int* s [[buffer(2)]], P3) {
    int2 a = int2(s[0], s[1]), b = int2(s[2], s[3]); Y[(p.z * b.y + p.y) * b.x + p.x] = 2.0f * at<float2>(X + p.z * a.x * a.y, up(int2(p.xy), float2(a) / float2(b), a));
}
// flows t -> t+-1 .. t+-n: follow the flows between neighbours. s: w, h, neighbours ahead, neighbours behind, slots of the steps
kernel void follow(device const float2* F [[buffer(0)]], device const float2* B [[buffer(1)]], device float2* U [[buffer(2)]], device const int* s [[buffer(3)]], P3) {
    int2 z = int2(s[0], s[1]); int hw = z.x * z.y, i = p.y * z.x + p.x, n = p.z ? s[3] : s[2], o = p.z ? s[2] : 0; float2 u = 0;
    for (int d = 0; d < n; d++) { device const float2* S = (p.z ? B : F) + s[4 + o + d] * hw; u = d ? u + bil<float2>(S, float2(p.xy) + u, z) : S[i]; U[(o + d) * hw + i] = u; }
}
// the way back, one step longer: C = K + (previous way back, seen from K)
kernel void back(device const float2* K [[buffer(0)]], device const float2* X [[buffer(1)]], device float2* C [[buffer(2)]], device const int* s [[buffer(3)]], P3) {
    int2 z = int2(s[0], s[1]); int i = p.y * z.x + p.x; float2 k = K[i]; C[i] = s[2] ? k + bil<float2>(X, float2(p.xy) + k, z) : k;
}
// s: w, h, slot of frame t, slots of its neighbours
kernel void gate(device const float2* U [[buffer(0)]], device const float2* C [[buffer(1)]], device const float* raw [[buffer(2)]], device float2* G [[buffer(3)]],
                 device const int* s [[buffer(4)]], constant float& fb [[buffer(5)]], P3) {
    int2 z = int2(s[0], s[1]); int hw = z.x * z.y, i = p.y * z.x + p.x, j = p.z * hw; float2 u = U[j + i], c = float2(p.xy) + u;
    G[j + i] = float2(abs(raw[s[2] * hw + i] - bil<float>(raw + s[3 + p.z] * hw, c, z)), length(u + bil<float2>(C + j, c, z)) < fb ? 1.0f : 0.0f);
}
// s: w, h, W, H, neighbours, slots of the neighbours
#define SIZES int2 z = int2(s[0], s[1]), Z = int2(s[2], s[3]), q = Z / 4; int hw = z.x * z.y, HW = Z.x * Z.y; float2 k = float2(z) / float2(Z), m = float2(Z) / float2(z);
// mean over 4x4 output pixels of |L_t - L_neighbour, moved|
kernel void mismatch(device const float2* U [[buffer(0)]], device const half* Lh [[buffer(1)]], device const float* L [[buffer(2)]], device float* E [[buffer(3)]],
                     device const int* s [[buffer(4)]], P3) {
    SIZES device const half* N = Lh + s[5 + p.z] * HW; device const float2* V = U + p.z * hw; float a = 0;
    for (int d = 0; d < 16; d++) { int2 o = int2(p.xy) * 4 + int2(d & 3, d >> 2); a += abs(L[o.y * Z.x + o.x] - bil<float>(N, float2(o) + at<float2>(V, up(o, k, z)) * m, Z)); }
    E[(p.z * q.y + p.y) * q.x + p.x] = a / 16.0f;
}
inline float4 cubic(float t) {                                                // PyTorch's bicubic weights (A = -0.75) for -1, 0, 1, 2
    const float A = -0.75f; float a = t + 1, c = 1 - t, d = 2 - t;
    return float4(((A * a - 5 * A) * a + 8 * A) * a - 4 * A, ((A + 2) * t - (A + 3)) * t * t + 1, ((A + 2) * c - (A + 3)) * c * c + 1, ((A * d - 5 * A) * d + 8 * A) * d - 4 * A);
}
// gated mean of the fine detail (M.x) and the sum of the weights (M.y)
kernel void merge(device const float2* U [[buffer(0)]], device const float* W [[buffer(1)]], device const float* E [[buffer(2)]], device const half* Hh [[buffer(3)]],
                  device const float* Y [[buffer(4)]], device const float* L [[buffer(5)]], device float2* M [[buffer(6)]], device const int* s [[buffer(7)]],
                  constant float& itl [[buffer(8)]], P3) {
    SIZES int2 o = int2(p.xy); int i = o.y * Z.x + o.x; Up a = up(o, k, z), e = up(o, float2(q) / float2(Z), q); float2 r = float2(Y[i] - L[i], 1.0f);
    for (int j = 0; j < s[4]; j++) {
        float w = at<float>(W + j * hw, a); if (w <= 0) continue;
        if (itl > 0) { float g = saturate(1.0f - at<float>(E + j * q.x * q.y, e) * itl); w *= g * g; if (w <= 0) continue; }
        float2 c = float2(o) + at<float2>(U + j * hw, a) * m, f = floor(c); int2 b = int2(f); float4 cx = cubic(c.x - f.x), cy = cubic(c.y - f.y);
        int4 x = clamp(b.x + int4(-1, 0, 1, 2), 0, Z.x - 1), y = clamp(b.y + int4(-1, 0, 1, 2), 0, Z.y - 1) * Z.x; device const half* N = Hh + s[5 + j] * HW; float v = 0;
        for (int d = 0; d < 4; d++) v += cy[d] * dot(cx, float4(N[y[d] + x.x], N[y[d] + x.y], N[y[d] + x.z], N[y[d] + x.w]));
        r += float2(w * v, w);
    }
    M[i] = float2(r.x / r.y, r.y);
}
// local contrast back: x min(cap, sqrt(rms5(H_t) / rms5(mean))) where anything was merged; 10-bit luma out
kernel void gain(device const float* Y [[buffer(0)]], device const float* L [[buffer(1)]], device const float2* M [[buffer(2)]], device short* O [[buffer(3)]],
                 device const int* s [[buffer(4)]], constant float& cap [[buffer(5)]], P3) {
    int w = s[2], h = s[3], i = p.y * w + p.x; float2 c = M[i]; float g = 1;
    if (c.y > 1.01f) {
        float2 a = 0;
        for (int d = -2; d <= 2; d++) { int r = clamp(int(p.y) + d, 0, h - 1) * w; for (int e = -2; e <= 2; e++) { int q = r + clamp(int(p.x) + e, 0, w - 1); float2 v = float2(Y[q] - L[q], M[q].x); a += v * v; } }
        a = sqrt(a / 25.0f); g = clamp(sqrt(a.x / (a.y + 0.5f)), 1.0f, cap);
    }
    O[i] = short(clamp(floor(L[i] + c.x * g + 0.5f), 64.0f, 940.0f));
}
"""


@functools.lru_cache(None)
def _gauss(sigma):
    """-> library for this radius, weights"""
    r = max(1, int(math.ceil(3 * sigma))); x = torch.arange(-r, r + 1, dtype=torch.float32); k = torch.exp(-x * x / (2 * sigma * sigma))
    return _lib(_BLUR, R=r), (k / k.sum()).to("mps"), r


def blur(x, sigma):
    """(..., h, w) float32, or (..., h, w, 2) flow fields when the last size is 2"""
    lib, k, _ = _gauss(sigma); two = x.shape[-1] == 2; h, w = x.shape[-3:-1] if two else x.shape[-2:]; n = x.numel() // (h * w * (1 + two))
    t, y, s = torch.empty_like(x), torch.empty_like(x), ints(w, h)
    (lib.h2 if two else lib.h1)(x, t, k, s, threads=(w, h, n)); (lib.v2 if two else lib.v1)(t, y, k, s, threads=(w, h, n))
    return y


def pyramid(x, levels=4):
    p = [x]
    for _ in range(levels - 1):
        h, w = p[-1].shape; y = torch.empty((h // 2, w // 2), device="mps"); _lib(_MC).half_size(p[-1], y, ints(w), threads=(w // 2, h // 2)); p.append(y)
    return p


def flows(P0, P1, P2=None, iters=4):
    """pyramids of two frames -> (2, h, w, 2): flow 0 -> 1 and 1 -> 0, P1(x + u) ~ P0(x). With a third one: 0 -> 1 and 0 -> 2"""
    M = _lib(_MC); B, k, r = _gauss(2.0); u = None
    for a, b, c in zip(P0[::-1], P1[::-1], (P2 or P0)[::-1]):                # flows from a to b and from d to c
        d = a if P2 else b
        h, w = a.shape; s = ints(w, h); g = dict(threads=(w, h, 2))
        if u is None: u = torch.zeros((2, h, w, 2), device="mps")
        else: v = torch.empty((2, h, w, 2), device="mps"); M.flow_up(u, v, ints(u.shape[2], u.shape[1], w, h), **g); u = v
        bw, S = torch.empty((2, h, w), device="mps"), torch.empty((2, h, w, 5), device="mps")
        for _ in range(iters):
            M.lk_warp(c, b, u, bw, s, **g)
            B.lk_h(a, d, bw, S, k, s, threads=(-(-w // 32) * 32, h, 2), group_size=(32, 1, 1))
            B.lk_v(S, u, k, s, **g)
        u = blur(u, 1.0)
    return u


class MCCore:
    """push(lo, y, payload): lo = source luma (h,w) 0..255, y = render luma (H,W) in 10-bit codes (64..940); the frames come out
    `radius` frames later through out(y16 (H,W) int16, payload, None). end(): the rest (at a cut or at the end)"""

    def __init__(self, Hl, Wl, Hh, Wh, out, radius=4, tau=10.0, fb=1.0, sigma_e=3.0, tau_l=12.0, gain_cap=1.3, sigma_hf=2.5):
        self.lo, self.hi, self.out, self.R = (Hl, Wl), (Hh, Wh), out, radius
        self.tau, self.fb, self.sigma_e, self.tau_l, self.gain_cap, self.sigma_hf = tau, fb, sigma_e, tau_l, gain_cap, sigma_hf
        n = self.R2 = 2 * radius + 2; f4, f2 = torch.float32, torch.half
        self.raw, self.fwd, self.bwd, self.Y, self.L, self.Hh, self.Lh = kept("moving", ((n, Hl, Wl), f4), ((n, Hl, Wl, 2), f4), ((n, Hl, Wl, 2), f4),
                                                                              ((n, Hh, Wh), f4), ((n, Hh, Wh), f4), ((n, Hh, Wh), f2), ((n, Hh, Wh), f2))
        self.stats, self.frames, self.n_in, self.n_out, self.pay, self.pyr = torch.zeros((), device="mps"), 0, 0, 0, {}, None

    def push(self, lo, y, payload):
        j, (H, W) = self.n_in, self.hi; sl = j % self.R2; lib, k, _ = _gauss(self.sigma_hf); s = ints(W, H)
        torch.div(lo.float(), 255, out=self.raw[sl]); self.Y[sl] = y; t = torch.empty((H, W), device="mps")
        lib.h1(self.Y[sl], t, k, s, threads=(W, H, 1)); lib.split(t, self.Y[sl], k, s, self.L[sl], self.Hh[sl], self.Lh[sl], threads=(W, H))
        p = pyramid(blur(self.raw[sl], 1.2))
        if j: u = flows(self.pyr, p); self.fwd[(j - 1) % self.R2] = u[0]; self.bwd[sl] = u[1]
        self.pyr = p; self.pay[j] = payload; self.n_in += 1
        while self.n_in - 1 - self.n_out >= self.R: self._emit(self.n_out)

    def end(self):
        while self.n_out < self.n_in: self._emit(self.n_out)
        self.n_in = self.n_out = 0; self.pyr = None

    def _emit(self, t):
        R, (h, w), (H, W), M = self.R, self.lo, self.hi, _lib(_MC); sl = lambda k: k % self.R2; c = sl(t)
        kp = [k for k in range(t + 1, t + R + 1) if k < self.n_in]; km = [k for k in range(t - 1, t - R - 1, -1) if k >= 0]; n = len(kp) + len(km)
        self.n_out += 1; self.frames += 1
        if not n: self.out(self.Y[c].round().clamp(64, 940).to(torch.int16), self.pay.pop(t), None); return
        new = lambda *s: torch.empty(s, device="mps"); g = dict(threads=(w, h, n))
        U, C, G, T, Wg = new(n, h, w, 2), new(n, h, w, 2), new(n, h, w, 2), new(n, h, w, 2), new(n, h, w)
        M.follow(self.fwd, self.bwd, U, ints(w, h, len(kp), len(km), *(sl(k - 1) for k in kp), *(sl(k + 1) for k in km)), threads=(w, h, 2))
        for i, k in enumerate(kp + km):
            M.back((self.bwd if k > t else self.fwd)[sl(k)], C[max(i - 1, 0)], C[i], ints(w, h, int(abs(k - t) > 1)), threads=(w, h))
        ks = [sl(k) for k in kp + km]; M.gate(U, C, self.raw, G, ints(w, h, c, *ks), self.fb, **g)
        B, k, _ = _gauss(self.sigma_e); s = ints(w, h); B.gate_h(G, T, k, s, **g); B.gate_v(T, Wg, k, s, 1 / self.tau, **g)
        self.stats += Wg.mean() * n / (2 * R)
        s = ints(w, h, W, H, n, *ks); E = Wg; itl = 0.0
        if self.tau_l > 0:
            E = new(n, H // 4, W // 4); M.mismatch(U, self.Lh, self.L[c], E, s, threads=(W // 4, H // 4, n)); E = blur(E, 0.5)
            itl = 1 / self.tau_l
        D = new(H, W, 2); y = torch.empty((H, W), device="mps", dtype=torch.int16)
        M.merge(U, Wg, E, self.Hh, self.Y[c], self.L[c], D, s, itl, threads=(W, H)); M.gain(self.Y[c], self.L[c], D, y, s, self.gain_cap, threads=(W, H))
        self.out(y, self.pay.pop(t), None)

    def lock_weight(self):
        """mean share of the neighbours accepted"""
        return float(self.stats) / max(1, self.frames)
