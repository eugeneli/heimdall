"""The post chain (fast_recavsr.py, hybrid_recavsr.Fixer) as fused Metal kernels: source upscale, tone anchor, static lock, halo
clamp + chroma anchor + grain + 10-bit planes. Same maths as the shared plain PyTorch versions."""
import torch
from metal_kernels import _lib, ints
from metal_mc import _COMMON, forget, kept          # noqa: F401

W16 = 16                                          # frames of the static lock's window (fast_recavsr.SL_W)

_SRC = _COMMON + r"""
typedef device const packed_uchar3* U3;
// ---- source upscale: rows of two banded resampling matrices, TX / TY taps. X [h, w, 3] -> T [h, W] -> Y [3, H, W]
#ifdef TX
kernel void band_h(U3 X [[buffer(0)]], device packed_float3* T [[buffer(1)]], device const int* at [[buffer(2)]], device const float* k [[buffer(3)]], device const int* s [[buffer(4)]], P3) {
    float3 a = 0; U3 x = X + p.y * s[0] + at[p.x]; for (int i = 0; i < TX; i++) a += k[p.x * TX + i] * float3(uchar3(x[i]));
    T[p.y * s[1] + p.x] = a;
}
kernel void band_v(device const packed_float3* T [[buffer(0)]], device uchar* Y [[buffer(1)]], device const int* at [[buffer(2)]], device const float* k [[buffer(3)]], device const int* s [[buffer(4)]], P3) {
    float3 a = 0; device const packed_float3* t = T + at[p.y] * s[1] + p.x; for (int i = 0; i < TY; i++) a += k[p.y * TY + i] * float3(t[i * s[1]]);
    uchar3 v = uchar3(rint(clamp(a, 0.0f, 255.0f))); int i = p.y * s[1] + p.x, n = s[1] * s[2]; Y[i] = v.x; Y[i + n] = v.y; Y[i + 2 * n] = v.z;
}
#endif
// ---- tone anchor: s - x at a quarter of the size, blurred, comes back on x. s: W, H
#define CHW(X, i, n) float3(X[i], X[(i) + (n)], X[(i) + 2 * (n)])
#ifdef XT
kernel void tone_down(device const XT* X [[buffer(0)]], device const uchar* S [[buffer(1)]], device float4* D [[buffer(2)]], device const int* s [[buffer(3)]], P3) {
    int n = s[0] * s[1]; float3 a = 0;
    for (int d = 0; d < 16; d++) { int i = (p.y * 4 + (d >> 2)) * s[0] + p.x * 4 + (d & 3); a += CHW(S, i, n) / 127.5f - 1.0f - CHW(X, i, n); }
    D[p.y * (s[0] / 4) + p.x] = float4(a / 16.0f, 0);
}
kernel void tone_up(device const XT* X [[buffer(0)]], device const float4* D [[buffer(1)]], device OT* O [[buffer(2)]], device const int* s [[buffer(3)]], constant float& k [[buffer(4)]], P3) {
    int n = s[0] * s[1], i = p.y * s[0] + p.x; int2 q = int2(s[0], s[1]) / 4;
    float3 v = CHW(X, i, n) + k * at<float4>(D, up(int2(p.xy), float2(q) / float2(s[0], s[1]), q)).xyz;
#if BYTES
    v = rint((clamp(v, -1.0f, 1.0f) + 1.0f) * 127.5f);
#endif
    O[i] = OT(v.x); O[i + n] = OT(v.y); O[i + 2 * n] = OT(v.z);
}
#endif
// 1-D weighted sum of 2 r + 1 values along the rows (step 1) or columns, border repeated. s: w, h, r, columns?
template <typename T> inline T line(device const T* X, device const float* k, device const int* s, int2 p) {
    int r = s[2]; T a = 0; for (int t = -r; t <= r; t++) a += k[t + r] * (s[3] ? X[clamp(p.y + t, 0, s[1] - 1) * s[0] + p.x] : X[p.y * s[0] + clamp(p.x + t, 0, s[0] - 1)]); return a;
}
kernel void line4(device const float4* X [[buffer(0)]], device float4* Y [[buffer(1)]], device const float* k [[buffer(2)]], device const int* s [[buffer(3)]], P3) { Y[p.y * s[0] + p.x] = line(X, k, s, int2(p.xy)); }
kernel void line1(device const float* X [[buffer(0)]], device float* Y [[buffer(1)]], device const float* k [[buffer(2)]], device const int* s [[buffer(3)]], P3) { Y[p.y * s[0] + p.x] = line(X, k, s, int2(p.xy)); }

// ---- static lock, at the source's size (w, h). Rings of 16 frames; masks are bytes
#define LOW int w = s[0], h = s[1], x = p.x, y = p.y, i = y * w + x
#define CX(v) clamp(v, 0, w - 1)
#define CY(v) (clamp(v, 0, h - 1) * w)
kernel void luma(U3 X [[buffer(0)]], device float* Y [[buffer(1)]], device const int* s [[buffer(2)]], P3) { LOW; Y[i] = dot(float3(uchar3(X[i])), float3(0.299f, 0.587f, 0.114f)); }
kernel void box4(device const float* Y [[buffer(0)]], device float* L [[buffer(1)]], device const int* s [[buffer(2)]], P3) {
    LOW; float a = 0; for (int d = -1; d < 3; d++) { int r = CY(y + d); for (int e = -1; e < 3; e++) a += Y[r + CX(x + e)]; } L[i] = a / 16.0f;
}
// change against the frame before: bit 0 above the high threshold, bit 1 above the low one
kernel void change(device const float* A [[buffer(0)]], device const float* B [[buffer(1)]], device uchar* M [[buffer(2)]], device const int* s [[buffer(3)]], constant float2& t [[buffer(4)]], P3) {
    LOW; float d = abs(A[i] - B[i]); M[i] = uchar(d > t.y) | uchar(d > t.x) << 1;
}
inline int count5(device const uchar* M, int w, int h, int x, int y, uchar bit) {
    int c = 0; for (int d = -2; d < 3; d++) { int r = CY(y + d); for (int e = -2; e < 3; e++) c += (M[r + CX(x + e)] & bit) != 0; } return c;
}
// moving: more than a fifth of the 5x5 pixels around changed a lot, then grown 8 times by one pixel within the weak changes
kernel void seed(device const uchar* M [[buffer(0)]], device uchar* O [[buffer(1)]], device const int* s [[buffer(2)]], P3) { LOW; uchar k = M[i] & 2; O[i] = k | uchar(k && count5(M, w, h, x, y, 1) > 5); }
kernel void grow(device const uchar* M [[buffer(0)]], device uchar* O [[buffer(1)]], device const int* s [[buffer(2)]], P3) {
    LOW; uchar k = M[i] & 2, a = 0; if (k) for (int d = -1; d < 2; d++) { int r = CY(y + d); a |= M[r + CX(x - 1)] | M[r + x] | M[r + CX(x + 1)]; } O[i] = k | (a & 1);
}
// over the window: bit 0 moved in any frame but the first, bit 1 drifted away from frame t; R = Y_t - mean. s: w, h, slot of t, slot of the first
kernel void window(device const float* Y [[buffer(0)]], device const float* L [[buffer(1)]], device const uchar* M [[buffer(2)]], device uchar* O [[buffer(3)]], device float* R [[buffer(4)]],
                   device const int* s [[buffer(5)]], constant float& far [[buffer(6)]], P3) {
    LOW; int n = w * h; float lo = 1e9f, hi = -1e9f, a = 0; uchar m = 0;
    for (int f = 0; f < 16; f++) { float l = L[f * n + i]; lo = min(lo, l); hi = max(hi, l); a += Y[f * n + i]; if (f != s[3]) m |= M[f * n + i]; }
    float b = L[s[2] * n + i]; O[i] = (m & 1) | uchar(max(hi - b, b - lo) > far) << 1; R[i] = Y[s[2] * n + i] - a / 16.0f;
}
kernel void moved(device const uchar* M [[buffer(0)]], device uchar* O [[buffer(1)]], device const int* s [[buffer(2)]], P3) { LOW; O[i] = (M[i] & 1) | uchar(count5(M, w, h, x, y, 2) > 5); }
// maximum over 2 r + 1 pixels along the rows or columns, of X or (inv) of 1 - X. s: w, h, r, columns?, inv
kernel void widen(device const uchar* X [[buffer(0)]], device uchar* O [[buffer(1)]], device const int* s [[buffer(2)]], P3) {
    LOW; uchar a = 0, inv = s[4]; int r = s[2]; for (int t = -r; t <= r; t++) a |= X[s[3] ? CY(y + t) + x : y * w + CX(x + t)] ^ inv; O[i] = a;
}
kernel void sum9(device const uchar* X [[buffer(0)]], device uchar* O [[buffer(1)]], device const int* s [[buffer(2)]], P3) { LOW; int a = 0; for (int t = -4; t < 5; t++) a += X[y * w + CX(x + t)] ^ 1; O[i] = a; }
// weight = 9x9 mean of the core, only where static; D = R - its low-pass
kernel void weight(device const uchar* C [[buffer(0)]], device const uchar* S [[buffer(1)]], device const float* R [[buffer(2)]], device const float* P [[buffer(3)]], device float2* O [[buffer(4)]], device const int* s [[buffer(5)]], P3) {
    LOW; int a = 0; for (int t = -4; t < 5; t++) a += C[CY(y + t) + x]; O[i] = float2(S[i] ? a / 81.0f : 0.0f, R[i] - P[i]);
}
// ---- static lock, at the output's size: the running sum of 16 frames, then y = x + weight * (high-pass of (mean - x) + grain)
kernel void slide(device packed_short3* S [[buffer(0)]], U3 A [[buffer(1)]], U3 B [[buffer(2)]], device const int* drop [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    short3 v = short3(S[i]) + short3(uchar3(A[i])); if (drop[0]) v -= short3(uchar3(B[i])); S[i] = v;
}
inline float4 cubic(float t) {                                                // PyTorch's bicubic weights (A = -0.75) for -1, 0, 1, 2
    const float A = -0.75f; float a = t + 1, c = 1 - t, d = 2 - t;
    return float4(((A * a - 5 * A) * a + 8 * A) * a - 4 * A, ((A + 2) * t - (A + 3)) * t * t + 1, ((A + 2) * c - (A + 3)) * c * c + 1, ((A * d - 5 * A) * d + 8 * A) * d - 4 * A);
}
kernel void steady(U3 X [[buffer(0)]], device const packed_short3* S [[buffer(1)]], device const float2* K [[buffer(2)]], device packed_uchar3* O [[buffer(3)]], device atomic_uint* cover [[buffer(4)]],
                   device const int* s [[buffer(5)]], constant float& gain [[buffer(6)]], P3) {
    int2 z = int2(s[0], s[1]), Z = int2(s[2], s[3]), o = int2(p.xy); int i = o.y * Z.x + o.x; float2 k = float2(z) / float2(Z);
    float a = clamp(at<float2>(K, up(o, k, z)).x, 0.0f, 1.0f); uint c = simd_sum(uint(a > 0)); if (simd_is_first() && c) atomic_fetch_add_explicit(cover, c, memory_order_relaxed);
    if (a <= 0) { O[i] = X[i]; return; }
    int3 v = 0; for (int d = -2; d < 3; d++) { int r = clamp(o.y + d, 0, Z.y - 1) * Z.x; for (int e = -2; e < 3; e++) { int q = r + clamp(o.x + e, 0, Z.x - 1); v += (int3(short3(S[q])) - 16 * int3(uchar3(X[q]))) * ((abs(d) < 2 ? 2 : 1) * (abs(e) < 2 ? 2 : 1)); } }
    float2 f = (float2(o) + 0.5f) * k - 0.5f, b = floor(f); f -= b; float4 cx = cubic(f.x), cy = cubic(f.y); float g = 0;
    for (int d = 0; d < 4; d++) { int r = clamp(int(b.y) + d - 1, 0, z.y - 1) * z.x; for (int e = 0; e < 4; e++) g += cy[d] * cx[e] * K[r + clamp(int(b.x) + e - 1, 0, z.x - 1)].y; }
    float3 x = float3(uchar3(X[i])), dl = float3(int3(short3(S[i]))) / 16.0f - x;
    O[i] = uchar3(clamp(rint(x + a * (dl - float3(v) / 1024.0f + g * gain)), 0.0f, 255.0f));
}
// ---- the end of the chain. 3x3 minimum and maximum of the source, for the halo clamp
kernel void range3(U3 X [[buffer(0)]], device uchar4* A [[buffer(1)]], device uchar4* B [[buffer(2)]], device const int* s [[buffer(3)]], P3) {
    LOW; uchar3 a = 255, b = 0; for (int d = -1; d < 2; d++) { int r = CY(y + d); for (int e = -1; e < 2; e++) { uchar3 v = X[r + CX(x + e)]; a = min(a, v); b = max(b, v); } } A[i] = uchar4(a, 0); B[i] = uchar4(b, 0);
}
constant float3 KW = float3(0.2126f, 0.7152f, 0.0722f);
// s: w, h, W, H. f: anchor, halo, 4 * grain. Q: one thread per 2x2 pixels -> 10-bit BT.709 planes of a frame with its grain
struct Look { float anchor, halo, grain; };
inline float3 clean(float3 f, device const uchar4* A, device const uchar4* B, device const uchar* S, int2 o, int2 z, int2 Z, Look l, thread uint& hit) {
    Up u = up(o, float2(z) / float2(Z), z); float3 c = max(f, at<float4>(A, u).xyz / 255.0f - l.halo); c = min(c, at<float4>(B, u).xyz / 255.0f + l.halo); hit += (c.x != f.x) + (c.y != f.y) + (c.z != f.z);
    int i = o.y * Z.x + o.x; float3 v = CHW(S, i, Z.x * Z.y) / 255.0f; return clamp(mix(c, v, l.anchor) + dot(c - v, KW) * l.anchor, 0.0f, 1.0f);
}
inline float3 grainy(float3 g, float noise, Look l) { float y = dot(g, KW); return clamp(g + noise * (y * (1 - y) * l.grain), 0.0f, 1.0f); }
inline void planes(thread float3* g, device ushort* P, int2 q, int2 Z) {
    float2 c = 0; for (int d = 0; d < 4; d++) { float y = dot(g[d], KW); P[(q.y * 2 + (d >> 1)) * Z.x + q.x * 2 + (d & 1)] = ushort(rint(y * 876.0f + 64.0f)); c += float2((g[d].z - y) / (2 * (1 - 0.0722f)), (g[d].x - y) / (2 * (1 - 0.2126f))); }
    c = rint(c * 0.25f * 896.0f + 512.0f); device ushort* C = P + Z.x * Z.y + q.y * (Z.x / 2) + q.x; C[0] = ushort(c.x); C[Z.x / 2 * (Z.y / 2)] = ushort(c.y);
}
#ifdef FT
#if BYTES
#define FRAME(i) float3(uchar3(((U3)X)[i])) / 255.0f
#else
#define FRAME(i) CHW(X, i, Z.x * Z.y)
#endif
#define HITS { hit = simd_sum(hit); if (simd_is_first() && hit) atomic_fetch_add_explicit(clip, hit, memory_order_relaxed); }
kernel void finish(device const FT* X [[buffer(0)]], device const uchar4* A [[buffer(1)]], device const uchar4* B [[buffer(2)]], device const uchar* S [[buffer(3)]], device const float* N [[buffer(4)]], device ushort* P [[buffer(5)]],
                   device atomic_uint* clip [[buffer(6)]], device const int* s [[buffer(7)]], device const float* f [[buffer(8)]], P3) {
    int2 z = int2(s[0], s[1]), Z = int2(s[2], s[3]); Look l = {f[0], f[1], f[2]}; float3 g[4]; uint hit = 0;
    for (int d = 0; d < 4; d++) { int2 o = int2(p.xy) * 2 + int2(d & 1, d >> 1); int i = o.y * Z.x + o.x; g[d] = grainy(clean(FRAME(i), A, B, S, o, z, Z, l, hit), N[i], l); }
    planes(g, P, int2(p.xy), Z); HITS
}
// the same in two halves around the moving lock: G [3, H, W] and its 10-bit luma; then the luma change V - luma(G) on R, G and B
kernel void before_lock(device const FT* X [[buffer(0)]], device const uchar4* A [[buffer(1)]], device const uchar4* B [[buffer(2)]], device const uchar* S [[buffer(3)]], device half* G [[buffer(4)]], device float* Y [[buffer(5)]],
                        device atomic_uint* clip [[buffer(6)]], device const int* s [[buffer(7)]], device const float* f [[buffer(8)]], P3) {
    int2 z = int2(s[0], s[1]), Z = int2(s[2], s[3]), o = int2(p.xy); Look l = {f[0], f[1], f[2]}; int i = o.y * Z.x + o.x, n = Z.x * Z.y; uint hit = 0;
    half3 g = half3(clean(FRAME(i), A, B, S, o, z, Z, l, hit)); G[i] = g.x; G[i + n] = g.y; G[i + 2 * n] = g.z; Y[i] = dot(float3(g), KW) * 876.0f + 64.0f; HITS
}
#endif
kernel void after_lock(device const half* G [[buffer(0)]], device const short* V [[buffer(1)]], device const float* N [[buffer(2)]], device ushort* P [[buffer(3)]], device const int* s [[buffer(4)]], device const float* f [[buffer(5)]], P3) {
    int2 Z = int2(s[2], s[3]); Look l = {f[0], f[1], f[2]}; float3 g[4];
    for (int d = 0; d < 4; d++) { int i = (p.y * 2 + (d >> 1)) * Z.x + p.x * 2 + (d & 1); float3 v = CHW(G, i, Z.x * Z.y); g[d] = grainy(clamp(v + (float(V[i]) - (dot(v, KW) * 876.0f + 64.0f)) / 876.0f, 0.0f, 1.0f), N[i], l); }
    planes(g, P, int2(p.xy), Z);
}
"""
new = lambda *s, t=torch.float32: torch.empty(s, device="mps", dtype=t)
U8 = torch.uint8


class Band:
    """a resampling matrix [out, in] with few non-zero entries per row -> first column and taps of every row"""

    def __init__(self, m):
        nz = m.cpu() != 0; n = m.shape[1]; first = nz.int().argmax(1); last = n - 1 - nz.flip(1).int().argmax(1)
        self.taps = min(n, int((last - first).max()) + 1); first = first.clamp(max=n - self.taps)
        self.k = m.cpu().gather(1, first[:, None] + torch.arange(self.taps)).contiguous().to("mps"); self.at = first.int().to("mps")


class Upscale:
    """what fast_recavsr.Store(banded=True) asks its Runtime's FP for"""
    bands = {}

    @classmethod
    def lanczos_u8(cls, x, mh, mw):
        """x [n, h, w, 3] uint8, matrices [H, h] and [W, w] -> [n, 3, H, W] uint8"""
        by, bx = (cls.bands.get(id(m)) or cls.bands.setdefault(id(m), (Band(m), m)) for m in (mh, mw)); by, bx = by[0], bx[0]
        n, h, w, _ = x.shape; H, W = mh.shape[0], mw.shape[0]; y, t, s = new(n, 3, H, W, t=U8), new(h, W, 3), ints(w, W, H)
        lib = _lib(_SRC, TX=bx.taps, TY=by.taps)
        for i in range(n):
            lib.band_h(x[i], t, bx.at, bx.k, s, threads=(W, h)); lib.band_v(t, y[i], by.at, by.k, s, threads=(W, H))
        return y


def tone(x, s, k, sigma, as_bytes):
    """hybrid_recavsr.Fixer.tone on x [3, H, W] in [-1, 1] and s uint8, H and W multiples of 4; as_bytes: result as uint8 0..255, else half"""
    assert x.is_contiguous() and s.is_contiguous()
    H, W = x.shape[1:]; h, w = H // 4, W // 4; T = {torch.float16: "half", torch.float32: "float"}[x.dtype]
    lib = _lib(_SRC, XT=T, OT="uchar" if as_bytes else "half", BYTES=int(as_bytes)); sz = ints(W, H); d, t = new(h, w, 4), new(h, w, 4); r = int(3 * sigma + .5)
    if (sigma,) not in _taps: g = torch.exp(-torch.arange(-r, r + 1, dtype=torch.float32) ** 2 / (2 * sigma * sigma)); _taps[sigma,] = (g / g.sum()).to("mps")
    g = _taps[sigma,]; lib.tone_down(x, s, d, sz, threads=(w, h))
    lib.line4(d, t, g, ints(w, h, r, 0), threads=(w, h)); lib.line4(t, d, g, ints(w, h, r, 1), threads=(w, h))
    y = new(3, H, W, t=U8 if as_bytes else torch.float16); lib.tone_up(x, d, y, sz, k, threads=(W, H))
    return y


_taps = {}


class StaticLock:
    """fast_recavsr.StaticLock for one shot of n frames; same interface. A frame can go out as soon as the last one of its window is
    there, so the window is always the last 16 frames that arrived: rings of 16 and one running sum."""

    def __init__(self, put, lr, n, thr, gain):
        self.put, self.lr, self.N, self.gain, self.got, self.t, self.buf = put, lr, n, gain, 0, 0, {}
        self.thr = torch.tensor(thr, device="mps"); self.far = thr[1] * 1.5; self.cover = torch.zeros((), dtype=torch.int32, device="mps"); self.Y = None
        if "box" not in _taps: _taps["box"] = (torch.tensor([.5, 1, 1, 1, .5]) / 4).to("mps")

    def __call__(self, frames):                   # [T, H, W, 3] uint8, in order
        for f in frames:
            if self.N < W16: self.put(f[None]); self.hw = f.shape[0] * f.shape[1]; self.got += 1; self.t += 1; continue
            self._arrive(f)
            while self.t < self.N and self.got >= min(self.t + W16 // 2, self.N) and self.got >= W16:
                self.put(self._filter(self.t)[None]); self.t += 1

    def _arrive(self, f):
        i, L = self.got, _lib(_SRC); f = f.contiguous(); lr = self.lr.gpu(i, i + 1)[0]; h, w = lr.shape[:2]; g = dict(threads=(w, h))
        s = ints(w, h); k = i % W16; H, W = f.shape[:2]
        if self.Y is None:
            f4 = torch.float32; self.hw = H * W
            self.Y, self.L4, self.M, self.S, self.a, self.b = kept("static", ((W16, h, w), f4), ((W16, h, w), f4), ((W16, h, w), U8), ((H, W, 3), torch.int16), ((h, w), U8), ((h, w), U8))
        L.luma(lr, self.Y[k], s, **g); L.box4(self.Y[k], self.L4[k], s, **g)
        if i:
            L.change(self.L4[k], self.L4[(i - 1) % W16], self.a, s, self.thr, **g); L.seed(self.a, self.b, s, **g); m = self.M[k]
            for j in range(4): L.grow(self.b, self.a, s, **g); L.grow(self.a, self.b if j < 3 else m, s, **g)
        self.buf[i] = f; old = self.buf.pop(i - W16, None)
        L.slide(self.S, f, f if old is None else old, ints(int(old is not None)), threads=(H * W,)); self.got += 1

    def _filter(self, t):
        first, f, L = self.got - W16, self.buf[t], _lib(_SRC); H, W = f.shape[:2]; h, w = self.a.shape; g = dict(threads=(w, h))
        s = ints(w, h); a, b, c = self.a, self.b, new(h, w, t=U8)
        r, p, q = new(h, w), new(h, w), new(h, w); L.window(self.Y, self.L4, self.M, a, r, ints(w, h, t % W16, first % W16), self.far, **g)
        L.moved(a, b, s, **g)
        wide = lambda x, tmp, y, rad, inv: (L.widen(x, tmp, ints(w, h, rad, 0, inv), **g), L.widen(tmp, y, ints(w, h, rad, 1, 0), **g))
        wide(b, a, c, 10, 0)                      # 6 pixels of margin around motion, and the erosion by 4 of an opening ...
        wide(c, a, b, 4, 1)                       # ... whose dilation gives what is static: b
        wide(b, a, c, 4, 1); L.sum9(c, a, s, **g)  # eroded by 4 again, then feathered
        L.line1(r, p, _taps["box"], ints(w, h, 2, 0), **g); L.line1(p, q, _taps["box"], ints(w, h, 2, 1), **g)
        k = new(h, w, 2); L.weight(a, b, r, q, k, s, **g); y = new(H, W, 3, t=U8)
        L.steady(f, self.S, k, y, self.cover, ints(w, h, W, H), self.gain, threads=(W, H))
        return y

    def close(self):
        assert self.got == self.N and self.t == self.N, f"static-lock got {self.got} emitted {self.t}, expected {self.N}"
        self.buf.clear(); self.Y = self.L4 = self.M = self.S = None
        return float(self.cover) / self.hw


class Finish:
    """halo clamp, chroma anchor, grain and 10-bit planes; `before` and `after` are the two halves around the moving lock"""

    def __init__(self, size, halo, anchor, sigma):
        self.size, self.f, self.clip = size, torch.tensor([anchor, halo, 4 * sigma], device="mps"), torch.zeros((), dtype=torch.int32, device="mps")

    def _in(self, x, lr):
        """x: [H, W, 3] uint8 or [3, H, W] float in [0, 1]"""
        h, w = lr.shape[:2]; a, b = new(h, w, 4, t=U8), new(h, w, 4, t=U8); L = _lib(_SRC, FT="uchar" if x.dtype == U8 else "float", BYTES=int(x.dtype == U8))
        assert x.is_contiguous(); L.range3(lr, a, b, ints(w, h), threads=(w, h)); return L, a, b, ints(w, h, self.size[1], self.size[0])

    def __call__(self, x, lr, s, noise, P):
        """-> P [1.5 H, W] uint16"""
        L, a, b, z = self._in(x, lr); H, W = self.size
        L.finish(x, a, b, s, noise, P, self.clip, z, self.f, threads=(W // 2, H // 2))

    def before(self, x, lr, s):
        L, a, b, z = self._in(x, lr); H, W = self.size; g, y = new(3, H, W, t=torch.float16), new(H, W)
        L.before_lock(x, a, b, s, g, y, self.clip, z, self.f, threads=(W, H)); return g, y

    def after(self, g, y, noise, P):
        H, W = self.size
        _lib(_SRC).after_lock(g, y, noise, P, ints(0, 0, W, H), self.f, threads=(W // 2, H // 2))
