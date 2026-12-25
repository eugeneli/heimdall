"""Frames between the ones ReCaVSR renders, made the way video codecs do it: the finished neighbours are moved along the motion of the
source, and what the source itself changed on the way (source here minus source there, moved the same way) is added. So the invented detail
travels along and light, blur and small errors of the motion still come out right. Where even that is far off the enlarged source shows.
The motion comes from the moving lock's flow (metal_mc.py)."""
import torch, torch.nn.functional as F
import metal_mc as MC
from metal_kernels import _lib, ints

_SRC = MC._MC + r"""
struct Cub { int4 x, y; float4 a, b; };
inline Cub cub(float2 c, int2 z) {
    float2 f = floor(c); int2 b = int2(f); return {clamp(b.x + int4(-1, 0, 1, 2), 0, z.x - 1), clamp(b.y + int4(-1, 0, 1, 2), 0, z.y - 1) * z.x, cubic(c.x - f.x), cubic(c.y - f.y)};
}
// what the source changed on the way: D = this frame - neighbour, moved (R, G, B planes); E = its size, weighted mean of the channels
kernel void change(device const uchar* T [[buffer(0)]], device const uchar* A [[buffer(1)]], device const uchar* B [[buffer(2)]], device const float2* U [[buffer(3)]],
                   device float* D [[buffer(4)]], device float* E [[buffer(5)]], device const int* s [[buffer(6)]], P3) {
    int2 z = int2(s[0], s[1]); int hw = z.x * z.y, i = p.y * z.x + p.x, j = p.z * hw + i; device const uchar* N = p.z ? B : A; Cub c = cub(float2(p.xy) + U[j], z); float3 v = 0;
    for (int d = 0; d < 4; d++) for (int e = 0; e < 4; e++) { int q = (c.y[d] + c.x[e]) * 3; v += c.b[d] * c.a[e] * float3(N[q], N[q + 1], N[q + 2]); }
    v = float3(T[i * 3], T[i * 3 + 1], T[i * 3 + 2]) - v; for (int c = 0; c < 3; c++) D[(p.z * 3 + c) * hw + i] = v[c]; E[j] = dot(abs(v), float3(0.299f, 0.587f, 0.114f));
}
// U -> V where V leaves no more than `most` times as much unexplained
kernel void simpler(device float2* U [[buffer(0)]], device const float2* V [[buffer(1)]], device float* E [[buffer(2)]], device const float* F [[buffer(3)]], constant float2& most [[buffer(4)]],
                    device const int* s [[buffer(5)]], P3) {
    int i = (p.z * s[1] + p.y) * s[0] + p.x; float f = 1.0f - smoothstep(most.x, most.y, (F[i] + 0.02f) / (E[i] + 0.02f)); U[i] = mix(U[i], V[i], f); E[i] = mix(E[i], F[i], f);
}
// A, B: finished neighbours, T: this source frame, U: motion to them. s: w, h, W, H
kernel void between(device const half* A [[buffer(0)]], device const half* B [[buffer(1)]], device const uchar* T [[buffer(2)]], device const float2* U [[buffer(3)]],
                    device const float* D [[buffer(4)]], device const float* E [[buffer(5)]], device half* O [[buffer(6)]], device const int* s [[buffer(7)]], P3) {
    int2 z = int2(s[0], s[1]), Z = int2(s[2], s[3]), o = int2(p.xy); int hw = z.x * z.y, HW = Z.x * Z.y, i = o.y * Z.x + o.x; float2 k = float2(z) / float2(Z), m = float2(Z) / float2(z);
    Up a = up(o, k, z); Cub l = cub((float2(o) + 0.5f) * k - 0.5f, z); float3 r = 0; float n = 0, best = 1e9f;
    for (int j = 0; j < 2; j++) {
        device const half* N = j ? B : A; device const float* C = D + 3 * j * hw; float e = at<float>(E + j * hw, a), w = 1.0f / (e + 0.5f); w *= w; w *= w; best = min(best, e);
        Cub c = cub(float2(o) + at<float2>(U + j * hw, a) * m, Z); float3 v = 0, d = 0;
        for (int y = 0; y < 4; y++) for (int x = 0; x < 4; x++) {
            int q = c.y[y] + c.x[x], g = l.y[y] + l.x[x]; v += c.b[y] * c.a[x] * float3(N[q], N[q + HW], N[q + 2 * HW]); d += l.b[y] * l.a[x] * float3(C[g], C[g + hw], C[g + 2 * hw]);
        }
        r += w * (v + d / 127.5f); n += w;
    }
    r /= n; float f = smoothstep(8.0f, 16.0f, best);
    if (f > 0) {
        float3 v = 0; for (int y = 0; y < 4; y++) for (int x = 0; x < 4; x++) { int q = (l.y[y] + l.x[x]) * 3; v += l.b[y] * l.a[x] * float3(T[q], T[q + 1], T[q + 2]); }
        r = mix(r, v / 127.5f - 1.0f, f);
    }
    for (int c = 0; c < 3; c++) O[i + c * HW] = half(r[c]);
}
"""


SIMPLER = 1.1, 1.5          # a simpler motion is taken if it leaves up to this many times as much unexplained (fully, not at all)
GRAIN = 8.0                 # the most that counts as grain (mean difference of two frames, 0..255)


class Frame:
    """a source frame [h, w, 3] uint8, ready for the motion search"""
    lw = None

    def __init__(self, rgb):
        if Frame.lw is None: Frame.lw = torch.tensor([0.299, 0.587, 0.114], device="mps") / 255
        self.rgb = rgb.to("mps").contiguous(); self.pyr = MC.pyramid(MC.blur((self.rgb.float() @ self.lw).contiguous(), 1.2))


def change(t, a, b, simple=True):
    """Frames -> motion t -> a and t -> b (2, h, w, 2), what changed on the way (2, 3, h, w), how much of it is more than grain (2, h, w), the grain"""
    h, w = t.rgb.shape[:2]; k = _lib(_SRC); s, g = ints(w, h), dict(threads=(w, h, 2)); D = torch.empty((2, 3, h, w), device="mps")

    def look(U):
        E = torch.empty((2, h, w), device="mps"); k.change(t.rgb, a.rgb, b.rgb, U, D, E, s, **g); return MC.blur(E, 2.0)
    # grain shakes the motion, and the detail with it: the simplest motion that explains the picture as well wins (none, smooth, as found)
    U = MC.flows(t.pyr, a.pyr, b.pyr); E = look(U)
    if simple:
        for V in (MC.blur(U, 6.0), torch.zeros_like(U)): k.simpler(U, V, E, look(V), SIMPLER, s, **g)
        E = look(U)
    # the calm third of the picture shows the grain
    e = E[:, 4::8, 4::8].flatten(1).sort(1).values; n = e[:, int(.3 * e.shape[1])].clamp(max=GRAIN)[:, None, None]
    return U, D, (E * E - n * n).clamp(min=0).sqrt(), n


def between(A, B, t, U, D, E, n):
    """A, B: finished neighbours [3, H, W] half in [-1, 1] -> the same for Frame t. The neighbours are clean, so grain must not come in with
    what changed: where that is hardly more than the grain only its smooth part counts"""
    low = MC.blur(D, 2.0); D = torch.lerp(low, D, (1 - 1.25 * n * n / (E * E + n * n + 1e-6)).clamp(min=0)[:, None]).contiguous()
    (h, w), (H, W) = E.shape[1:], A.shape[1:]; O = torch.empty((3, H, W), device="mps", dtype=torch.half)
    _lib(_SRC).between(A.contiguous(), B.contiguous(), t.rgb, U, D, E, O, ints(w, h, W, H), threads=(W, H)); return O


# What the source changed carries its noise and compression into made frames, and detail that is moved gets a little softer. On a noisy clip made
# frames had 34% more of the finest detail than the rendered ones next to them (NVIDIA version), and every second frame like that flickers. So each
# band of a made frame gets the strength it has in the finished neighbours, area by area. The same as _match in hybrid_skip.py
MATCH = True


def _luma(x): x = x.float(); return (0.299 * x[0] + 0.587 * x[1] + 0.114 * x[2])[None].contiguous()


def _bands(y):
    """luma [1, H, W] -> its detail below 1.5 pixels and from there to 3 (2, H, W), and how strong each is around every point (2, H/4, W/4)"""
    a = MC.blur(y, 1.5); b = MC.blur(a, 2.6); d = torch.cat([y - a, a - b]); return d, MC.blur(F.avg_pool2d(d.abs()[None], 4)[0].contiguous(), 3.0)


def strength(x):
    """of the fine detail of a finished frame [3, H, W], for matched()"""
    return _bands(_luma(x))[1]


def matched(O, U, ea, eb):
    """O: a frame from between(), U: its motion from change(), ea, eb: strength() of its two neighbours -> O with their amount of fine detail"""
    (H, W), (h, w) = ea.shape[1:], U.shape[1:3]; big = lambda x, size: F.interpolate(x, size=size, mode="bilinear", align_corners=False)
    u = big(U.permute(0, 3, 1, 2).contiguous(), (H, W)); y, x = torch.arange(H, device=U.device).view(-1, 1), torch.arange(W, device=U.device)
    x, y = (x + u[:, 0] * (W / w)).clamp(0, W - 1), (y + u[:, 1] * (H / h)).clamp(0, H - 1); x0, y0 = x.long(), y.long(); fx, fy = x - x0, y - y0
    x1, y1 = (x0 + 1).clamp(max=W - 1), (y0 + 1).clamp(max=H - 1); t = 0
    for j, e in enumerate((ea, eb)):                                         # their strengths, moved to this frame
        g = lambda v, q: e.flatten(1)[:, (v[j] * W + q[j]).flatten()].view(2, H, W)
        t = t + torch.lerp(torch.lerp(g(y0, x0), g(y0, x1), fx[j]), torch.lerp(g(y1, x0), g(y1, x1), fx[j]), fy[j]) / 2
    y = first = _luma(O)
    for _ in range(2):                                                       # the bands overlap: the second round takes what the first one left
        d, e = _bands(y); g = ((t + 2e-5) / (e + 2e-5)).clamp(.05, 1.2) - 1; y = (y + (d * big(g[None], y.shape[1:])[0]).sum(0, keepdim=True)).contiguous()
    return (O.float() + (y - first)).to(O.dtype)


# ---------------------------------------------------------------------- which frames to render
# what the neighbours may leave unexplained (0..255): in the worst 2% and the worst 0.25% of the 16x16 blocks, and its fine part (notches, teeth, cords)
# in the worst 0.4% of the 8x8 blocks. First with neighbours one frame away, then two (longer gaps)
LIMITS = (6.0, 9.0, 7.0), (4.0, 6.0, 6.0)

# frames the model sees are at most this far apart. The further apart, the softer everything it renders, and when the distance changes the picture
# blurs and sharpens (a beard at 61% of its detail for half a second with 4). The limits for two frames away are for 3 and 4
GAP = 2

VERSION = "mac1"          # part of the resume key
TAIL, FIRST = 18, 43      # as in hybrid_skip.py: a frame depends on at most this many frames after it; the first block needs this many


def unexplained(D, E):
    """D, E from change() -> the three numbers for LIMITS"""
    low = MC.blur(D, 2.0); f = MC.blur((D - low).abs().mean(1).contiguous(), 2.0); g = f[:, 4::8, 4::8].flatten(1).sort(1).values
    g = g[:, int(.3 * g.shape[1])].clamp(max=GRAIN)[:, None, None]
    def worst(x, size, *shares):
        b = F.avg_pool2d(x.amin(0)[None], size, ceil_mode=True).flatten().sort(descending=True).values; return [b[:-(-b.numel() // s)].mean() for s in shares]
    return torch.stack(worst(E, 16, 50, 400) + worst((f * f - g * g).clamp(min=0).sqrt(), 8, 225))


def choose(frames, wait, limits=LIMITS, gap=GAP):
    """generator: gives wait() after every few frames, returns the numbers of the frames to render: the first, the last, and between them as few
    as possible, at most `gap` apart. Frame t may be left out if its neighbours 1 (and for longer gaps 2) frames away explain it"""
    n = len(frames); R = torch.full((n, 2, 3), 1e9, device="mps"); near = {}
    for t in range(n):
        near[t] = Frame(frames[t]); near.pop(t - 5, None)
        for d in (1, 2)[:1 + (gap > 2)]:
            m = t - d                                                        # the frame whose far neighbour just arrived
            if m - d >= 0: R[m, d - 1] = unexplained(*change(near[m], near[m - d], near[t], False)[1:3])
        if t % 4 == 3: yield wait()
    yield wait()
    ok = (R.cpu() < torch.tensor(limits)).all(-1).tolist(); one, two = (lambda t: ok[t][0]), (lambda t: ok[t][1]); keys = [0]
    while keys[-1] < n - 1:
        a = keys[-1]; g = 1
        if a + 2 < n and one(a + 1):
            g = 2
            if gap > 2 and a + 3 < n and two(a + 1) and two(a + 2): g = 3
            if gap > 3 and a + 4 < n and two(a + 2) and one(a + 3): g = 4
        keys.append(a + g)
    return keys


# Rendered frames two apart keep a constant share of the detail they have when every frame is rendered, from the first frame of a shot on, however
# fast things move: about 92% below 1.5 pixels, 96% from there to 3 (three clips, each predicted from the other two). This gives it back:
# the strength at which the whole picture has the detail of a full render (the shares alone would say 0.085: the bands overlap)
LIFT = 0.12, 0.063


def lifted(rgb, keys, k):
    """a finished frame [1, 3, H, W], number k of the rendered ones: its fine detail raised as far as its neighbours are away"""
    lo, hi = max(0, k - 2), min(len(keys) - 1, k + 2); far = (keys[hi] - keys[lo]) / max(1, hi - lo) - 1; g = min(1., 3 * far)
    if g <= 0: return rgb
    x = rgb[0].float(); y = (0.299 * x[0] + 0.587 * x[1] + 0.114 * x[2]).contiguous(); a = MC.blur(y, 1.5); b = MC.blur(y, 3.0)
    return (x + g * (LIFT[0] * (y - a) + LIFT[1] * (a - b))).to(rgb.dtype)[None]


def run(engine, pieces, wait, limits=LIMITS, gap=GAP, count=None, streams=None):
    """engine.run for the pieces, but the model sees only the chosen frames; the others are made from them. Same result: every frame of
    every piece. wait: makes a mark the engine's scheduler can wait for (metal_ane.GpuMark). count: gets [rendered, all]"""
    live = {}

    def chosen():
        for piece in pieces:
            if callable(piece): yield piece; continue
            key, frames, size, seed = piece
            keys = yield from choose(frames, wait, limits, gap); live[key] = [frames, keys, None, {}]
            if count is not None: count[0] += len(keys); count[1] += len(frames)
            yield key, frames[keys], size, seed

    def more(key, k, rgb):
        frames, keys, last, near = live[key]; i = keys[k]; rgb = lifted(rgb, keys, k); a = keys[k - 1] if k else i
        e = strength(rgb[0]) if MATCH and (i - a > 1 or k + 1 < len(keys) and keys[k + 1] - i > 1) else None; live[key][2] = rgb, e
        if k + 1 == len(keys): del live[key]

        def make(t, A=last):
            for j in [j for j in near if j < a]: del near[j]
            f = [near.get(j) or near.setdefault(j, Frame(frames[j])) for j in (t, a, i)]
            m = change(*f); O = between(A[0][0], rgb[0], f[0], *m); return (matched(O, m[0], A[1], e) if MATCH else O)[None]
        return [(key, t, lambda t=t: make(t)) for t in range(a + 1, i)] + [(key, i, rgb)]
    return engine.run(chosen(), streams, more)
