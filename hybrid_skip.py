"""Frame skipping for hybrid_recavsr.py (--skip-frames): frames that both neighbours explain do not go through the model. They are made
from the finished neighbours, moved along the motion of the source, plus what the source itself changed on the way. Never two in a row.

The check of a frame is one CUDA graph and runs far ahead of the model, so its numbers are on the CPU before they are needed. The motion it
finds is kept for making the frame."""
import torch, torch.nn.functional as F, triton, triton.language as tl
import mc_staticlock as MC

VERSION = 1                  # part of the resume key
LIMITS = (6., 9., 7.)        # what the neighbours may leave unexplained (0..255): worst 2% and 0.25% of the 16x16 blocks, fine part in the worst 0.4% of the 8x8
SIMPLER = (1.1, 1.5)         # a simpler motion is taken if it leaves up to this many times as much unexplained (fully, not at all)
GRAIN = 8.                   # the most that counts as grain
LIFT = (.06, .03)            # fine detail given back to rendered frames whose neighbours are left out (below 1.5 px, 1.5-3 px): 0.98-1.02 of the
                             # detail of a full render on 3 clips
AHEAD, NEXT = 46, 18         # frames of a piece checked before it starts, and beyond the last one chosen while it runs
TAIL, FIRST = 18, 43         # the choice, the blocks and the detail of a frame depend on at most this many frames after it; the first block needs
                             # at most this many frames


# ------------------------------------------------------------------------------------------ kernels
@triton.jit
def _bilinear(B, x, y, H, W, m):
    x = tl.minimum(tl.maximum(x, 0.0), W - 1.0); y = tl.minimum(tl.maximum(y, 0.0), H - 1.0)
    x0 = tl.floor(x); y0 = tl.floor(y); fx = x - x0; fy = y - y0
    i = x0.to(tl.int32); j = y0.to(tl.int32) * W; i1 = tl.minimum(i + 1, W - 1); j1 = tl.minimum(y0.to(tl.int32) + 1, H - 1) * W
    a = tl.load(B + j + i, mask=m, other=0.0) * (1 - fx) + tl.load(B + j + i1, mask=m, other=0.0) * fx
    b = tl.load(B + j1 + i, mask=m, other=0.0) * (1 - fx) + tl.load(B + j1 + i1, mask=m, other=0.0) * fx
    return a * (1 - fy) + b * fy


@triton.jit
def _moved(A, B, U, x, y, H, W, HW, m):
    """A there + B moved to there"""
    p = y * W + x
    return tl.load(A + p, mask=m, other=0.0) + _bilinear(B, x + tl.load(U + p, mask=m, other=0.0), y + tl.load(U + HW + p, mask=m, other=0.0), H, W, m)


@triton.jit
def _lk_products(A, B, U, P, H, W, BW: tl.constexpr):          # the 5 products of gradients and difference, B moved along U
    row = tl.program_id(0); n = row // H; y = row - n * H; x = tl.program_id(1) * BW + tl.arange(0, BW); m = x < W
    HW = H * W; A += n * HW; B += n * HW; U += 2 * n * HW; P += 5 * n * HW; p = y * W + x
    a = tl.load(A + p, mask=m, other=0.0); it = _moved(A, B, U, x, y, H, W, HW, m) - 2 * a
    gx = (_moved(A, B, U, tl.minimum(x + 1, W - 1), y, H, W, HW, m) - _moved(A, B, U, tl.maximum(x - 1, 0), y, H, W, HW, m)) * 0.25
    gy = (_moved(A, B, U, x, tl.minimum(y + 1, H - 1), H, W, HW, m) - _moved(A, B, U, x, tl.maximum(y - 1, 0), H, W, HW, m)) * 0.25
    tl.store(P + p, gx * gx, mask=m); tl.store(P + HW + p, gx * gy, mask=m); tl.store(P + 2 * HW + p, gy * gy, mask=m)
    tl.store(P + 3 * HW + p, gx * it, mask=m); tl.store(P + 4 * HW + p, gy * it, mask=m)


@triton.jit
def _lk_solve(P, U, k, H, W, R: tl.constexpr, BW: tl.constexpr):    # the second blur of the products, the 2x2 solution, U += it
    row = tl.program_id(0); n = row // H; y = row - n * H; x = tl.program_id(1) * BW + tl.arange(0, BW); m = x < W
    HW = H * W; P += 5 * n * HW; U += 2 * n * HW; p = y * W + x
    xx = tl.zeros([BW], tl.float32); xy = tl.zeros([BW], tl.float32); yy = tl.zeros([BW], tl.float32); xt = tl.zeros([BW], tl.float32); yt = tl.zeros([BW], tl.float32)
    for t in tl.static_range(2 * R + 1):
        q = tl.minimum(tl.maximum(y + (t - R), 0), H - 1) * W + x; w = tl.load(k + t)
        xx += w * tl.load(P + q, mask=m, other=0.0); xy += w * tl.load(P + HW + q, mask=m, other=0.0); yy += w * tl.load(P + 2 * HW + q, mask=m, other=0.0)
        xt += w * tl.load(P + 3 * HW + q, mask=m, other=0.0); yt += w * tl.load(P + 4 * HW + q, mask=m, other=0.0)
    xx += 1e-4; yy += 1e-4; det = xx * yy - xy * xy
    du = (xy * yt - yy * xt) / det; dv = (xy * xt - xx * yt) / det
    tl.store(U + p, tl.load(U + p, mask=m, other=0.0) + tl.minimum(tl.maximum(du, -2.0), 2.0), mask=m)
    tl.store(U + HW + p, tl.load(U + HW + p, mask=m, other=0.0) + tl.minimum(tl.maximum(dv, -2.0), 2.0), mask=m)


def flow(I0, I1, levels=4, iters=4):
    """mc_staticlock.lk_flow in three kernels per round instead of ~25 operations"""
    p0, p1 = [I0.contiguous()], [I1.contiguous()]
    for _ in range(levels - 1): p0.append(F.avg_pool2d(p0[-1], 2)); p1.append(F.avg_pool2d(p1[-1], 2))
    u = None; k = MC.gauss1d(2.); r = k.numel() // 2
    for a, b in zip(p0[::-1], p1[::-1]):
        n, _, h, w = a.shape; g = (n * h, triton.cdiv(w, 128)); P = torch.empty((n, 5, h, w), device=a.device); Q = torch.empty_like(P)
        u = torch.zeros((n, 2, h, w), device=a.device) if u is None else (F.interpolate(u, size=(h, w), mode="bilinear", align_corners=False) * 2).contiguous()
        for _ in range(iters):
            _lk_products[g](a, b, u, P, h, w, BW=128)
            MC._blur1[(5 * n * h, g[1])](P, Q, k, h, w, R=r, VERT=False, BW=128)
            _lk_solve[g](Q, u, k, h, w, R=r, BW=128)
        u = MC.blur(u, 1.)
    return u


@triton.jit
def _cubic3(P, x, y, H, W, HW, m):
    """bicubic samples of the three planes P at (x, y)"""
    x0 = tl.floor(x); y0 = tl.floor(y); xw = MC._cub(x - x0); yw = MC._cub(y - y0); xi = x0.to(tl.int32); yi = y0.to(tl.int32)
    r = tl.zeros_like(x); g = tl.zeros_like(x); b = tl.zeros_like(x)
    for j in tl.static_range(4):
        q = tl.minimum(tl.maximum(yi + (j - 1), 0), H - 1) * W
        for i in tl.static_range(4):
            c = q + tl.minimum(tl.maximum(xi + (i - 1), 0), W - 1); w = yw[j] * xw[i]
            r += w * tl.load(P + c, mask=m, other=0.0).to(tl.float32); g += w * tl.load(P + HW + c, mask=m, other=0.0).to(tl.float32)
            b += w * tl.load(P + 2 * HW + c, mask=m, other=0.0).to(tl.float32)
    return r, g, b


@triton.jit
def _left(T, N, U, D, S, H, W, ONE: tl.constexpr, BW: tl.constexpr):
    """D = T - N moved along U (3 planes), S = its mean over the channels (luma weights). ONE: the same T for every N"""
    row = tl.program_id(0); n = row // H; y = row - n * H; x = tl.program_id(1) * BW + tl.arange(0, BW); m = x < W; HW = H * W; p = y * W + x
    if not ONE: T += 3 * n * HW
    U += 2 * n * HW; D += 3 * n * HW
    r, g, b = _cubic3(N + 3 * n * HW, x + tl.load(U + p, mask=m, other=0.0), y + tl.load(U + HW + p, mask=m, other=0.0), H, W, HW, m)
    r = tl.load(T + p, mask=m, other=0.0) - r; g = tl.load(T + HW + p, mask=m, other=0.0) - g; b = tl.load(T + 2 * HW + p, mask=m, other=0.0) - b
    tl.store(D + p, r, mask=m); tl.store(D + HW + p, g, mask=m); tl.store(D + 2 * HW + p, b, mask=m)
    tl.store(S + n * HW + p, tl.abs(r) * 0.299 + tl.abs(g) * 0.587 + tl.abs(b) * 0.114, mask=m)


@triton.jit
def _smooth(a, b, x):
    t = tl.minimum(tl.maximum((x - a) / (b - a), 0.0), 1.0); return t * t * (3 - 2 * t)


@triton.jit
def _between(A, B, T, U, D, E, O, h, w, H, W, rh, rw, BW: tl.constexpr):
    """A, B finished neighbours (3,H,W); T this source frame (3,h,w), U motion, D change, E its size (source size): weighted by how well each
    neighbour explains the frame, and the enlarged source where neither does. rh, rw = h / H, w / W"""
    y = tl.program_id(0); x = tl.program_id(1) * BW + tl.arange(0, BW); m = x < W; hw = h * w; HW = H * W
    ly = (y + 0.5) * rh - 0.5 + 0.0 * x; lx = (x + 0.5) * rw - 0.5; fx = x.to(tl.float32); fy = y + 0.0 * x
    ea = _bilinear(E, lx, ly, h, w, m); eb = _bilinear(E + hw, lx, ly, h, w, m)
    qa = 1 / (ea + 0.5); qa *= qa; qa *= qa; qb = 1 / (eb + 0.5); qb *= qb; qb *= qb; n = 1 / (qa + qb); qa *= n; qb *= n
    ar, ag, ab = _cubic3(A, fx + _bilinear(U, lx, ly, h, w, m) / rw, fy + _bilinear(U + hw, lx, ly, h, w, m) / rh, H, W, HW, m)
    br, bg, bb = _cubic3(B, fx + _bilinear(U + 2 * hw, lx, ly, h, w, m) / rw, fy + _bilinear(U + 3 * hw, lx, ly, h, w, m) / rh, H, W, HW, m)
    cr, cg, cb = _cubic3(D, lx, ly, h, w, hw, m); dr, dg, db = _cubic3(D + 3 * hw, lx, ly, h, w, hw, m); tr, tg, tb = _cubic3(T, lx, ly, h, w, hw, m)
    f = _smooth(8.0, 16.0, tl.minimum(ea, eb)); p = y * W + x
    v = qa * (ar + cr / 127.5) + qb * (br + dr / 127.5); tl.store(O + p, v + f * (tr / 127.5 - 1 - v), mask=m)
    v = qa * (ag + cg / 127.5) + qb * (bg + dg / 127.5); tl.store(O + HW + p, v + f * (tg / 127.5 - 1 - v), mask=m)
    v = qa * (ab + cb / 127.5) + qb * (bb + db / 127.5); tl.store(O + 2 * HW + p, v + f * (tb / 127.5 - 1 - v), mask=m)


# ------------------------------------------------------------------------------------------ the maths
def _step(a, b, x):
    t = ((x - a) / (b - a)).clamp(0, 1); return t * t * (3 - 2 * t)


def _calm(x):                # (N,1,h,w) -> the value at 30% of every eighth pixel, at most GRAIN: the grain
    e = x[..., 4::8, 4::8].flatten(1).sort(1).values; return e[:, int(.3 * e.shape[1])].clamp(max=GRAIN).view(-1, 1, 1, 1)


def _look(T, N, U):          # what the motion U leaves unexplained, and how much that is: (N,3,h,w), (N,1,h,w)
    n, _, h, w = N.shape; D = torch.empty_like(N); S = torch.empty((n, 1, h, w), device=N.device)
    _left[(n * h, triton.cdiv(w, 128))](T, N, U.contiguous(), D, S, h, w, ONE=T.shape[0] == 1, BW=128); return D, MC.blur(S, 2.)


def _worst(x, size, *shares):
    b = F.avg_pool2d(x, size, ceil_mode=True).flatten(1).sort(1, descending=True).values
    return [b[:, :-(-b.shape[1] // s)].mean(1) for s in shares]


def _check(X, Y):
    """X (3,3,h,w) 0..255 and Y (3,1,h,w) blurred luma of frames t-1, t, t+1 -> motion t -> t-1, t -> t+1 (2,2,h,w), the numbers for LIMITS"""
    U = flow(torch.cat([Y[1:2], Y[1:2]]), Y[::2]); D, E = _look(X[1:2], X[::2].contiguous(), U); n = _calm(E); E = (E * E - n * n).clamp(min=0).sqrt()
    f = MC.blur((D - MC.blur(D, 2.)).abs().mean(1, keepdim=True), 2.); g = _calm(f); f = (f * f - g * g).clamp(min=0).sqrt()
    best = lambda x: x.amin(0, keepdim=True)
    return U, torch.cat(_worst(best(E), 16, 50, 400) + _worst(best(f), 8, 225))


def _change(t, N, U):
    """t (1,3,h,w), N (2,3,h,w) its neighbours, U (2,2,h,w) -> the motion used, what changed on the way with its grain taken out, how much of it"""
    E = _look(t, N, U)[1]
    for V in (MC.blur(U, 6.), torch.zeros_like(U)):
        G = _look(t, N, V)[1]; f = 1 - _step(*SIMPLER, (G + .02) / (E + .02)); U = torch.lerp(U, V, f); E = torch.lerp(E, G, f)
    D, E = _look(t, N, U); n = _calm(E); E = (E * E - n * n).clamp(min=0).sqrt()
    return U, torch.lerp(MC.blur(D, 2.), D, (1 - 1.25 * n * n / (E * E + n * n + 1e-6)).clamp(min=0)), E


# The change of the source carries its noise and compression into made frames, and moved detail gets a little softer: without this every second frame
# had up to 34% more of the finest detail (measured on a noisy clip), which flickers. So each band of a made frame gets the strength it has in the
# finished neighbours, area by area.
def _bands(y):               # (1,1,H,W) luma -> its detail below 1.5 px and 1.5-3 px, and how strong each is around every point (1,2,H/4,W/4)
    a = MC.blur(y, 1.5); b = MC.blur(a, 2.6); d = torch.cat([y - a, a - b], 1); return d, MC.blur(F.avg_pool2d(d.abs(), 4), 3.)


def _luma(x): return (x[0:1] * .299 + x[1:2] * .587 + x[2:3] * .114)[None]


def _strength(x): return _bands(_luma(x))[1]


def _match(x, U, ea, eb):    # x: the made frame, U: its motion (2,2,h,w), ea, eb: strengths of the neighbours
    H, W = ea.shape[2:]; h, w = U.shape[2:]; u = F.interpolate(U, size=(H, W), mode="bilinear", align_corners=False)
    u = torch.stack([u[:, 0] * (W / w), u[:, 1] * (H / h)], 1); t = MC.warp(torch.cat([ea, eb]), u).mean(0, keepdim=True); y = y0 = _luma(x)
    for _ in range(2):                                 # the bands overlap: the second round takes what the first one left
        d, e = _bands(y); g = ((t + 2e-5) / (e + 2e-5)).clamp(.05, 1.2) - 1
        y = y + (d * F.interpolate(g, size=y.shape[2:], mode="bilinear", align_corners=False)).sum(1, keepdim=True)
    return x + (y - y0)[0]


class Graphs:
    """call(fn, *a) = fn(*a), as a CUDA graph from the third call on. All of them work in the same memory (0.9 -> 0.5 GB for a 1280x960 source): they run
    one after the other, and what comes out is only good until the next call. They belong to one render: gone with it. on=False: no graphs, they
    keep their working memory for good"""

    def __init__(self, on=True): self.on, self.pool, self.g = on, None, {}

    def __call__(self, fn, *a):
        a = [x.contiguous() for x in a]                # the kernels read planes one after the other; a frame out of the store has its channels interleaved
        if not self.on: return fn(*a)
        k = (fn, *(tuple(x.shape) for x in a)); g = self.g.setdefault(k, [0, None, None, None]); g[0] += 1
        if g[0] < 3: return fn(*a)
        if g[1] is None:
            if self.pool is None: self.pool = torch.cuda.graph_pool_handle()
            g[2] = [x.clone() for x in a]; g[1] = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g[1], pool=self.pool, capture_error_mode="thread_local"): g[3] = fn(*g[2])      # the encoder thread syncs on events
        else:
            for x, y in zip(g[2], a): x.copy_(y)
        g[1].replay(); return g[3]


def _to_ram(x):              # motion waits there: 9 MB per frame for a 1280x960 source, up to 46 frames
    y = torch.empty(x.shape, dtype=x.dtype, pin_memory=True); y.copy_(x, non_blocking=True); return y


def _put_between(A, B, T, U, D, E):
    H, W = A.shape[1:]; h, w = T.shape[2:]; O = torch.empty_like(A)
    _between[(H, triton.cdiv(W, 128))](A, B, T, U, D, E, O, h, w, H, W, h / H, w / W, BW=128); return O


def prepare(h, w, H, W, graphs=True):
    """the graphs for this source and engine size, made before the engine fills the memory (their first runs need more than they keep). Everything
    runs once here, so a first render compiles all of it, whatever its frames look like"""
    _graph = Graphs(graphs); N = 3 if graphs else 1
    X = torch.rand((3, 3, h, w), device=MC.dev) * 255; U = torch.zeros((2, 2, h, w), device=MC.dev)
    for _ in range(N): _graph(_check, X, X[:, :1] / 255)
    for _ in range(N): V, D, E = _graph(_change, X[:1], X[1:], U)
    x = torch.rand((3, H, W), device=MC.dev); _put_between(x, x, X[:1].contiguous(), V.contiguous(), D.contiguous(), E.contiguous()); del X, V, D, E
    for _ in range(N): e = _graph(_strength, x).clone()
    for _ in range(N): _graph(_match, x, U, e, e)
    MC.blur(x[None], 3.); del x, e, U; torch.cuda.empty_cache(); return _graph


class Skipper:
    """One piece of a shot: n frames, `at` = the store's index of the first one, graphs: from prepare()."""

    def __init__(self, store, at, n, graphs):
        self.store, self.at, self.n, self.graph = store, at, n, graphs
        self.lw = torch.tensor([.299, .587, .114], device=MC.dev).view(1, 3, 1, 1)
        self.keys, self.asked, self.wait, self.ok, self.U, self.X, self.last = [0], 1, [], {}, {}, {}, None

    NEXT = NEXT

    # ---- which frames
    def frame(self, i):
        if i not in self.X:
            self.store.pull_to(self.at + i + 1); x = self.store._g(self.at + i).permute(2, 0, 1)[None].float()
            self.X[i] = x, MC.blur((x * self.lw).sum(1, keepdim=True) / 255, 1.2)
        return self.X[i]

    def ahead(self, k):
        """start checking the frames below k (the first and the last frame are always rendered)"""
        while self.asked < min(k, self.n - 1):
            t = self.asked; f = [self.frame(i) for i in (t - 1, t, t + 1)]
            X, Y = (torch.cat([v[j] for v in f]) for j in (0, 1)); U, R = self.graph(_check, X, Y); self.U[t] = _to_ram(U.half()); self.asked = t + 1
            host = torch.empty(3, pin_memory=True); host.copy_(R, non_blocking=True); ev = torch.cuda.Event(); ev.record(); self.wait.append((t, host, ev))
            for i in [i for i in self.X if i < self.asked - 1]: del self.X[i]

    def grow(self):
        """the next frame to render"""
        a = self.keys[-1]; t = a + 1; skip = False
        if a + 2 < self.n:
            self.ahead(t + 1)
            while t not in self.ok:
                i, host, ev = self.wait.pop(0); ev.synchronize(); self.ok[i] = all(x < l for x, l in zip(host.tolist(), LIMITS))
            skip = self.ok[t]
        self.keys.append(a + 2 if skip else t)
        if not skip: self.U.pop(t, None)
        self.U.pop(a + 2 if skip else -1, None)

    def block(self, k, size):
        """keys number k .. k + size of the frames for the next block (fewer at the end), or [] when all are done"""
        while len(self.keys) < k + size + 2 and self.keys[-1] < self.n - 1: self.grow()      # + 2: lift() looks two rendered frames ahead
        return self.keys[k:k + size]

    def lr(self, keys):
        self.store.pull_to(self.at + keys[-1] + 1); return torch.stack([self.store._g(self.at + i) for i in keys])

    # ---- the frames in between
    def lift(self, x, k):
        K = self.keys; lo, hi = max(0, k - 2), min(len(K) - 1, k + 2); g = min(1., 3 * ((K[hi] - K[lo]) / max(1, hi - lo) - 1))
        if g <= 0: return x
        y = (x[None] * self.lw).sum(1, keepdim=True); a, b = MC.blur(y, 1.5), MC.blur(y, 3.); return x + g * (LIFT[0] * (y - a) + LIFT[1] * (a - b))[0]

    def make(self, t, A, B, ea, eb):
        """frame t from the finished ones before and after it, (3,H,W) in -1..1, and the strengths of their detail"""
        g = lambda i: self.store._g(self.at + i).permute(2, 0, 1)[None].float()
        T = g(t)
        U, D, E = self.graph(_change, T, torch.cat([g(t - 1), g(t + 1)]), self.U.pop(t).to(MC.dev, non_blocking=True).float())
        O = _put_between(*(x.contiguous() for x in (A, B, T, U, D, E))); return self.graph(_match, O, U, ea, eb).clone()

    def finished(self, k, x):
        """rendered frame number k -> [(frame, picture)]: the one left out before it, if any, and itself"""
        x = self.lift(x, k); i = self.keys[k]; r = [(i, x)]; gap = lambda j: 0 < j < len(self.keys) and self.keys[j] - self.keys[j - 1] == 2
        e = self.graph(_strength, x).clone() if gap(k) or gap(k + 1) else None
        if gap(k): r.insert(0, (i - 1, self.make(i - 1, self.last[0], x, self.last[1], e)))
        self.last = x, e; return r
