"""MC-StaticLock (2026-12-17): optional post-pass on a finished render.

python mc_staticlock.py SOURCE RENDER OUT [--src-offset N]   (N: the render starts at source frame N, a --start render)
  tested defaults: --tau 10 --tau-l 12; tuning: [--start N] [--frames N] [--radius 4] [--gain-cap 1.3] [--debug]
Measured (HF instability along true motion): a handheld movie 7.29 -> 4.50 (detail -7%), an outdoor news clip 5.67 -> ~4.3 (detail -5%).

Steadies the render's invented fine luma detail on surfaces that move rigidly (pans, handheld drift):
  1. flow on the SOURCE luma (blurred, sigma 1.2), never on the render: dense pyramid Lucas-Kanade on the GPU,
     adjacent-frame flows only, composed to t+-d (d <= radius);
  2. gate per neighbour: forward-backward consistency (< 1 source px) AND blurred source warp residual < tau/255;
  3. render luma Y = L + H with L = gauss(Y, 2.5 output px); warp each neighbour's H ONCE to frame t (bicubic) and take
     the gated mean with H_t; restore local contrast: x min(gain_cap, sqrt(rms5(H_t) / rms5(mean)));
  4. Y_out = L_t + that. Chroma is passed through. 10-bit in, 10-bit out (BT.709), audio copied.
Inside the render instead (no second encode, grain kept): hybrid_recavsr.py --mc-lock (uses MCCore below).
Output: x264 crf 14 preset fast (--preset, --q); --codec nvenc: HEVC 10-bit on the GPU, faster, ~2% less fine detail.
--debug writes a second file with the mean gate weight as a grey overlay (white = locked)."""
import argparse, math
import av, numpy as np, torch
import torch.nn.functional as F
import triton, triton.language as tl

dev = "cuda"


_GK, _GRID = {}, {}


def gauss1d(sigma):
    if sigma not in _GK:
        r = max(1, int(math.ceil(3 * sigma)))
        x = torch.arange(-r, r + 1, device=dev, dtype=torch.float32)
        k = torch.exp(-x * x / (2 * sigma * sigma)); _GK[sigma] = k / k.sum()
    return _GK[sigma]


@triton.jit
def _blur1(x, y, k, H, W, R: tl.constexpr, VERT: tl.constexpr, BW: tl.constexpr):
    row = tl.program_id(0)                                     # over planes * H
    cols = tl.program_id(1) * BW + tl.arange(0, BW); m = cols < W
    acc = tl.zeros([BW], tl.float32)
    if VERT:
        r0 = row % H; base = (row - r0) * W
        for t in tl.static_range(2 * R + 1):
            rr = tl.minimum(tl.maximum(r0 + (t - R), 0), H - 1)
            acc += tl.load(k + t) * tl.load(x + base + rr * W + cols, mask=m, other=0.0)
    else:
        for t in tl.static_range(2 * R + 1):
            c = tl.minimum(tl.maximum(cols + (t - R), 0), W - 1)
            acc += tl.load(k + t) * tl.load(x + row * W + c, mask=m, other=0.0)
    tl.store(y + row * W + cols, acc, mask=m)


def blur(x, sigma):                         # (N,C,H,W) float32, separable Gaussian per channel, replicate pad (Triton:
    k = gauss1d(sigma); r = k.numel() // 2  # cuDNN runs these 1-channel convolutions as slow implicit GEMMs)
    n, c, h, w = x.shape; x = x.contiguous(); t = torch.empty_like(x); y = torch.empty_like(x)
    g = (n * c * h, triton.cdiv(w, 128))
    _blur1[g](x, t, k, h, w, R=r, VERT=False, BW=128); _blur1[g](t, y, k, h, w, R=r, VERT=True, BW=128)
    return y


def grid(h, w):                             # identity sampling grid (1,H,W,2) in grid_sample units, and px -> units scale
    if (h, w) not in _GRID:
        ys, xs = torch.meshgrid(torch.arange(h, device=dev, dtype=torch.float32), torch.arange(w, device=dev, dtype=torch.float32), indexing="ij")
        k = torch.tensor([2 / (w - 1), 2 / (h - 1)], device=dev)
        _GRID[(h, w)] = (torch.stack([xs, ys], -1)[None] * k - 1, k)
    return _GRID[(h, w)]


def warp(img, flow, mode="bilinear"):       # sample img at x + flow(x); img (N,C,H,W) (or N=1, broadcast), flow (N,2,H,W) in img px
    n, c, h, w = img.shape
    base, k = grid(h, w)
    g = torch.addcmul(base.to(flow.dtype), flow.permute(0, 2, 3, 1), k.to(flow.dtype))
    if n == 1 and g.shape[0] > 1: img = img.expand(g.shape[0], c, h, w)
    return F.grid_sample(img, g, mode=mode, padding_mode="border", align_corners=True)


def _grads(g):
    gx = (F.pad(g, (1, 1, 0, 0), mode="replicate")[..., 2:] - F.pad(g, (1, 1, 0, 0), mode="replicate")[..., :-2]) * 0.5
    gy = (F.pad(g, (0, 0, 1, 1), mode="replicate")[..., 2:, :] - F.pad(g, (0, 0, 1, 1), mode="replicate")[..., :-2, :]) * 0.5
    return gx, gy


def lk_flow(I0, I1, levels=4, iters=4, sigma_w=2.0):
    """dense flow u with I1(x + u) ~ I0(x); I0/I1 (N,1,H,W) float. Coarse-to-fine, Gauss-weighted 2x2 LK per pixel."""
    p0, p1 = [I0], [I1]
    for _ in range(levels - 1):
        p0.append(F.avg_pool2d(p0[-1], 2)); p1.append(F.avg_pool2d(p1[-1], 2))
    u = torch.zeros((I0.shape[0], 2, *p0[-1].shape[-2:]), device=dev)
    for L in range(levels - 1, -1, -1):
        a, b = p0[L], p1[L]
        if u.shape[-2:] != a.shape[-2:]:
            u = F.interpolate(u, size=a.shape[-2:], mode="bilinear", align_corners=False) * 2
        for _ in range(iters):
            bw = warp(b, u)
            gx, gy = _grads((a + bw) * 0.5)
            it = bw - a
            S = blur(torch.cat([gx * gx, gx * gy, gy * gy, gx * it, gy * it], 1), sigma_w)
            sxx, sxy, syy, sxt, syt = S[:, 0:1], S[:, 1:2], S[:, 2:3], S[:, 3:4], S[:, 4:5]
            reg = 1e-4
            det = (sxx + reg) * (syy + reg) - sxy * sxy
            du = (-(syy + reg) * sxt + sxy * syt) / det
            dv = (sxy * sxt - (sxx + reg) * syt) / det
            u = u + torch.cat([du, dv], 1).clamp(-2, 2)
        u = blur(u, 1.0)                                       # light regularisation
    return u


@triton.jit
def _cub(t):                                # PyTorch's bicubic weights (A = -0.75) for taps -1, 0, 1, 2
    A = -0.75
    x0 = t + 1.0; x2 = 1.0 - t; x3 = 2.0 - t
    w0 = ((A * x0 - 5.0 * A) * x0 + 8.0 * A) * x0 - 4.0 * A
    w1 = ((A + 2.0) * t - (A + 3.0)) * t * t + 1.0
    w2 = ((A + 2.0) * x2 - (A + 3.0)) * x2 * x2 + 1.0
    w3 = ((A * x3 - 5.0 * A) * x3 + 8.0 * A) * x3 - 4.0 * A
    return w0, w1, w2, w3


@triton.jit
def _up(oy, ox, rh, rw, h, w):              # F.interpolate(bilinear, align_corners=False) source taps for output pixel
    fy = tl.maximum((oy.to(tl.float32) + 0.5) * rh - 0.5, 0.0); fx = tl.maximum((ox.to(tl.float32) + 0.5) * rw - 0.5, 0.0)
    y0 = fy.to(tl.int32); x0 = fx.to(tl.int32); ly = fy - y0; lx = fx - x0
    y1 = tl.minimum(y0 + 1, h - 1); x1 = tl.minimum(x0 + 1, w - 1)
    return y0 * w + x0, y0 * w + x1, y1 * w + x0, y1 * w + x1, lx, ly


@triton.jit
def _bil(ptr, o00, o01, o10, o11, lx, ly, m):
    a = tl.load(ptr + o00, mask=m, other=0.0).to(tl.float32); b = tl.load(ptr + o01, mask=m, other=0.0).to(tl.float32)
    c = tl.load(ptr + o10, mask=m, other=0.0).to(tl.float32); d = tl.load(ptr + o11, mask=m, other=0.0).to(tl.float32)
    return (a * (1.0 - lx) + b * lx) * (1.0 - ly) + (c * (1.0 - lx) + d * lx) * ly


@triton.jit
def _mismatch(U, HL, ik, Lr, ic, E, h, w, hq, wq, Hh, Wh, sx, sy, rh, rw, BLK: tl.constexpr):
    """coarse gate input at 1/4 size: mean over each 4x4 block of |L_t - L_k warped| (bilinear: L is a low-pass)"""
    j = tl.program_id(1); q = tl.program_id(0) * BLK + tl.arange(0, BLK); m = q < hq * wq
    qi = q // wq; qj = q % wq; HW = Hh * Wh; hw = h * w
    Lk = HL + tl.load(ik + j) * 2 * HW + HW; Lt = Lr + tl.load(ic) * HW; ub = U + j * 2 * hw
    acc = tl.zeros([BLK], tl.float32)
    for a in tl.static_range(4):
        for b in tl.static_range(4):
            oy = qi * 4 + a; ox = qj * 4 + b
            o00, o01, o10, o11, lx, ly = _up(oy, ox, rh, rw, h, w)
            X = tl.minimum(tl.maximum(ox + _bil(ub, o00, o01, o10, o11, lx, ly, m) * sx, 0.0), Wh - 1.0)
            Y = tl.minimum(tl.maximum(oy + _bil(ub + hw, o00, o01, o10, o11, lx, ly, m) * sy, 0.0), Hh - 1.0)
            x0 = X.to(tl.int32); y0 = Y.to(tl.int32); tx = X - x0; ty = Y - y0
            x1 = tl.minimum(x0 + 1, Wh - 1); y1 = tl.minimum(y0 + 1, Hh - 1)
            v = _bil(Lk, y0 * Wh + x0, y0 * Wh + x1, y1 * Wh + x0, y1 * Wh + x1, tx, ty, m)
            acc += tl.abs(tl.load(Lt + oy * Wh + ox, mask=m, other=0.0) - v)
    tl.store(E + j * hq * wq + q, acc / 16.0, mask=m)


@triton.jit
def _merge(U, Wg, E, HL, ik, Yr, Lr, ic, Hm, Ws, h, w, hq, wq, Hh, Wh, sx, sy, rh, rw, rqh, rqw, itl,
           NB: tl.constexpr, USE_E: tl.constexpr, BLK: tl.constexpr):
    """per output pixel: for each neighbour, upsample its flow and gate weight, bicubic-sample its HF at the moved
    position and accumulate; writes the gated mean HF and the weight sum"""
    p = tl.program_id(0) * BLK + tl.arange(0, BLK); m = p < Hh * Wh
    oy = p // Wh; ox = p % Wh; HW = Hh * Wh; hw = h * w; c = tl.load(ic)
    o00, o01, o10, o11, lx, ly = _up(oy, ox, rh, rw, h, w)
    q00, q01, q10, q11, qx, qy = _up(oy, ox, rqh, rqw, hq, wq)
    acc = tl.load(Yr + c * HW + p, mask=m, other=0.0) - tl.load(Lr + c * HW + p, mask=m, other=0.0)
    ws = tl.full([BLK], 1.0, tl.float32)
    for j in tl.static_range(NB):
        ub = U + j * 2 * hw
        wk = _bil(Wg + j * hw, o00, o01, o10, o11, lx, ly, m)
        if USE_E:
            g = tl.minimum(tl.maximum(1.0 - _bil(E + j * hq * wq, q00, q01, q10, q11, qx, qy, m) * itl, 0.0), 1.0)
            wk = wk * g * g
        X = ox + _bil(ub, o00, o01, o10, o11, lx, ly, m) * sx
        Y = oy + _bil(ub + hw, o00, o01, o10, o11, lx, ly, m) * sy
        xf = tl.floor(X); yf = tl.floor(Y); xi = xf.to(tl.int32); yi = yf.to(tl.int32)
        a0, a1, a2, a3 = _cub(X - xf); b0, b1, b2, b3 = _cub(Y - yf)
        c0 = tl.minimum(tl.maximum(xi - 1, 0), Wh - 1); c1 = tl.minimum(tl.maximum(xi, 0), Wh - 1)
        c2 = tl.minimum(tl.maximum(xi + 1, 0), Wh - 1); c3 = tl.minimum(tl.maximum(xi + 2, 0), Wh - 1)
        hb = HL + tl.load(ik + j) * 2 * HW
        v = tl.zeros([BLK], tl.float32)
        for d in tl.static_range(4):
            r = tl.minimum(tl.maximum(yi + (d - 1), 0), Hh - 1) * Wh
            row = (a0 * tl.load(hb + r + c0, mask=m, other=0.0).to(tl.float32) + a1 * tl.load(hb + r + c1, mask=m, other=0.0).to(tl.float32)
                   + a2 * tl.load(hb + r + c2, mask=m, other=0.0).to(tl.float32) + a3 * tl.load(hb + r + c3, mask=m, other=0.0).to(tl.float32))
            if d == 0: v += b0 * row
            elif d == 1: v += b1 * row
            elif d == 2: v += b2 * row
            else: v += b3 * row
        acc += wk * v; ws += wk
    tl.store(Hm + p, acc / ws, mask=m); tl.store(Ws + p, ws, mask=m)


@triton.jit
def _gain(Yr, Lr, ic, Hm, Ws, Out, Hh, Wh, cap, BLK: tl.constexpr):
    """restore local contrast x min(cap, sqrt(rms5(H_t) / rms5(mean))) where anything was merged; 10-bit int out"""
    p = tl.program_id(0) * BLK + tl.arange(0, BLK); m = p < Hh * Wh
    oy = p // Wh; ox = p % Wh; HW = Hh * Wh; c = tl.load(ic); yb = Yr + c * HW; lb = Lr + c * HW
    s1 = tl.zeros([BLK], tl.float32); s2 = tl.zeros([BLK], tl.float32)
    for dy in tl.static_range(5):
        r = tl.minimum(tl.maximum(oy + (dy - 2), 0), Hh - 1) * Wh
        for dx in tl.static_range(5):
            o = r + tl.minimum(tl.maximum(ox + (dx - 2), 0), Wh - 1)
            hv = tl.load(yb + o, mask=m, other=0.0) - tl.load(lb + o, mask=m, other=0.0); mv = tl.load(Hm + o, mask=m, other=0.0)
            s1 += hv * hv; s2 += mv * mv
    g = tl.sqrt(tl.sqrt(s1 / 25.0) / (tl.sqrt(s2 / 25.0) + 0.5))
    g = tl.minimum(tl.maximum(g, 1.0), cap)
    g = tl.where(tl.load(Ws + p, mask=m, other=1.0) > 1.01, g, 1.0)
    y = tl.load(lb + p, mask=m, other=0.0) + tl.load(Hm + p, mask=m, other=0.0) * g
    y = tl.minimum(tl.maximum(tl.floor(y + 0.5), 64.0), 940.0)
    tl.store(Out + p, y.to(tl.int16), mask=m)


GRAPHS = True                               # False: no CUDA graphs (they keep their working memory for good)


class Graphed:
    """fixed-shape fn(*tensors) -> tensor replayed as a CUDA graph after 2 eager warm-ups (the ~240 small launches of
    one LK flow cost ~20 ms of Python; the replay is one call). The output buffer is reused: clone what you keep."""

    def __init__(self, fn):
        self.fn, self.n, self.g = fn, 0, None

    def __call__(self, *xs):
        if not GRAPHS: return self.fn(*xs)
        if self.g is None:
            self.n += 1
            if self.n <= 2:
                return self.fn(*xs)
            self.st = [x.clone() for x in xs]
            self.g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.g, capture_error_mode="thread_local"):   # the encoder thread syncs on events
                self.out = self.fn(*self.st)
        else:
            for a, b in zip(self.st, xs): a.copy_(b)
        self.g.replay()
        return self.out


def flow_pair(a, b):                        # both directions in one batch: (2,2,h,w) = [a->b, b->a]
    return lk_flow(torch.cat([a, b]), torch.cat([b, a]))


class Reader:
    """decodes source + render on its own thread into a ring of pinned buffers (the main thread only uploads)"""

    def __init__(self, src, ren, h, w, Hh, Wh, n=8):
        import queue, threading
        self.src, self.ren = src, ren
        self.lo = [torch.empty((h, w), dtype=torch.uint8, pin_memory=True) for _ in range(n)]
        self.hi = [torch.empty((Hh, Wh), dtype=torch.int16, pin_memory=True) for _ in range(n)]
        self.ev, self.n, self.err = [None] * n, n, None
        self.q = queue.Queue(maxsize=n - 3); self.th = threading.Thread(target=self._run, daemon=True); self.th.start()

    def _run(self):
        try:
            for i, (fs, fr) in enumerate(zip(self.src, self.ren)):
                k = i % self.n
                if self.ev[k] is not None: self.ev[k].synchronize(); self.ev[k] = None
                self.lo[k].numpy()[:] = fs.to_ndarray(format="gray")
                pl = [np.frombuffer(p, np.uint16).reshape(p.height, p.line_size // 2)[:, :p.width] for p in fr.planes]
                self.hi[k].numpy()[:] = pl[0].view(np.int16)
                self.q.put((k, (pl[1].copy(), pl[2].copy())))
        except Exception as e:
            self.err = e
        self.q.put(None)

    def get(self):                          # -> (lo (h,w) uint8 GPU, hi (H,W) int16 GPU, uv) or None
        it = self.q.get()
        if it is None:
            if self.err: raise self.err
            return None
        k, uv = it
        lo, hi = self.lo[k].to(dev, non_blocking=True), self.hi[k].to(dev, non_blocking=True)
        self.ev[k] = torch.cuda.Event(); self.ev[k].record()
        return lo, hi, uv


def compose(u_ab, u_bc):                    # a->b then b->c, both "sample-at" flows
    return u_ab + warp(u_bc, u_ab)


class Encoder:
    """x264 on its own thread: the main thread hands over the luma as a pinned int16 copy + CUDA event and moves on."""

    def __init__(self, co, so, H, W):
        import queue, threading
        self.co, self.so, self.H, self.W = co, so, H, W
        self.q = queue.Queue(maxsize=4); self.ring = [torch.empty((H, W), dtype=torch.int16, pin_memory=True) for _ in range(6)]; self.k = 0
        self.err = None; self.th = threading.Thread(target=self._run, daemon=True); self.th.start()

    def put(self, y, uv):                   # y (H,W) int16 on the GPU, uv: numpy chroma planes
        if self.err: raise self.err
        buf = self.ring[self.k % 6]; self.k += 1
        buf.copy_(y, non_blocking=True); ev = torch.cuda.Event(); ev.record()
        self.q.put((buf, ev, uv))

    def _run(self):
        try:
            while True:
                it = self.q.get()
                if it is None: break
                buf, ev, (u_, v_) = it; ev.synchronize()
                fr = av.VideoFrame(self.W, self.H, self.so.pix_fmt)
                pl = [np.frombuffer(p, np.uint16).reshape(p.height, p.line_size // 2) for p in fr.planes]
                if self.so.pix_fmt == "p010le":            # NVENC: 10 bits in the high bits, chroma interleaved
                    np.left_shift(buf.numpy().view(np.uint16), 6, out=pl[0][:, :self.W])
                    uv = pl[1][:, :self.W].reshape(self.H // 2, self.W // 2, 2)
                    np.left_shift(u_, 6, out=uv[..., 0]); np.left_shift(v_, 6, out=uv[..., 1])
                else:
                    for q, arr in zip(pl, (buf.numpy().view(np.uint16), u_, v_)): q[:, :arr.shape[1]] = arr
                for pk in self.so.encode(fr): self.co.mux(pk)
        except Exception as e:
            self.err = e

    def close(self):
        self.q.put(None); self.th.join()
        if self.err: raise self.err
        for pk in self.so.encode(): self.co.mux(pk)


class MCCore:
    """The merge as a stream (used by this tool and inside the render, hybrid_recavsr.py --mc-lock).
    push(lo, y, payload): lo = source luma (h,w) 0..255 on the GPU, y = render luma (H,W) float in 10-bit code values
    (64..940); frames come out R frames later through out(y16, payload, mask): y16 (H,W) int16 on the GPU (a reused
    buffer: use it before the next push). end() drains the stream (a shot end or the end of the input)."""

    def __init__(self, Hl, Wl, Hh, Wh, out, radius=4, tau=10.0, fb=1.0, sigma_e=3.0, tau_l=12.0, gain_cap=1.3, sigma_hf=2.5,
                 want_mask=False):
        self.Hl, self.Wl, self.Hh, self.Wh, self.out, self.R = Hl, Wl, Hh, Wh, out, radius
        self.tau, self.fb, self.sigma_e, self.tau_l, self.gain_cap, self.sigma_hf = tau, fb, sigma_e, tau_l, gain_cap, sigma_hf
        self.sx, self.sy, self.want_mask = Wh / Wl, Hh / Hl, want_mask
        self.R2 = R2 = 2 * radius + 2           # ring slots: frames t-R .. t+R plus the one being loaded
        self.ring = dict(raw=torch.zeros((R2, 1, Hl, Wl), device=dev), ylr=torch.zeros((R2, 1, Hl, Wl), device=dev),
                         fwd=torch.zeros((R2, 2, Hl, Wl), device=dev), bwd=torch.zeros((R2, 2, Hl, Wl), device=dev),
                         Y=torch.zeros((R2, 1, Hh, Wh), device=dev), L=torch.zeros((R2, 1, Hh, Wh), device=dev),
                         HL=torch.zeros((R2, 2, Hh, Wh), device=dev, dtype=torch.half))
        self.stats = torch.zeros((), device=dev); self.frames = 0
        self.flow = Graphed(flow_pair); self.full = Graphed(lambda *ix: self._core(*ix)[0])
        self.n_in = self.n_out = 0; self.pay = {}

    def push(self, lo, y, payload):
        j = self.n_in; sl = j % self.R2; r = self.ring
        y8 = lo.float()[None, None] / 255; y = y.float()[None, None]
        L = blur(y, self.sigma_hf)                                    # HR split: L low-pass, H = Y - L
        r["raw"][sl] = y8[0]; r["ylr"][sl] = blur(y8, 1.2)[0]; r["Y"][sl] = y[0]; r["L"][sl] = L[0]
        r["HL"][sl] = torch.cat([y - L, L], 1)[0].half()
        if j > 0:
            f2 = self.flow(r["ylr"][(j - 1) % self.R2][None], r["ylr"][sl][None])
            r["fwd"][(j - 1) % self.R2] = f2[0]; r["bwd"][sl] = f2[1]
        self.pay[j] = payload; self.n_in += 1
        while self.n_in - 1 - self.n_out >= self.R:
            self._emit(self.n_out, self.n_in - 1); self.n_out += 1

    def end(self):
        while self.n_out < self.n_in:
            self._emit(self.n_out, self.n_in - 1); self.n_out += 1
        self.n_in = self.n_out = 0

    def _core(self, ic, sp, bp, sm, bm, ik):
        """frame in slot ic; all its neighbours (slots ik) in one batch. Flows t->k are composed from adjacent flows
        (steps sp/sm), the k->t flows for the forward-backward check built incrementally (backs bp/bm).
        Fixed shapes once the window is full: replayed as one CUDA graph."""
        r = self.ring; U, B = [], []; Hl, Wl, Hh, Wh, sx, sy = self.Hl, self.Wl, self.Hh, self.Wh, self.sx, self.sy
        for S_, Bk in ((r["fwd"][sp], r["bwd"][bp]), (r["bwd"][sm], r["fwd"][bm])):
            u = back = None
            for d in range(S_.shape[0]):
                u = S_[d:d + 1] if u is None else compose(u, S_[d:d + 1])
                back = Bk[d:d + 1] if back is None else compose(Bk[d:d + 1], back)
                U.append(u); B.append(back)
        n = len(U)
        if n == 0:
            return r["Y"][ic][0, 0].round().clamp(64, 940).to(torch.int16), None
        U, B = torch.cat(U).contiguous(), torch.cat(B)
        fb = (U + warp(B, U)).norm(dim=1, keepdim=True)
        e = blur((r["raw"][ic] - warp(r["raw"][ik], U)).abs(), self.sigma_e) * 255
        w = ((fb < self.fb).float() * (1 - e / self.tau).clamp(0, 1) ** 2).contiguous()  # (n,1,h,w)
        self.stats.add_(w.mean() * n / (2 * self.R))
        hq, wq = Hh // 4, Wh // 4; Ep = w
        if self.tau_l > 0:     # the render's own coarse structure must line up too (real edges, not invented HF):
            Ep = torch.empty((n, 1, hq, wq), device=dev)                                   # a smooth mask, at 1/4 size
            _mismatch[(triton.cdiv(hq * wq, 128), n)](U, r["HL"], ik, r["L"], ic, Ep, Hl, Wl, hq, wq, Hh, Wh, sx, sy, Hl / Hh, Wl / Wh, BLK=128)
            Ep = blur(Ep, 0.5)
        Hm = torch.empty((Hh, Wh), device=dev); Ws = torch.empty_like(Hm); y = torch.empty((Hh, Wh), device=dev, dtype=torch.int16)
        nb = triton.cdiv(Hh * Wh, 256)
        _merge[(nb,)](U, w, Ep, r["HL"], ik, r["Y"], r["L"], ic, Hm, Ws, Hl, Wl, hq, wq, Hh, Wh, sx, sy, Hl / Hh, Wl / Wh,
                      hq / Hh, wq / Wh, 1.0 / max(self.tau_l, 1e-6), NB=n, USE_E=self.tau_l > 0, BLK=256)
        _gain[(nb,)](r["Y"], r["L"], ic, Hm, Ws, y, Hh, Wh, self.gain_cap, BLK=256)
        return y, w.mean(0, keepdim=True) * n / (2 * self.R)

    def _emit(self, t, last):               # neighbours of t inside [0, last]
        R, sl = self.R, (lambda j: j % self.R2)
        idx = lambda l: torch.tensor(l, dtype=torch.long, device=dev)
        kp = [k for k in range(t + 1, t + R + 1) if k <= last]; km = [k for k in range(t - 1, t - R - 1, -1) if k >= 0]
        key, ix = (sl(t), len(kp), len(km)), None           # the same few index sets come back: made once, not uploaded every frame
        if not hasattr(self, "_ix"): self._ix = {}
        ix = self._ix.get(key)
        if ix is None:
            ix = self._ix[key] = (idx([sl(t)]), idx([sl(k - 1) for k in kp]), idx([sl(k) for k in kp]),
                                  idx([sl(k + 1) for k in km]), idx([sl(k) for k in km]), idx([sl(k) for k in kp + km]))
        if len(kp) == len(km) == R and not self.want_mask:
            y, m = self.full(*ix), None
        else:
            y, m = self._core(*ix)
        self.frames += 1
        self.out(y, self.pay.pop(t), m)

    def lock_weight(self):                  # mean share of the 2R neighbours accepted
        return float(self.stats) / max(1, self.frames)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source"); ap.add_argument("render"); ap.add_argument("out")
    ap.add_argument("--start", type=int, default=0); ap.add_argument("--src-offset", type=int, default=0); ap.add_argument("--frames", type=int, default=10**9)
    ap.add_argument("--radius", type=int, default=4); ap.add_argument("--tau", type=float, default=10.0)
    ap.add_argument("--fb", type=float, default=1.0); ap.add_argument("--gain-cap", type=float, default=1.3)
    ap.add_argument("--sigma-hf", type=float, default=2.5); ap.add_argument("--sigma-e", type=float, default=3.0); ap.add_argument("--tau-l", type=float, default=12.0); ap.add_argument("--preset", default="fast"); ap.add_argument("--codec", default="x264", choices=["x264", "nvenc", "x264-lossless"]); ap.add_argument("--q", type=float, default=14); ap.add_argument("--debug", action="store_true")
    a = ap.parse_args()
    R = a.radius

    cs, cr = av.open(a.source), av.open(a.render)
    vs, vr = cs.streams.video[0], cr.streams.video[0]
    vs.thread_type = vr.thread_type = "AUTO"
    fps = vr.average_rate
    def frames(c, v, off):                    # off: the render starts at source frame `off` (a --start render)
        for i, f in enumerate(c.decode(v)):
            if i < a.start + off: continue
            if i >= a.start + off + a.frames: return
            yield f
    src = frames(cs, vs, a.src_offset); ren = frames(cr, vr, 0)

    co = av.open(a.out, "w")
    if a.codec == "nvenc":                  # HEVC 10-bit on the GPU's video engine: no CPU encode (an intermediate for x265)
        so = co.add_stream("hevc_nvenc", rate=fps); so.width, so.height, so.pix_fmt = vr.width, vr.height, "p010le"
        so.options = {"preset": "p7", "tune": "hq", "rc": "constqp", "qp": str(int(a.q)), "profile": "main10", "bf": "0",
                      "color_primaries": "bt709", "color_trc": "bt709", "colorspace": "bt709"}
    else:
        so = co.add_stream("libx264", rate=fps); so.width, so.height, so.pix_fmt = vr.width, vr.height, "yuv420p10le"
        q = {"qp": "0"} if a.codec == "x264-lossless" else {"crf": str(a.q)}
        so.options = {**q, "preset": "ultrafast" if a.codec == "x264-lossless" else a.preset,
                      "x264-params": "bframes=0:colorprim=bt709:transfer=bt709:colormatrix=bt709:sliced-threads=0"}
        so.codec_context.thread_type = "FRAME"
    ain = cr.streams.audio[0] if (cr.streams.audio and a.start == 0 and a.frames >= 10**9) else None
    aout = co.add_stream_from_template(ain) if ain is not None else None
    dbg = None
    if a.debug:
        dbg = av.open(a.out.replace(".mp4", "_gate.mp4"), "w")
        sd = dbg.add_stream("libx264", rate=fps); sd.width, sd.height, sd.pix_fmt = vr.width, vr.height, "yuv420p"
        sd.options = {"crf": "20", "preset": "fast"}

    Hh, Wh = vr.height, vr.width
    Wl, Hl = vs.width, vs.height
    enc = Encoder(co, so, Hh, Wh)
    rd = Reader(src, ren, Hl, Wl, Hh, Wh)

    def out(y, uv, m):
        enc.put(y, uv)
        if dbg is not None and m is not None:
            m = F.interpolate(m, size=(Hh, Wh), mode="bilinear", align_corners=False).clamp(0, 1)
            vis = (((y.float() - 64) / 876) * 0.5 + m[0, 0] * 0.5).mul(255).clamp(0, 255).byte().cpu().numpy()
            for pk in sd.encode(av.VideoFrame.from_ndarray(np.stack([vis, vis, vis], -1), format="rgb24")): dbg.mux(pk)

    mc = MCCore(Hl, Wl, Hh, Wh, out, R, a.tau, a.fb, a.sigma_e, a.tau_l, a.gain_cap, a.sigma_hf, want_mask=a.debug)
    while (it := rd.get()) is not None:
        lo, hi, uv = it
        mc.push(lo, hi.float(), uv)
    mc.end(); out_n = mc.frames; stats = mc.stats
    enc.close()
    if ain is not None:                       # audio copied unchanged
        ca = av.open(a.render)
        for pk in ca.demux(ca.streams.audio[0]):
            if pk.dts is None: continue
            pk.stream = aout; co.mux(pk)
    co.close()
    if dbg is not None:
        for pk in sd.encode(): dbg.mux(pk)
        dbg.close()
    print(f"{out_n} frames, mean lock weight {float(stats) / max(1, out_n):.3f} (share of the {2 * R} neighbours accepted)")


if __name__ == "__main__":
    with torch.inference_mode():
        main()
