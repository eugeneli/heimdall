"""The ReCaVSR render engine's frame plumbing (used by hybrid_recavsr.py; not a command line tool).

  decode thread (rgb24, pinned) -> GPU copy of each source frame (uploaded once)
     -> Engine.step / decode (standalone/fast_recavsr_core.py) -> resize to the output size
     -> StaticLock: steadies invented detail on still areas -> halo clamp + 30% chroma anchor to the source
     -> [MC-StaticLock on shots where the camera moves] -> midtone grain
     -> GPU BT.709 limited-range 10-bit yuv420p planes -> pinned -> encoder thread (x264 or SVT-AV1)

Every shot is processed on its own: nothing leaks across a cut.
"""
import os
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
import math, queue, sys, threading, time
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE))

MODELS = Path(os.environ.get("RECAVSR_MODELS_DIR", str(HERE / "models" / "recavsr")))
SL_W, SL_GAIN, SL_K = 16, 0.6, 3.0            # StaticLock: window, grain share, threshold scale
HALO, ANCHOR, GRAIN_SIGMA, GRAIN_SEED = 0.08, 0.3, 0.004, 1234   # halo clamp, chroma anchor, midtone grain
KR, KB = 0.2126, 0.0722
POST_BATCH_PX = 4 * 1440 * 960               # post batch = frames per stage call: 4 at <=1440x960 (720native), 2 above


def settings(**kw):
    """what Post reads: chroma anchor strength, MC-StaticLock mode (off / on / auto) and, for auto, the shots it is on for"""
    return SimpleNamespace(**{**dict(chroma_anchor=ANCHOR, mc_lock="off", mc_shots=set()), **kw})


# ============================================================================================== runtime
class Runtime:
    """Heavy imports + the loaded model (once per process)."""

    def __init__(self):
        sys.path.insert(0, str(HERE / "standalone"))
        import torch, numpy as np
        import torch.nn.functional as F
        from recavsr import loader
        from recavsr.session import block_schedule, padded_size, scaled_size
        import fast_recavsr_core as FC
        import fast_recavsr_post as FP
        self.torch, self.np, self.F, self.FC, self.FP = torch, np, F, FC, FP
        self.block_schedule, self.padded_size, self.scaled_size = block_schedule, padded_size, scaled_size
        self.model = loader.load(str(MODELS / "transformer_int8_convrot.safetensors"),
                                 str(MODELS / "flashdecoder.safetensors"), str(MODELS / "prompt.safetensors"))
        self.device = self.model.device
        self.lw = torch.tensor([0.299, 0.587, 0.114], device=self.device)
        self.k5 = torch.tensor([.5, 1, 1, 1, .5], device=self.device) / 4      # static-lock lp5 taps (built once: no sync)
        self._lz = {}

    def lanczos(self, n_in, n_out, a=3):
        """(n_out, n_in) fp32 Lanczos-a resampling matrix: half-pixel centres, support widened by the scale factor when
        downscaling (anti-aliased, like swscale), edge taps clamped (replicate) and rows normalised to 1."""
        key = (n_in, n_out, a)
        if key not in self._lz:
            torch = self.torch
            sc = n_in / n_out
            f = max(sc, 1.0)
            x = (torch.arange(n_out, dtype=torch.float64) + 0.5) * sc - 0.5
            p = int(math.ceil(a * f)) + 2
            j = torch.arange(-p, n_in + p, dtype=torch.float64)
            d = (j[None, :] - x[:, None]) / f
            w = torch.where(d.abs() < a, torch.sinc(d) * torch.sinc(d / a), torch.zeros_like(d))
            m = torch.zeros((n_out, n_in), dtype=torch.float64)
            m.index_add_(1, j.long().clamp(0, n_in - 1), w)
            self._lz[key] = (m / m.sum(1, keepdim=True)).float().to(self.device)
        return self._lz[key]

    def resize(self, x, size):
        """(n,c,h,w) fp32 -> (n,c,H,W) separable Lanczos-3 (two fp32 GEMMs, TF32 off)."""
        h, w = x.shape[-2:]
        if (h, w) == tuple(size):
            return x
        mh, mw = self.lanczos(h, size[0]), self.lanczos(w, size[1])
        if size[1] * h <= size[0] * w:                  # cheaper order first
            return mh @ (x @ mw.t())
        return (mh @ x) @ mw.t()


# ============================================================================================== source reader
PTS = {}                    # video -> all its timestamps, sorted, if the caller has them: no packet scan up to the start, which takes minutes far into
#                             a long file


class Reader:
    """Frames [start, start+count) by presentation order, decoded ONCE at the native LR size (rgb24, pinned) in a
    background thread. All upscaling of the source happens on the GPU. get() returns None at the end."""

    def __init__(self, src, start, count, lr_wh, torch):
        import av
        self.torch, self.stop = torch, False         # stop: nobody wants the rest
        self.av, self.src, self.start, self.count = av, str(src), start, count
        self.lr_wh = lr_wh
        self.q = queue.Queue(maxsize=300)
        self.t0, self.t0_ready, self.err = None, threading.Event(), None
        self.busy = 0.0
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()

    def _convert(self, f):
        import deinterlace
        a = f.reformat(width=self.lr_wh[0], height=self.lr_wh[1], format="rgb24", interpolation="LANCZOS", src_colorspace=deinterlace.matrix(f)).to_ndarray()
        t = self.torch.empty(a.shape, dtype=self.torch.uint8, pin_memory=True)
        t.numpy()[...] = a
        return t

    def _run(self):
        import deinterlace
        av = self.av
        try:
            c = av.open(self.src)
            vs = c.streams.video[0]
            pts = PTS.get(self.src)
            if pts is None:
                pts = []
                for p in c.demux(vs):
                    if p.pts is not None and not p.is_discard:
                        pts.append(p.pts)
                    if len(pts) > self.start + 64:
                        break
                pts.sort()
            if self.start >= len(pts):
                raise RuntimeError(f"--src-start {self.start} is beyond the input ({len(pts)} packets)")
            target = int(pts[self.start])
            # 30 frames early: after a seek to a non-IDR keyframe the decoder can drop that very frame (everything 1 late)
            vs.thread_type = "AUTO"
            n = 0
            for f in deinterlace.frames_at(c, vs, int(pts[max(0, self.start - 30)]), target):
                if self.stop: break
                if f.pts is None or f.pts < target:
                    continue
                if n == 0 and f.pts != target:
                    raise RuntimeError(f"decoder skipped frame {self.start} of {self.src}")
                if self.t0 is None:
                    self.t0 = float(f.pts * vs.time_base)
                    self.t0_ready.set()
                t = time.perf_counter()
                x = self._convert(f)
                self.busy += time.perf_counter() - t
                self.q.put(x)
                n += 1
                if n >= self.count:
                    break
            c.close()
            if n != self.count:
                raise RuntimeError(f"input ended after {n} frames, expected {self.count} (src-start {self.start})")
        except Exception as e:
            self.err = e
        finally:
            self.t0_ready.set()
            self.q.put(None)

    def get(self):
        x = self.q.get()
        if x is None:
            if self.err:
                raise self.err
            return None
        return x


class Store:
    """Job-local frame index -> pinned LR frame (from the reader, on demand) + a GPU copy uploaded at most once.
    src_hr(a, b) = the source anchor S: GPU Lanczos-3 of the LR frames straight to the output size. Both are evicted from behind."""

    def __init__(self, reader, rt, out_size, banded=False):
        self.r, self.rt, self.lr, self.g, self.s, self.n = reader, rt, {}, {}, {}, 0
        self.out_size = tuple(out_size)
        self.banded = banded             # fused chain: S from the 6-tap band of the Lanczos matrices (not dense GEMMs)
        self.done = False

    def pull_to(self, k):
        while self.n < k and not self.done:
            x = self.r.get()
            if x is None:
                self.done = True
                break
            self.lr[self.n] = x
            self.n += 1
        if self.n < k:
            raise RuntimeError(f"reader delivered {self.n} frames, {k} needed")

    def lr_range(self, a, b):          # (n,H,W,3) uint8 on the GPU for the core's LQ prep: each pinned frame is uploaded
        return self.gpu(None, a, b)     # once (async) and reused by S / static-lock / realism (no pageable stack + sync)

    def _g(self, i):
        if i not in self.g:
            self.g[i] = self.lr[i].to(self.rt.device, non_blocking=True)
        return self.g[i]

    def gpu(self, d, a, b, keep=True):  # (n,H,W,3) uint8 LR on the GPU (d kept for call compatibility; always the LR)
        if not keep:                    # one-off reads (sl_median's 256-frame calibration) must not fill the cache
            dev = self.rt.device
            return self.rt.torch.stack([self.g[i] if i in self.g else self.lr[i].to(dev, non_blocking=True)
                                        for i in range(a, b)])
        return self.rt.torch.stack([self._g(i) for i in range(a, b)])

    def src_hr_u8(self, a, b):         # (n,3,H,W) uint8 (rounded/clamped like an 8-bit swscale frame)
        """S frames, computed once each on the GPU and kept as uint8 until the last stage (realism) consumed them."""
        miss = [i for i in range(a, b) if i not in self.s]
        if miss:
            x = self.gpu(None, miss[0], miss[-1] + 1)
            if self.banded:
                rt, (H, W) = self.rt, self.out_size
                y = rt.FP.lanczos_u8(x, rt.lanczos(x.shape[1], H), rt.lanczos(x.shape[2], W))
            else:
                y = self.rt.resize(x.permute(0, 3, 1, 2).float(), self.out_size).round_().clamp_(0, 255).to(self.rt.torch.uint8)
            for k, i in enumerate(range(miss[0], miss[-1] + 1)):
                self.s[i] = y[k]
            if (miss[0], miss[-1] + 1) == (a, b):
                return y
        return self.rt.torch.stack([self.s[i] for i in range(a, b)])

    def s_frame(self, i):              # (3,H,W) uint8 S of one frame (no stacking copy when cached)
        return self.s[i] if i in self.s else self.src_hr_u8(i, i + 1)[0]


    def drop_s(self, below):
        for i in [i for i in self.s if i < below]:
            del self.s[i]

    def evict(self, below, below_g):
        for d, lo in ((self.lr, below), (self.g, below_g)):
            for i in [i for i in d if i < lo]:
                del d[i]


class ShotLR:
    """Shot-local view of the LR store for StaticLock."""

    def __init__(self, store, base):
        self.store, self.base = store, base

    def gpu(self, a, b):
        return self.store.gpu(self.store.lr, self.base + a, self.base + b)


# ============================================================================================== writer
class Writer:
    """BT.709 limited-range I420 planes ((1.5H, W) uint16, written in place on the GPU: slot() / commit()) -> pinned buffers
    (async copy + event) -> converter thread (VideoFrame) -> encoder thread (bframes=0, tagged bt709/tv)."""

    def __init__(self, rt, path, w, h, fps, preset, crf, pix_fmt, nbuf=6, per=8, batch=4):
        import av
        from av.video.reformatter import ColorRange, Colorspace
        assert w % 2 == 0 and h % 2 == 0, "4:2:0 needs even output dimensions"
        self.rt, self.av, self.fps, self.pix_fmt = rt, av, fps, pix_fmt
        self.CR, self.CS = ColorRange, Colorspace
        torch = rt.torch
        self.hi = pix_fmt != "yuv420p"
        self.dtype = torch.uint16 if self.hi else torch.uint8
        self.w, self.h = w, h
        self.bshape = (h * 3 // 2, w)
        self.pool = queue.Queue()
        for _ in range(nbuf):
            self.pool.put(torch.empty((per, *self.bshape), dtype=self.dtype, pin_memory=True))
        self.per, self.batch = per, batch
        self.q_in, self.q_enc = queue.Queue(), queue.Queue(maxsize=24)
        self.n, self.err = 0, None
        self.stall = 0.0
        self.conv_busy = self.enc_busy = 0.0
        self.preset, self.crf = preset, crf
        self.open(path)
        self.t_conv = threading.Thread(target=self._conv, daemon=True)
        self.t_enc = threading.Thread(target=self._enc, daemon=True)
        self.t_conv.start(); self.t_enc.start()
        self.last_put = None
        self.stage, self.sn = None, 0           # GPU I420 slots written in place by the fused realism kernel
        self.hook = None                        # hook(k, plane): edits frame k's (1.5H, W) I420 plane in place before upload

    def open(self, path):
        """the output file and its encoder: self.c, self.s"""
        w, h, fps, preset, crf, pix_fmt = self.w, self.h, self.fps, self.preset, self.crf, self.pix_fmt
        self.c = self.av.open(str(path), "w")
        codec = os.environ.get("RENDER_CODEC", "x264")          # x264 | av1 (hybrid_recavsr --codec) | x264-lossless (tests)
        s = self.c.add_stream("libsvtav1" if codec == "av1" else "libx264", rate=fps)
        s.width, s.height, s.pix_fmt = w, h, pix_fmt
        # PyAV opens the stream with thread_type SLICE, which makes libx264 cut each frame into 15 slices on 15 threads
        # (seen in the SEI): frame threading (x264's own default) is ~30% less encode time
        s.options = {"crf": str(crf), "preset": preset,
                     "x264-params": "bframes=0:colorprim=bt709:transfer=bt709:colormatrix=bt709:sliced-threads=0"}
        cc = s.codec_context
        cc.thread_type = "FRAME"
        if codec == "x264-lossless":
            s.options = {**{k: v for k, v in s.options.items() if k != "crf"}, "qp": "0", "preset": "ultrafast"}
        elif codec == "av1":
            s.options = {"preset": os.environ.get("SVT_PRESET", "5"), "crf": os.environ.get("SVT_CRF", "16"),
                         "svtav1-params": os.environ.get("SVT_PARAMS", "tune=0:enable-variance-boost=1:variance-boost-strength=2:variance-octile=5:enable-qm=1:qm-min=0:qm-max=8:sharpness=1:film-grain=0:keyint=240")}
            cc.thread_type = "AUTO"
        cc.colorspace, cc.color_primaries, cc.color_trc, cc.color_range = 1, 1, 1, 1
        self.s = s

    def slot(self):
        """(1.5H, W) GPU plane slot for the next frame; commit() after writing it."""
        if self.stage is None:
            self.stage, self.sn = self.rt.torch.empty((self.batch, *self.bshape), dtype=self.dtype, device=self.rt.device), 0
        return self.stage[self.sn]

    def commit(self):
        if self.hook:
            self.hook(self.n + self.sn, self.stage[self.sn])
        self.sn += 1
        if self.sn == self.batch:
            self._flush_stage()

    def _flush_stage(self):
        if self.stage is not None and self.sn:
            self._upload(self.stage[:self.sn])
        self.stage, self.sn = None, 0

    def _frame(self, a):
        fr = self.av.VideoFrame.from_ndarray(a, format=self.pix_fmt)
        fr.color_range, fr.colorspace = self.CR.MPEG, self.CS.ITU709
        return fr

    def _conv(self):
        n = 0
        try:
            while (item := self.q_in.get()) is not None:
                buf, k, ev = item
                ev.synchronize()
                t = time.perf_counter()
                arr = buf[:k].numpy()
                frames = []
                for a in arr:
                    fr = self._frame(a)
                    fr.pts = n; fr.time_base = 1 / self.fps; n += 1
                    frames.append(fr)
                self.pool.put(buf)
                self.conv_busy += time.perf_counter() - t
                for fr in frames:
                    self.q_enc.put(fr)
        except Exception as e:
            self.err = e
            while self.q_in.get() is not None:      # drain so producers never deadlock
                pass
        finally:
            self.q_enc.put(None)

    def _enc(self):
        fr = 0
        try:
            while (fr := self.q_enc.get()) is not None:
                t = time.perf_counter()
                for p in self.s.encode(fr):
                    self.c.mux(p)
                self.enc_busy += time.perf_counter() - t
            t = time.perf_counter()
            for p in self.s.encode():
                self.c.mux(p)
            self.c.close()
            self.enc_busy += time.perf_counter() - t
        except Exception as e:
            self.err = self.err or e
            while fr is not None and self.q_enc.get() is not None:      # (None has come already: nothing follows it)
                pass


    def _upload(self, v):
        k = v.shape[0]
        t = time.perf_counter()
        buf = self.pool.get()
        self.stall += time.perf_counter() - t
        buf[:k].copy_(v, non_blocking=True)
        ev = self.rt.torch.cuda.Event(); ev.record()
        self.q_in.put((buf, k, ev))
        self.n += k
        self.last_put = time.perf_counter()

    def close(self):
        self._flush_stage()
        t0 = time.perf_counter()
        self.q_in.put(None)
        self.t_conv.join(); self.t_enc.join()
        if self.err:
            raise self.err
        return self.n, time.perf_counter() - t0


# ============================================================================================== GPU post stages
def _sl_pool(x, k, F):                 # (T,1,h,w) centred box, same size
    p = [k // 2] * 4 if k % 2 else [k // 2 - 1, k // 2, k // 2 - 1, k // 2]
    return F.avg_pool2d(F.pad(x, p, mode="replicate"), k, 1)


GRAPHS = True            # False: no CUDA graphs (they keep their working memory for good): same result, a little slower
_SL_POOL = None
_SL_KEEP = None


class _GraphFn:
    """fn(*tensors) -> tensor(s) of fixed shapes, replayed as a CUDA graph after 2 eager warm-up calls (Triton compile,
    allocator). Inputs are copied into static buffers, except `fixed` positions, which must be the same tensor object
    every call. Outputs are the graph's own buffers: overwritten by the next call (clone what you keep)."""

    def __init__(self, torch, fn, fixed=()):
        self.t, self.fn, self.fixed, self.n, self.g = torch, fn, set(fixed), 0, None

    def __call__(self, *xs):
        t = self.t
        if not GRAPHS: return self.fn(*xs)
        if self.g is None:
            self.n += 1
            if self.n <= 2:
                return self.fn(*xs)
            self.st = [x if k in self.fixed else x.clone() for k, x in enumerate(xs)]
            self.g = t.cuda.CUDAGraph()
            global _SL_POOL
            if _SL_POOL is None:
                _SL_POOL = t.cuda.graph_pool_handle()   # one pool for every shot's graphs: no growth per shot
                global _SL_KEEP                         # a tiny graph that never dies keeps the pool's use count > 0: when
                _SL_KEEP = (t.cuda.CUDAGraph(), t.zeros(1, device=xs[0].device))   # a shot's graphs were freed (close())
                with t.cuda.graph(_SL_KEEP[0], pool=_SL_POOL, capture_error_mode="thread_local"):   # before the next shot
                    _SL_KEEP = _SL_KEEP + (_SL_KEEP[1] + 1,)   # captured, PyTorch asserted use_count > 0
            with t.cuda.graph(self.g, pool=_SL_POOL, capture_error_mode="thread_local"):   # the writer thread uses the GPU too
                self.out = self.fn(*self.st)
        else:
            for k, (a, b) in enumerate(zip(self.st, xs)):
                if k in self.fixed:
                    assert a is b
                else:
                    a.copy_(b)
        self.g.replay()
        return self.out


class StaticLock:
    """Static detail lock for ONE shot of n frames, shot-local
    indices: on source-static areas the output HF is replaced by its 16-frame centred mean (cancels the mod-4 and mod-8
    pulses) and 0.6x of the upscaled source temporal grain is added back. Shots shorter than 16 frames pass through."""

    def __init__(self, rt, put, lr, n, med):
        self.F, self.torch = rt.F, rt.torch
        torch, F = self.torch, self.F
        self.FP = rt.FP
        self.put, self.lr, self.N = put, lr, n
        self.dev = rt.device
        self.lw = rt.lw
        self.k5 = rt.k5
        self.med = med
        self.thr = (min(max(3 * med, 0.5) * SL_K, 3.0), min(max(5 * med, 0.5 * 5 / 3) * SL_K, 5.0))
        self.win = []
        for t in range(n):
            s = min(max(t - 8, 0), max(0, n - SL_W))
            self.win.append((s, min(s + SL_W, n)))
        self.buf, self.M = {}, {}; self.yn = 0      # yn: frames whose luma is (or was) in the rings
        self.got = self.t = 0
        self.buf_hw = 0
        self.sum, self.ss, self.se = None, 0, 0
        self.ring, self.cnt, self.cs, self.ce = None, None, 0, 0
        self.yring = None
        self.cover_px = torch.zeros((), dtype=torch.int64, device=self.dev)    # #(soft > 0) output pixels
        self.g_mov = _GraphFn(torch, self._moving_body)
        self.g_fil = _GraphFn(torch, self._filter_body, fixed=(0,))

    def _luma(self, a, b):
        x = self.lr.gpu(a, b).float()
        return (x @ self.lw)[:, None]

    def _y(self, i):
        """(luma, 4x4 mean) of frame i: views of the rings, which hold the last SL_W frames"""
        if i >= self.yn:
            assert i == self.yn; self.yn = i + 1
            y = self._luma(i, i + 1); l4 = _sl_pool(y, 4, self.F)
            if self.ring is None:
                self.ring = self.torch.empty((SL_W, *l4.shape[1:]), device=l4.device)
            self.ring[i % SL_W] = l4[0]
            if self.yring is None:         # Y twice (slots i%16 and i%16+16): the window is one contiguous slice in cat order
                self.yring = self.torch.empty((2 * SL_W, *y.shape[1:]), device=y.device)
            self.yring[i % SL_W] = y[0]; self.yring[i % SL_W + SL_W] = y[0]
        assert i >= self.yn - SL_W
        return self.yring[i % SL_W][None], self.ring[i % SL_W][None]

    def _dil(self, m, r):
        return self.FP.sl_dilate(m, r)

    def _box01(self, x, k):                # box mean of a 0/1 mask
        return self.FP.sl_box01(x, k)

    def _erode(self, m, r):                # max_pool's -inf pad on -m == m padded with 1 == 1 - dil(1 - m) zero-padded
        return 1 - self._dil(1 - m, r)

    def _any_moving(self, s, e):           # any of masks s+1 .. e-1
        if self.cnt is None or s + 1 >= self.ce or s + 1 < self.cs:
            self.cnt, self.cs, self.ce = self.torch.zeros_like(self._moving(s + 1), dtype=self.torch.int16), s + 1, s + 1
        while self.ce < e:
            self.cnt += self._moving(self.ce).to(self.torch.int16); self.ce += 1
        while self.cs < s + 1:
            self.cnt -= self.M[self.cs].to(self.torch.int16); self.cs += 1
        return self.cnt > 0

    def _lp5(self, x):
        torch, F = self.torch, self.F
        c = x.shape[1]
        k = self.k5
        x = F.conv2d(F.pad(x, (2, 2, 0, 0), mode="replicate"), k.view(1, 1, 1, 5).expand(c, 1, 1, 5), groups=c)
        return F.conv2d(F.pad(x, (0, 0, 2, 2), mode="replicate"), k.view(1, 1, 5, 1).expand(c, 1, 5, 1), groups=c)

    def _moving_body(self, y1, y0):        # the motion mask chain, graph-captured
        lo, hi = self.thr
        x = _sl_pool(y1 - y0, 4, self.F).abs()
        weak = (x > lo).float()
        m = (self._box01((x > hi).float(), 5) > 0.2).float() * weak
        for _ in range(8):
            m = self.FP.sl_dilate(m, 1, weak)
        return m > 0

    def _filter_body(self, L4s, b, mvb, Ys, yt):   # from the motion mask to (soft, residual), graph-captured
        torch = self.torch
        mv = mvb[None].reshape(1, 1, *Ys.shape[-2:]).float()
        lo4, hi4 = torch.aminmax(L4s, dim=0, keepdim=True)
        drift = (torch.maximum(hi4 - b, b - lo4) > self.thr[1] * 1.5).float()
        mv = torch.maximum(mv, (self._box01(drift, 5) > 0.2).float())
        static = 1 - self._dil(mv, 6)
        static = self._dil(self._erode(static, 4), 4)
        core = self._erode(static, 4)
        soft = self._box01(core, 9) * static
        r = yt - Ys.mean(0, keepdim=True)
        return soft, r - self._lp5(r)

    def _moving(self, i):
        if i not in self.M:
            self.M[i] = self.g_mov(self._y(i)[0], self._y(i - 1)[0]).clone()
        return self.M[i]

    def _filter(self, t):
        torch, F = self.torch, self.F
        s, e = self.win[t]
        o = self.buf[t]
        self.buf_hw = o.shape[0] * o.shape[1]
        if e - s < SL_W:                   # shot shorter than the window: untouched
            return o
        if self.sum is None or s >= self.se or s < self.ss:
            self.sum, self.ss, self.se = torch.zeros_like(o, dtype=torch.int16), s, s
        while self.se < e:
            self.sum += self.buf[self.se]; self.se += 1
        while self.ss < s:
            self.sum -= self.buf[self.ss]; self.ss += 1
        for i in range(s, e): self._y(i)
        Ys = self.yring[s % SL_W:s % SL_W + SL_W]
        soft, r = self.g_fil(self.ring, self._y(t)[1], self._any_moving(s, e), Ys, self._y(t)[0])      # ring = L4 of frames s..e-1
        return self.FP.sl_apply(o, self.sum, soft, r, SL_W, SL_GAIN, self.cover_px)

    def _drain(self):
        while self.t < self.N and self.got >= max(self.win[self.t][1], self.t + 1):
            self.put(self._filter(self.t)[None])
            self.t += 1
            for d, lo in ((self.buf, self.ss if self.sum is not None else self.t), (self.M, self.cs)):     # what the sums still subtract
                for i in [i for i in d if i < lo]:
                    del d[i]

    def __call__(self, frames):            # (T,H,W,3) uint8 cuda, in order
        for f in frames:                   # frames are fresh tensors nobody writes again: keep views, no copy
            self.buf[self.got] = f
            self.got += 1
            self._drain()

    def close(self):
        assert self.got == self.N and self.t == self.N, f"static-lock got {self.got} emitted {self.t}, expected {self.N}"
        self.buf.clear(); self.sum = self.ring = self.cnt = self.yring = None
        self.g_mov = self.g_fil = None             # free the graphs (their buffers go back to the shared pool)
        return float(self.cover_px) / (self.buf_hw or 1)


class Post:
    """Ordered post chain; frames arrive from the decoder (float [-1,1]) in output order across shots."""

    def __init__(self, rt, args, store, shot_list, a, writer, size, batch=4):
        self.batch = batch
        self.rt, self.args, self.store, self.writer, self.size = rt, args, store, writer, size
        self.torch, self.F = rt.torch, rt.F
        self.shots, self.a = shot_list, a
        self.k = 0                           # current shot index
        self.i = 0                           # job-local index of the next frame entering the chain
        self.o = 0                           # next frame leaving the chain (job-local)
        self.sl = None
        self.nan = self.torch.zeros((), dtype=self.torch.int64, device=rt.device)
        self.clip = self.torch.zeros((), dtype=self.torch.int64, device=rt.device)
        self.tot = 0
        self.sl_cover, self.sl_shots, self.sl_meds = 0.0, 0, []
        self.gen = self.torch.Generator(device=rt.device)
        self.bounds = [b - a for _, b in shot_list]
        self.FP = rt.FP
        self.pre_hook = None                 # pre_hook(k, u8 (H,W,3)): edits job frame k in place before StaticLock
        self.mc = None          # MC-StaticLock (--mc-lock in hybrid_recavsr.py): after halo/anchor, before grain
        mode = args.mc_lock
        self.mc_mode, self.mc_shots, self.mc_on, self.mc_frames = mode, args.mc_shots, False, 0
        if mode != "off":
            import mc_staticlock as MC
            self.mc_w = self.torch.tensor([KR, 1 - KR - KB, KB], device=rt.device)
            self._MC = MC
        self.new_shot()

    def new_shot(self):
        if self.k < len(self.shots):        # --mc-lock: on for every shot, or (auto) for shots with camera drift
            self.mc_on = self.mc_mode == "on" or (self.mc_mode == "auto" and self.shots[self.k][0] in self.mc_shots)
            if self.mc_on: self.mc_frames += self.shots[self.k][1] - self.shots[self.k][0]
        if self.k < len(self.shots):
            s0, s1 = self.shots[self.k]
            lo = s0 - self.a
            hi = lo + min(s1 - s0, 256)
            self.store.pull_to(hi)                       # per-shot calibration: independent of how jobs are segmented
            self.sl = StaticLock(self.rt, self._after_u8, ShotLR(self.store, lo), s1 - s0,
                                 sl_median(self.rt, self.store, lo, hi))
            self.sl_shots += 1
            self.sl_meds.append(round(self.sl.med, 4))

    # ---- entry: decoder output (n,3,H,W) float [-1,1] at the final size
    def push(self, r):
        torch = self.torch
        self.nan += torch.isnan(r).sum()
        while r.shape[0]:
            end = self.bounds[self.k]
            take = min(r.shape[0], end - self.i)
            assert take > 0, f"frame {self.i} past the last shot"
            self._stage(r[:take])
            r = r[take:]
            self.i += take
            if self.i == end:
                self._end_shot()


    def _stage(self, r):
        u8 = r.clamp(-1, 1).add(1).mul_(0.5).clamp_(0, 1).mul_(255).round_().to(self.torch.uint8).permute(0, 2, 3, 1).contiguous()
        if self.pre_hook is not None:
            for k in range(u8.shape[0]): self.pre_hook(self.i + k, u8[k])
        self.sl(u8)

    def _after_u8(self, u8):                # (n,H,W,3) uint8 frames from StaticLock, in output order
        torch = self.torch
        H, W = u8.shape[1:3]
        for f in u8:                        # per frame: halo clamp, chroma anchor, grain + BT.709 I420 straight into the writer's slot
            if self.mc_on:                  # --mc-lock: halo clamp + anchor now, MC-StaticLock on the 10-bit luma, then grain
                O = torch.empty((H, W, 3), device=f.device, dtype=torch.float16)
                self.FP.realism_pre(f, self.store.s_frame(self.o), self.store._g(self.o), O, self.clip, HALO, self.args.chroma_anchor, KR, KB)
                lr = self.store.gpu(None, self.o, self.o + 1)
                if self.mc is None:
                    self.mc = self._MC.MCCore(lr.shape[1], lr.shape[2], H, W, self._mc_out)
                self.mc.push((lr.float() @ self.rt.lw)[0], (O.float() @ self.mc_w).mul_(876).add_(64), (O, self.o))
            else:
                noise = torch.randn((H, W), device=f.device, generator=self.gen.manual_seed(GRAIN_SEED + self.a + self.o))
                self.FP.realism_yuv(f, self.store.s_frame(self.o), self.store._g(self.o), noise, self.writer.slot(), self.clip, HALO, self.args.chroma_anchor, GRAIN_SIGMA, KR, KB, self.writer.hi)
                self.writer.commit()
            self.tot += 3 * H * W
            self.o += 1
            self._evict()

    def _mc_out(self, y16, pay, m):         # steadied luma (10-bit codes) -> luma change on R, G, B -> grain -> I420
        O, j = pay; torch = self.torch
        d = (y16.float() - (O.float() @ self.mc_w).mul_(876).add_(64)).div_(876)
        noise = torch.randn(O.shape[:2], device=O.device, generator=self.gen.manual_seed(GRAIN_SEED + self.a + j))
        self.FP.grain_yuv(O, d.contiguous(), noise, self.writer.slot(), GRAIN_SIGMA, KR, KB, self.writer.hi)
        self.writer.commit()


    def _evict(self):
        self.store.evict(self.o - 24, self.o)
        self.store.drop_s(self.o)

    def _end_shot(self):
        if self.sl is not None:
            self.sl_cover += self.sl.close() / max(1, self.sl.N)
            self.sl = None
        if self.mc is not None:
            self.mc.end()                   # MC neighbours never cross a cut
        self.k += 1
        if self.k < len(self.shots):
            self.new_shot()

    def finish(self):
        assert self.k == len(self.shots) and self.i == self.bounds[-1] and self.o == self.i, \
            f"post chain: shot {self.k}/{len(self.shots)} in {self.i} out {self.o} expected {self.bounds[-1]}"
        return dict(nan_count=int(self.nan), halo_clamped_pct=(100 * int(self.clip) / self.tot if self.tot else 0.0),
                    static_lock_shots=self.sl_shots, static_lock_shot_medians=self.sl_meds[:200], static_lock_mean_cover=self.sl_cover / max(1, self.sl_shots),
                    mc_lock_weight=self.mc.lock_weight() if self.mc is not None else None, mc_frames=self.mc_frames)


def sl_median(rt, store, lo, hi):
    """Median calibration of StaticLock's static threshold (4x4-pooled luma temporal diff) over the first <=256 frames of a shot
    (per shot: independent of how the movie is cut into segments)."""
    torch, F = rt.torch, rt.F
    sub = []
    for a in range(lo, hi - 1, 64):
        Y = (store.gpu(store.lr, a, min(a + 65, hi), keep=False).float() @ rt.lw)[:, None]
        sub.append(_sl_pool(Y[1:] - Y[:-1], 4, F).abs()[:, :, ::4, ::4].flatten().cpu())
    return float(torch.cat(sub).median()) if sub else 0.0
