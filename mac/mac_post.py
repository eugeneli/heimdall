"""fast_recavsr's Runtime, Writer and Post for Apple Silicon: the same interface, the GPU work as Metal kernels (metal_post.py, metal_mc.py).
fast_recavsr takes them in place of its own on a Mac."""
import ctypes, sys, time
from types import SimpleNamespace as NS

sys.modules.setdefault("triton", None)            # comfy-kitchen looks for it
import numpy as np
import torch, torch.nn.functional as F
import fast_recavsr as R
import metal_engine as C, metal_mc, metal_post as MP
from mac_torch import TORCH
from metal_ane import _host
from recavsr.session import block_schedule, padded_size


class Runtime:
    """the loaded model (once per process) and what the post chain needs"""
    lanczos = R.Runtime.lanczos

    def __init__(self):
        self.torch, self.np, self.F, self.FP, self.device, self._lz = TORCH, np, F, MP.Upscale, torch.device("mps"), {}
        self.FC = NS(options={}); self.block_schedule, self.padded_size = block_schedule, padded_size
        self.check = lambda: None                 # called all the time during a render; may raise to end it
        self.model = C.load(*(str(R.MODELS / f"{n}.safetensors") for n in ("transformer_int8_convrot", "flashdecoder", "prompt")))
        self.lw = torch.tensor([0.299, 0.587, 0.114], device=self.device)
        self.k5 = torch.tensor([.5, 1, 1, 1, .5], device=self.device) / 4


class Writer(R.Writer):
    """the CPU reads the GPU's memory as it is: no copies. The pool only limits how far the GPU gets ahead of the encoder"""

    def _upload(self, v):
        t = time.perf_counter(); buf = self.pool.get()
        if self.err: raise self.err
        self.stall += time.perf_counter() - t; ev = torch.mps.Event(); ev.record(); self.q_in.put((buf, v, ev)); self.n += v.shape[0]

    def _conv(self):
        n, item, size = 0, None, self.bshape[0] * self.bshape[1]
        try:
            while (item := self.q_in.get()) is not None:
                buf, v, ev = item; ev.synchronize(); t = time.perf_counter(); at = _host(v); L = []
                for j in range(v.shape[0]):
                    fr = self._frame(np.ctypeslib.as_array((ctypes.c_uint16 * size).from_address(at + j * size * 2)).reshape(self.bshape))
                    fr.pts = n; fr.time_base = 1 / self.fps; n += 1; L.append(fr)
                del v; self.pool.put(buf); self.conv_busy += time.perf_counter() - t
                for fr in L: self.q_enc.put(fr)
        except Exception as e:
            self.err = e
            while item is not None: self.pool.put(item[0]); item = self.q_in.get()
        finally: self.q_enc.put(None)


class Post(R.Post):
    def __init__(self, rt, args, *rest):
        self.lock = args.mc_lock, args.mc_shots
        super().__init__(rt, NS(**{**vars(args), "mc_lock": "off"}), *rest)          # (the moving lock there is the NVIDIA one)
        self.end = MP.Finish(self.store.out_size, R.HALO, args.chroma_anchor, R.GRAIN_SIGMA); self.clip = self.end.clip

    def new_shot(self):
        super().new_shot(); (a, b), sl, (mode, shots) = self.shots[self.k], self.sl, self.lock
        self.sl = MP.StaticLock(lambda u8: self._last(u8[0]), sl.lr, sl.N, sl.thr, R.SL_GAIN); self.sl.med = sl.med
        self.mc_on = mode == "on" or (mode == "auto" and a in shots); self.mc_frames += (b - a) * self.mc_on

    def _last(self, x):
        """[H, W, 3] uint8 from the static lock: halo clamp, chroma anchor, [the moving lock], grain, 10-bit planes"""
        j = self.o; lr, s = self.store._g(j), self.store.s_frame(j).contiguous()
        if self.mc_on:
            g, y = self.end.before(x, lr, s)
            if self.mc is None: self.mc = metal_mc.MCCore(*lr.shape[:2], *self.store.out_size, self._steady)
            self.mc.push(lr.float() @ self.rt.lw, y, (g, j))
        else: self.end(x, lr, s, self._noise(j), self.writer.slot()); self.writer.commit()
        self.tot += x.numel(); self.o += 1; self._evict()

    def _noise(self, j):                          # by frame number: the same however the video is cut up
        return torch.randn((1, 1, *self.store.out_size), device="mps", generator=self.gen.manual_seed(R.GRAIN_SEED + self.a + j))

    def _steady(self, y, frame, _):
        """a frame out of the moving lock: the change of its luma goes to R, G and B, then the grain"""
        g, j = frame; self.end.after(g, y, self._noise(j), self.writer.slot()); self.writer.commit()


def sl_median(rt, store, lo, hi):
    """R.sl_median with 8 frames at a time instead of 64: the same number, and at 1920x1080 2 GB less for a moment at every cut"""
    sub = []
    for a in range(lo, hi - 1, 8):
        Y = (store.gpu(a, min(a + 9, hi), keep=False).float() @ rt.lw)[:, None]
        sub.append(R._sl_pool(Y[1:] - Y[:-1], 4, F).abs()[:, :, ::4, ::4].flatten().cpu())
    return float(torch.cat(sub).median()) if sub else 0.0
