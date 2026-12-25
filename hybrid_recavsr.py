"""Hybrid upscaler: ReCaVSR where it is good, frames of another upscale (or the source) where faces are too small for it.

  python -I -X utf8 hybrid_recavsr.py INPUT OUTPUT [--external FILE] --engine-wh WxH [--out-wh WxH]
Re-run the same command to resume. --dry-run prints the plan. --start/--frames render a test range.

Per shot piece (hybrid_faces.py):  small face -> frame of the --external file (source Lanczos without one); anything else -> ReCaVSR.
* ReCaVSR restarts every 245 frames with an 8-frame overlap (4 warm-up frames ignored, 4-frame crossfade): the model
  feeds its own output back, and invented texture (herringbone, comb lines) builds up in long shots otherwise.
* Where the external upscale differs structurally from the source, e.g. a distorted face, the source is used.
* Tone anchor: the large-scale brightness/colour of every frame is pulled to the source (the model darkens shadows; other upscalers shift colours).
* Small faces are blended in frame by frame, tilted ones redone upright, before the only encode.
"""
import argparse, ctypes, gc, hashlib, json, os, sys, time
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE))
import recavsr_util as U
import fast_recavsr as R
import segments as RR
import hybrid_faces as HF
import hybrid_facefix as FX
import hybrid_pose as HP
import hybrid_motion as HM
import hybrid_detail as KD
import hybrid_grain as GR

# env switches that change a render's output: part of the resume key, so a rerun with another value renders anew
ENV_KEYS = ("DEBLOCK_ARGS", "DEBLOCK_SHIFT", "RENDER_CODEC", "SVT_CRF", "SVT_PARAMS", "SVT_PRESET")
OV, WARM = 8, 4               # overlap of two pieces: 4 warm-up frames + 4 crossfade
say = U.say


def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("input"); ap.add_argument("output"); ap.add_argument("--external", help="the same video upscaled by another program, frame for frame: used for small faces")
    ap.add_argument("--engine-wh", required=True); ap.add_argument("--out-wh", default=None)
    ap.add_argument("--small-face", type=int, default=50, help="faces below this many source pixels skip the diffusion model")
    ap.add_argument("--force-small", default="", help="extra frame ranges to keep off the diffusion model, e.g. 1200-1500,9000-9400")
    ap.add_argument("--tone-anchor", type=float, default=0.85); ap.add_argument("--no-deblock", action="store_true")
    ap.add_argument("--keep-detail", default="light", choices=["light", "auto", "strong", "off"], help="mix the source back in where the model redrew small detail (hybrid_detail.py)")
    ap.add_argument("--grain", default="auto", choices=["auto", "off"], help="put back the source's own grain that the model cleaned away (hybrid_grain.py)")
    ap.add_argument("--nvfp4-ffn", type=int, default=20); ap.add_argument("--mid-win", default="14x22")
    ap.add_argument("--keep-anchor", action="store_true", help="keep the KV anchor planes (slower, more VRAM)")
    ap.add_argument("--span", action="store_true", help="without --external: small faces from the SPAN model instead of the plainly scaled source")
    ap.add_argument("--start", type=int, default=0); ap.add_argument("--frames", type=int, default=0)
    ap.add_argument("--seg", type=int, default=6000); ap.add_argument("--crf", type=int, default=14); ap.add_argument("--preset", default="slow")
    ap.add_argument("--mc-lock", nargs="?", const="on", default="auto", choices=["auto", "on", "off"],
                    help="MC-StaticLock in the post chain: steadies invented detail on panning/drifting surfaces (+6-10 ms per frame "
                         "where on). auto (default): on in shots whose camera moves >= --mc-min-drift source px/frame")
    ap.add_argument("--tilted", default="upright", choices=["upright", "off"], help="tilted faces (60-210 px, >= 35 deg): upright = "
                    "their inner face from ReCaVSR run on the head crop turned upright (hybrid_upright.py); off = as rendered")
    ap.add_argument("--tilted-max", type=int, default=130, help="upright pass only for tilted faces up to this many source px (bigger ones render fine)")
    ap.add_argument("--tilted-zero", type=float, default=0.25, help="skip tilted tracks the unturned face pass also found in this share of samples (mild tilt)")
    ap.add_argument("--mc-min-drift", type=float, default=0.25, help="--mc-lock auto: median camera shift per frame that turns MC on")
    ap.add_argument("--no-pose", action="store_true", help="no pose pass: faces from the face detector only")
    ap.add_argument("--no-face-blend", action="store_true", help="skip the built-in face blend (then run hybrid_facefix.py afterwards, as before)")
    ap.add_argument("--codec", choices=["x264", "av1"], default="x264", help="av1: SVT-AV1 preset 5 straight from the render (no slower: the "
                    "encoder runs beside the GPU), a final file with no re-encode; x264: crf --crf, a near-lossless master")
    ap.add_argument("--av1-crf", type=int, default=16, help="SVT-AV1 crf for --codec av1 (16: more texture kept than x265 medium crf 16, ~28%% smaller)")
    ap.add_argument("--resident", type=int, default=30, help="transformer blocks (of 30) that stay on the card; the others wait in normal "
                    "memory until their turn: same picture, about 0.15 GB less per block, up to about 30%% slower. -1: all wait and no CUDA graphs, the least memory, about 50%% slower")
    ap.add_argument("--skip-frames", action="store_true", help="faster in calm scenes: frames that both neighbours explain are made from those instead of "
                    "going through the model, never two in a row (hybrid_skip.py). The sharpness can vary; about 0.1-0.5 GB more GPU memory")
    ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--worker", help=argparse.SUPPRESS)
    return ap.parse_args()


class Reader(R.Reader):
    """Source reader with the weak luma-only 8x8 deblock applied on the fly."""
    deblock = True

    def __init__(self, *q, blocks=False):
        self.blocks = [] if blocks else None                  # blocks_of() each frame, in order; before the thread starts
        super().__init__(*q)

    def _convert(self, f):
        if self.blocks is not None: self.blocks.append(KD.blocks_of(f))
        if self.deblock:
            if not hasattr(self, "_g"):
                from av.filter import Graph
                g = self._g = Graph(); self._i = 0
                self._b = g.add_buffer(width=f.width, height=f.height, format=f.format, time_base=Fraction(1, 1000))
                # test hooks (2026-12-16): DEBLOCK_ARGS = the filter's options; DEBLOCK_SHIFT = "x,y" pixels of padding that put
                # a shifted block grid (e.g. a source cropped after compression) on the filter's 8x8 grid, cropped off after
                args = os.environ.get("DEBLOCK_ARGS", "filter=weak:block=8:alpha=0.09:beta=0.05:planes=1")
                sx, sy = (int(v) for v in os.environ.get("DEBLOCK_SHIFT", "0,0").split(","))
                chain = [g.add("pad", f"{f.width + sx}:{f.height + sy}:{sx}:{sy}")] if sx or sy else []
                chain.append(g.add("deblock", args))
                if sx or sy: chain.append(g.add("crop", f"{f.width}:{f.height}:{sx}:{sy}"))
                self._s = g.add("buffersink")
                for x, y in zip([self._b] + chain, chain + [self._s]): x.link_to(y)
                g.configure()
            cs, cr = f.colorspace, f.color_range
            f.pts, f.time_base = self._i, Fraction(1, 1000); self._i += 1
            self._b.push(f); f = self._s.pull(); f.colorspace, f.color_range = cs, cr
        return super()._convert(f)


class Fixer:
    """Tone anchor + external/source mixing on the GPU. x: (3,H,W) float [-1,1], s: (3,H,W) uint8 source at output size."""

    def __init__(self, rt, src_h, size, strength):
        self.rt, self.F, self.k, self.H = rt, rt.F, strength, size[0]
        self.px = size[0] / src_h; self.hold = None
        self.mixed = 0.0

    def blur(self, x, sigma):
        torch, F = self.rt.torch, self.F; r = int(3 * sigma + .5)
        g = torch.exp(-torch.arange(-r, r + 1, device=x.device, dtype=torch.float32) ** 2 / (2 * sigma * sigma)); g /= g.sum()
        c = x.shape[1]; x = F.pad(x, (r, r, r, r), mode="replicate")
        return F.conv2d(F.conv2d(x, g.view(1, 1, 1, -1).expand(c, 1, 1, -1), groups=c), g.view(1, 1, -1, 1).expand(c, 1, -1, 1), groups=c)

    def tone(self, x, s, k=None):
        F = self.F; d = (s - x)[None]; q = (d.shape[2] // 4, d.shape[3] // 4)
        d = self.blur(F.interpolate(d, size=q, mode="area"), 3.0 * self.px / 4)         # sigma = 3 source pixels
        return x + (self.k if k is None else k) * F.interpolate(d, size=x.shape[-2:], mode="bilinear")[0]

    def external(self, t, s):
        """frame of the external upscale, tone matched; the source wherever the two differ structurally (e.g. a warped face)."""
        torch, F = self.rt.torch, self.F; h = round(self.H / self.px); q = (h, round(h * t.shape[2] / t.shape[1]))
        a, b = (F.interpolate(x[None], size=q, mode="area") for x in (t, s))
        a = a + self.blur(b - a, 8.0)
        w = self.rt.lw.view(1, 3, 1, 1) * 127.5
        m = self.blur((self.blur((a * w).sum(1, keepdim=True), 2.0) - self.blur((b * w).sum(1, keepdim=True), 2.0)).abs(), 4.0)
        m = m if self.hold is None else torch.maximum(m, self.hold * .95)                # short hold: no mask flicker
        self.hold = m
        seed, grow = (m > 7.5).float(), (m > 3).float()                                  # grow each hit to the whole differing area,
        for _ in range(30): seed = F.max_pool2d(seed, 9, 1, 4) * grow                     # then a margin around it
        m = self.blur(F.max_pool2d(seed, 57, 1, 28), 5.0).clamp(0, 1)
        self.mixed = max(self.mixed, float(m.mean()))
        m = F.interpolate(m, size=t.shape[-2:], mode="bilinear")[0]
        t = t + F.interpolate(self.blur(b - F.interpolate(t[None], size=q, mode="area"), 8.0), size=t.shape[-2:], mode="bilinear")[0]
        return t * (1 - m) + s * m


class StageProf:
    """RENDER_PROF=1 (2026-12-17): per-stage GPU time (CUDA events on the main stream, read at the end) and host time
    (launch + any blocking wait) for the render loop. Off: a no-op context, nothing recorded."""
    def __init__(s, torch, on):
        s.t, s.on, s.ev, s.host = torch, on, {}, {}

    def __call__(s, name):
        return s._Ctx(s, name)

    class _Ctx:
        def __init__(c, p, name): c.p, c.name = p, name
        def __enter__(c):
            if c.p.on:
                c.a = c.p.t.cuda.Event(enable_timing=True); c.a.record(); c.h = time.perf_counter()
        def __exit__(c, *x):
            if c.p.on:
                b = c.p.t.cuda.Event(enable_timing=True); b.record()
                c.p.host[c.name] = c.p.host.get(c.name, 0.0) + time.perf_counter() - c.h
                c.p.ev.setdefault(c.name, []).append((c.a, b))

    def report(s):
        if not s.on: return {}
        s.t.cuda.synchronize()
        return {k: dict(gpu_s=sum(a.elapsed_time(b) for a, b in v) / 1000, host_s=s.host[k], calls=len(v)) for k, v in s.ev.items()}


def setup_engine(rt, a):
    """the engine's options, and the weights where --resident wants them"""
    FC = rt.FC
    FC.NO_ANCHOR = not a.keep_anchor
    FC.NVFP4_FFN_BLOCKS = {0: (), 12: FC.GENTLE_12, 20: FC.GENTLE_20, 30: tuple(range(30))}[a.nvfp4_ffn]
    FC.MID_WINDOW = None if a.mid_win == "off" else tuple(int(v) for v in a.mid_win.split("x"))
    FC.prepare_model(rt.model)                         # first: it frees 1.25 GB
    if FC.NVFP4_FFN_BLOCKS: FC.prepare_nvfp4_ffn(rt.model.transformer, FC.NVFP4_FFN_BLOCKS)
    FC.RESIDENT = a.resident; FC.place(rt.model); R.GRAPHS = a.resident >= 0
    if not R.GRAPHS: R._SL_KEEP = R._SL_POOL = None       # memory of graphs from a try with more blocks on the card
    if a.mc_lock != "off": import mc_staticlock; mc_staticlock.GRAPHS = R.GRAPHS


def skip_piece(rt, eng, sk, ahead, esize, pr, finish, count):
    """--skip-frames: one piece, sk = its hybrid_skip.Skipper. The model sees only the chosen frames; all go to finish(job frame, x) in order.
    ahead() starts the check of the piece after this one"""
    k = 0; eh, ew = esize; FC = rt.FC
    while True:
        size = 21 if k == 0 else 8
        with pr("skip: choose"): keys = sk.block(k, size)
        if not keys: break
        with pr("lq prep"): lq = FC.prepare_block_gpu(sk.lr(keys), len(keys), size, esize, rt.device)
        with pr("skip: check"):                                     # what the next block needs, started before this one's model step
            sk.ahead(sk.keys[-1] + sk.NEXT)
            if sk.keys[-1] == sk.n - 1: ahead()
        with pr("dit step"): lat = eng.step(lq)
        with pr("decoder"): chunks = eng.decode(lat, lq)
        left = len(keys)
        while chunks:
            rgb = chunks.pop(0); take = min(left, rgb.shape[2]); left -= take
            for c in range(take):
                with pr("skip: make"): done = sk.finished(k, rgb[0, :, c, :eh, :ew].float())
                for t, x in done: finish(sk.at + t, x)
                k += 1
            del rgb
        assert left == 0
    count[0] += k; count[1] += sk.n


def render_segment(rt, a, info, ra, info_scan, plan, A, B, out, stats):
    """One encoder for the whole segment; pieces are joined on the GPU before the post chain (static lock, realism, grain)."""
    torch = rt.torch; dev = rt.device; n = B - A; t0 = time.perf_counter(); pr = StageProf(torch, os.environ.get("RENDER_PROF") == "1")
    ew, eh = (int(v) for v in a.engine_wh.split("x")); esize = (eh, ew)
    ow, oh = (int(v) for v in (a.out_wh or a.engine_wh).split("x")); size = (oh, ow); wh = (info["width"], info["height"])
    batch = 4 if eh * ew * 4 <= R.POST_BATCH_PX else 2
    H, W = rt.padded_size(*esize); FC = rt.FC
    setup_engine(rt, a)
    Reader.deblock = not a.no_deblock
    rd0 = Reader(a.input, A, n, wh, torch, blocks=a.keep_detail != "off"); store = R.Store(rd0, rt, size, banded=True)
    part = str(out) + ".part.mp4"
    writer = R.Writer(rt, part, ow, oh, info["fps"], a.preset, a.crf, "yuv420p10le", batch=batch)
    mix = None
    if getattr(a, "face_dir", None):                     # faces blended into the planes right before the encode
        Wf = wait_faces(a.face_dir, A, B)
        if Wf:
            mix = FX.Mixer(torch, rt.F, dev, Fixer, wh, (ow, oh), Wf, a.external, a.span)
            writer.hook = lambda k, pl: (A + k) in Wf and mix(A + k, store.lr[k], pl)
    if a.grain != "off":                                  # last: swapped faces get it too
        gr = GR.Grain(torch, rt.F, Fixer(rt, wh[1], size, 0).blur, wh[::-1], size, rt.lw); face = writer.hook
        writer.hook = lambda k, pl: (face and face(k, pl), gr(store.lr[k].to(dev, non_blocking=True), pl, oh, 1023, A + k, A + k in cut))
    shots = U.shots(A, B, info_scan["cuts"]); P = [p for p in plan if A <= p[0] < B]
    assert P[0][0] == A and P[-1][1] == B and all(x[1] == y[0] for x, y in zip(P, P[1:])), "plan does not cover the segment"
    gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(dev)
    r0 = torch.cuda.memory_stats(dev).get("num_alloc_retries", 0); sec = dict(R=0.0, T=0.0); frames = dict(R=0, T=0); cut = {x for x, _ in shots}
    cpr = None
    if os.environ.get("RENDER_PROF") == "2":           # cProfile of the main render thread (host time by call), 2026-12-17
        import cProfile; cpr = cProfile.Profile(); cpr.enable()
    with torch.inference_mode(), torch.cuda.device(dev):
        ra.mc_lock = a.mc_lock
        if a.mc_lock == "auto":                         # shots with camera drift (motion from the scan thread, else here)
            mo = HM.segment_motion(a.input, A, B, info_scan["cuts"], Path(a.worker).parent)
            ra.mc_shots = {s for s, m in mo.items() if m >= a.mc_min_drift}
            say(f"  MC-StaticLock auto: {len(ra.mc_shots)} of {len(mo)} shots ({sum(e - s for s, e in shots if s in ra.mc_shots)} of {n} frames)")
        post = R.Post(rt, ra, store, shots, A, writer, size, batch)
        tail = {}; fix = Fixer(rt, wh[1], size, a.tone_anchor)
        keep = None if a.keep_detail == "off" else KD.Detail(torch, rt.F, fix.blur, a.keep_detail, wh[::-1], rt.lw)
        tf = Path(a.face_dir) / f"tilted_{A}_{B}.json" if getattr(a, "face_dir", None) else None
        if a.tilted == "upright" and tf is not None and tf.exists() and json.loads(tf.read_text()):
            import hybrid_upright as HU
            def rd(f0, k):
                r = Reader(a.input, f0, k, wh, torch)
                for _ in range(k): yield r.get()
            up = HU.build(rt, FC, json.loads(tf.read_text()), rd, A, B, info_scan["cuts"], wh, size, HF.PIECE, OV, WARM, say, eh * ew, a.tilted_max, a.tilted_zero)
            gc.collect(); torch.cuda.empty_cache()
            if up is not None:
                post.pre_hook = up
        S = lambda i: store.s_frame(i).float().div_(127.5).sub_(1)

        def emit(g, x, p):                       # g: source frame, x: finished (3,H,W) frame of piece p
            if g in tail:
                w = min(1.0, max(0.0, (g - p[0] - (WARM - 1)) / (OV - WARM)))
                x = torch.lerp(tail.pop(g).to(dev).float(), x, w)
            if g >= p[1]: tail[g] = x.half().cpu()
            else: post.push(x.clamp(-1, 1)[None])

        def finish(g, x, p):                     # g: source frame, x: the model's (3,h,w) frame of piece p
            with pr("resize+tone"):
                if size != esize: x = rt.FP.lanczos_f32(x[None], mh, mw)[0]   # banded Lanczos: 1.5 -> 0.15 ms/frame, = rt.resize to 4e-7
                o = S(g - A); x = fix.tone(x, o)
                if keep is not None: x = keep(x, o, rd0.blocks[g - A])
            with pr("post (staticlock, grain, encode handoff)"): emit(g, x, p)

        eng = None; mh, mw = rt.lanczos(eh, size[0]), rt.lanczos(ew, size[1])
        def end(i): e = P[i][1]; return e if (e == B or e in cut) else min(e + OV, P[i + 1][1])
        skipper = {}; through = [0, 0]           # --skip-frames: frames through the model, of all (the overlaps count twice)
        if a.skip_frames: import hybrid_skip as SK; graphs = SK.prepare(wh[1], wh[0], eh, ew, R.GRAPHS)
        def check_piece(i):                      # starts checking the first frames of piece i
            if i < len(P) and P[i][2] == "R" and i not in skipper: skipper[i] = SK.Skipper(store, P[i][0] - A, end(i) - P[i][0], graphs); skipper[i].ahead(SK.AHEAD)
        for i, p in enumerate(P):
            ts = time.perf_counter(); s, e, kind = p; e2 = end(i); assert e2 == e or 0 < e2 - e <= OV      # a next piece shorter than OV is crossfaded whole
            if kind == "T":
                if eng is not None: eng.release(keep_kv=False)                   # free the KV buffers for SPAN / the external file
                ext = R.Reader(a.external, s, e2 - s, (ow, oh), torch) if a.external else None; fix.hold = None
                if a.span: import hybrid_span; sp, sr = hybrid_span.Span(torch, dev, size), Reader(a.input, s, e2 - s, wh, torch)
                for g in range(s, e2):
                    store.pull_to(g - A + 1); x = S(g - A)
                    if ext: x = fix.external(ext.get().to(dev).permute(2, 0, 1).float().div_(127.5).sub_(1), x)
                    if a.span: x = fix.tone(sp(sr.get()), x, 1.)
                    emit(g, x, p)
            else:
                if keep is not None: keep.reset()
                if eng is None: eng = FC.Engine(rt.model, H, W, 42, dev)        # built once per segment,
                else: eng.reset(42)                                              # then reset per piece: same output, no gc (80 ms)
                if a.skip_frames: check_piece(i); skip_piece(rt, eng, skipper.pop(i), lambda: check_piece(i + 1), esize, pr, lambda j, x: finish(A + j, x, p), through)
                else:
                    for start, valid, block in rt.block_schedule(e2 - s):
                        lo = s - A + start
                        with pr("reader wait"): store.pull_to(lo + valid)
                        with pr("lq prep"): lq = FC.prepare_block_gpu(store.lr_range(lo, lo + valid), valid, block, esize, dev)
                        with pr("dit step"): lat = eng.step(lq)
                        left, g = valid, s + start
                        with pr("decoder"): chunks = eng.decode(lat, lq)
                        while chunks:
                            rgb = chunks.pop(0); take = min(left, rgb.shape[2])
                            for c in range(take): finish(g, rgb[0, :, c, :eh, :ew].float(), p); g += 1
                            left -= take; del rgb
                        assert left == 0
                eng.release()
            torch.cuda.synchronize(dev); sec[kind] += time.perf_counter() - ts; frames[kind] += e - s
        assert not tail
        with pr("post finish"): ps = post.finish()
    if cpr is not None:
        cpr.disable(); cpr.dump_stats(os.environ.get("RENDER_PROF_OUT", str(out) + ".prof"))
    written, drain = writer.close(); assert written == n and U.packets(part) == n - getattr(writer, "dropped", 0), (written, n)
    os.replace(part, out)
    st = dict(frames=n, src_start=A, sec=sec, kind_frames=frames, wall_gpu_s=time.perf_counter() - t0, encode_drain_s=drain, enc_busy_s=writer.enc_busy,
              s_per_300f_steady=300 * sec["R"] / max(1, frames["R"]), face_frames=mix.n if mix else 0, writer_stall_s=writer.stall, source_mix_max=fix.mixed, grain_added=round(gr.added / max(1, (n + 49) // 50), 3) if a.grain != "off" else None,
              through_model=through if a.skip_frames else None, peak_reserved_gb=torch.cuda.max_memory_reserved(dev) / 2 ** 30,
              alloc_retries=torch.cuda.memory_stats(dev).get("num_alloc_retries", 0) - r0, prof=pr.report(), conv_busy_s=getattr(writer, "conv_busy", None), **ps)
    Path(stats).write_text(json.dumps(st))
    say(f"  done: [{A}, {B}) {n}f in {st['wall_gpu_s']:.0f}s | ReCaVSR {frames['R']}f {st['s_per_300f_steady']:.1f} s/300f | external/source "
        f"{frames['T']}f {300 * sec['T'] / max(1, frames['T']):.1f} s/300f | drain {drain:.0f}s peak {st['peak_reserved_gb']:.2f} GB "
        f"NaN {st['nan_count']} retries {st['alloc_retries']}" + (f" | through the model {100 * through[0] / max(1, through[1]):.0f}%" if a.skip_frames else ""))


def wait_faces(d, A, B):
    """the face weights of segment [A, B), written by the scan thread of the main process (it runs ahead of the GPU)"""
    f, err, t, said = d / f"fw_{A}_{B}.json", d / "fw_error.txt", time.time(), False
    while not f.exists():
        if err.exists(): raise RuntimeError("face scan failed: " + err.read_text())
        if not said and time.time() - t > 5: say(f"  waiting for the face scan of [{A}, {B})"); said = True
        time.sleep(2)
    return {int(k): v for k, v in json.loads(f.read_text()).items()}


SCAN_THREADS_BESIDE = 2


def scan_faces_ahead(a, info, scan, plan, segs, job, work, ready=None, before=None, blend=True):
    """CPU thread: face scan, tracks and weights per segment, in render order, while the GPU renders. Until `ready` is set
    (the pose pass still has the GPU) it only runs the raw face scans (cached), as far ahead as it gets. before(s) may wait for
    segment s's pose pass; blend=False: tilted faces only, no small-face blend."""
    import threading, numpy as np
    skip = np.zeros(scan["frames"], bool)
    for p, q, k in plan: skip[p:q] = k == "T"
    err = work / "fw_error.txt"; err.unlink(missing_ok=True)

    def run():
        try:
            for s in segs:                                           # while the pose pass runs: raw scans only
                if ready is None or ready.is_set(): break
                if (work / f"fw_{s['a']}_{s['b']}.json").exists() or job.ok_file(s).exists(): continue
                try: FX._scan_dense(a.input, scan["frames"], skip, s["a"], s["b"], work)
                except Exception as e: say(f"  early face scan of [{s['a']}, {s['b']}) failed ({e!r}): again later"); break
            if ready is not None: ready.wait()
            for k, s in enumerate(segs):
                f = work / f"fw_{s['a']}_{s['b']}.json"
                if f.exists() or job.ok_file(s).exists(): continue
                # next to the render, 8 detector processes cost it ~25% (2 cost ~3%; CPU priority does not help): 2, unless the
                # render is about to need this segment (2026-12-16)
                FX.SCAN_THREADS = None if k - sum(job.ok_file(x).exists() for x in segs) <= 1 else SCAN_THREADS_BESIDE
                if before: before(s)
                for t in (1, 2, 3):                                  # the Windows face detector fails once in a while
                    try: W = FX.segment_weights(a.input, scan["frames"], skip, s["a"], s["b"], scan["cuts"], info["width"], work, None if a.no_pose else False); break
                    except Exception as e:
                        if t == 3: raise
                        say(f"  face scan of [{s['a']}, {s['b']}) failed ({e!r}), trying again"); time.sleep(10)
                if a.mc_lock == "auto": HM.segment_motion(a.input, s["a"], s["b"], scan["cuts"], work)   # before fw_: the worker
                tmp = f.with_suffix(".tmp"); tmp.write_text(json.dumps(W if blend else {})); os.replace(tmp, f)                # reads both
        except Exception as e:
            err.write_text(repr(e)); raise
    th = threading.Thread(target=run, daemon=True); th.start(); return th


def check_external(a, total):
    import av, numpy as np
    n = U.packets(a.external)
    if n != total: sys.exit(f"External file has {n} frames, the input {total}: not usable")
    def grab(path, k, m):
        c = av.open(path); v = c.streams.video[0]; t = round(k / float(v.average_rate) / v.time_base); c.seek(t, stream=v); L = []
        for f in c.decode(v):
            if f.pts >= t - 2: L.append(f.reformat(width=160, height=90, format="gray", interpolation="AREA").to_ndarray().astype(np.float32))
            if len(L) == m: return np.stack(L)
    votes = []
    for q in range(1, 10):
        k = total * q // 10; s = grab(a.input, k, 5); z = grab(a.external, k, 5); s, z = (x - x.mean((1, 2), keepdims=True) for x in (s, z))
        if np.abs(s[1:] - s[:-1]).mean() < .8: continue                       # still image: no timing information
        votes.append(int(np.argmin([np.abs(s[2 + o] - z[2]).mean() for o in (-2, -1, 0, 1, 2)])) - 2)
    if votes and sorted(votes)[len(votes) // 2] != 0: sys.exit(f"External file is not frame-aligned with the input (offsets {votes})")
    say(f"external  {n} frames, offsets {votes}")


def prepare(a, info, D, scan_dir=None):
    """the scans (cached in D) and everything that follows from them: cuts, pieces, segments and the work folder of this render"""
    D.mkdir(exist_ok=True); U.drop_broken(D); scan = U.scan(a.input, scan_dir); total = scan["frames"]; B = min(total, a.start + a.frames) if a.frames else total; A = a.start
    faces = HF.scan_faces(a.input, scan, HF.cache_file(D, a.input))
    if a.external: check_external(a, total)
    edges = [A] + [c for c in scan["cuts"] if A < c < B] + [B]; plan = HF.pieces(edges, faces, a.small_face)
    force = [tuple(int(v) for v in r.split("-")) for r in a.force_small.split(",") if r]
    plan = [(p, q, "T" if any(p < y and q > x for x, y in force) else r) for p, q, r in plan]
    segs = RR.plan(A, B, scan["cuts"], a.seg)
    ident = [a.engine_wh, a.out_wh, a.tone_anchor, a.no_deblock, a.nvfp4_ffn, a.mid_win, a.keep_anchor, a.crf, a.preset, a.seg, 2, a.external and U.source_key(a.external), plan] + (["span"] if a.span else []) + ([] if a.no_face_blend else ["faces"]) + ([] if a.no_face_blend or a.no_pose else ["pose"]) + ([] if a.mc_lock == "off" else ["mc", a.mc_lock] + ([a.mc_min_drift] if a.mc_lock == "auto" else [])) + (["av1", a.av1_crf] if a.codec == "av1" else []) + ([] if a.keep_detail == "off" else ["detail", KD.rules(a.keep_detail)]) + ([] if a.grain == "off" else ["grain", GR.VERSION]) + ([] if a.tilted == "off" else ["upright", a.tilted_max, a.tilted_zero]) + ([] if (FX.LO, FX.HI) == (52, 60) else ["limit", FX.LO, FX.HI]) + sorted((k, v) for k, v in os.environ.items() if k in ENV_KEYS)
    if a.skip_frames: import hybrid_skip; ident += ["skip", hybrid_skip.VERSION]
    if info.get("untagged_hd"): ident.append("bt709")           # read as BT.601 before: the finished parts of such a render have other colours
    if getattr(a, "no_pose_model", False): ident.append("no pose model")
    work = D / ("hy_" + hashlib.sha1((U.source_key(a.input) + json.dumps(ident)).encode()).hexdigest()[:10]); U.drop_broken(work)
    return scan, total, A, B, plan, segs, work


def join(a, info, scan, A, n, parts, out, on=None):
    """the finished segments -> OUT with the source's sound; returns what happened to the sound. on(frames so far) may raise"""
    import av
    f = out.with_name(out.stem + ".part.mp4"); fps = info["fps"]
    with av.open(str(parts[0])) as c: mode = U.assemble(a.input, U.joined(parts, fps, on), c.streams.video[0], f, scan["t0"] + A / float(fps), n / float(fps))
    if U.packets(f) != n: sys.exit("final file has the wrong frame count")
    os.replace(f, out); return mode


def main():
    a = get_args(); a.input = str(Path(a.input).resolve()); a.external = a.external and str(Path(a.external).resolve())
    if a.span and a.external: sys.exit("--span is the stand-in for a missing --external file: use one of them")
    info = U.probe(a.input)
    if a.codec == "av1": os.environ["RENDER_CODEC"], os.environ["SVT_CRF"] = "av1", str(a.av1_crf)   # read by R.Post's writer
    if a.worker:
        w = json.loads(Path(a.worker).read_text()); rt = R.Runtime(); a.face_dir = None if a.no_face_blend else Path(a.worker).parent
        ra = R.settings()
        for j in w["jobs"]: render_segment(rt, a, info, ra, w["scan"], w["plan"], j["a"], j["b"], Path(j["out"]), j["stats"])
        return
    out = Path(a.output).resolve()
    if str(out) in (a.input, a.external): sys.exit("output must differ from the inputs")
    if out.exists() and not a.dry_run: sys.exit(f"{out} exists, not overwriting")
    awake = ctypes.windll.kernel32.SetThreadExecutionState; awake(0x80000001)
    try:
        t0 = time.time(); scan, total, A, B, plan, segs, work = prepare(a, info, HERE / "full_run")
        small = sum(q - p for p, q, r in plan if r == "T"); n = B - A
        say(f"input  {a.input}\n{n} frames: {100 * small / n:.1f}% small faces -> {'external' if a.external else 'source'}, the rest ReCaVSR in {sum(p[2] == 'R' for p in plan)} runs, "
            f"{len(segs)} segments, work {work}")
        if a.dry_run: return
        work.mkdir(exist_ok=True); (work / "plan.json").write_text(json.dumps(plan)); job = RR.Job(work, segs); fails = 0
        (work / "scan.json").write_text(json.dumps(scan))
        import threading; ready = threading.Event()
        if not a.no_face_blend: scan_faces_ahead(a, info, scan, plan, segs, job, work, ready)   # CPU face scan starts now
        try:
            if not (a.no_face_blend or a.no_pose):               # its own GPU pass, before the render (not next to it)
                say("pose pass (heads the face detector misses)..."); HP.ensure(a.input, A, None if B == total else B)
        finally: ready.set()
        while todo := job.todo():
            for s in todo:
                for f in (job.ok_file(s), job.stats(s), job.mp4(s)): f.unlink(missing_ok=True)
            J = work / "jobs.json"
            J.write_text(json.dumps(dict(scan=scan, plan=plan, jobs=[dict(a=s["a"], b=s["b"], out=str(job.mp4(s)), stats=str(job.stats(s))) for s in todo])))
            done0, t1 = [0], time.time(); left = sum(s["b"] - s["a"] for s in todo)
            def line(l):
                print(l, flush=True)
                if "  done:" in l:
                    for s in todo:
                        if job.stats(s).exists() and not job.ok_file(s).exists() and job.accept(s): done0[0] += s["b"] - s["a"]
                    if done0[0]: say(f"  PROGRESS {done0[0]}/{left} frames, ETA {U.hms((time.time() - t1) / done0[0] * (left - done0[0]))}")
            os.environ["TRITON_DEFAULT_FP_FUSION"] = "1"
            os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")   # peak 9.82 -> 9.71 GB, same speed (2026-12-16)
            rc = RR.run_child([sys.executable, "-I", "-X", "utf8", str(Path(__file__).resolve()), *sys.argv[1:], "--worker", str(J)], work / "render.log", line)
            fails = fails + 1 if len(job.todo()) == len(todo) else 0
            if fails >= 2: sys.exit(f"renderer keeps failing (code {rc}); see {work / 'render.log'}")
        mode = join(a, info, scan, A, n, [job.mp4(s) for s in segs], out); st = [json.loads(job.stats(s).read_text()) for s in segs]
        say(f"DONE {out} ({out.stat().st_size / 2 ** 30:.2f} GB, {n} frames, audio {mode}, {U.hms(time.time() - t0)}); peak {max(x['peak_reserved_gb'] for x in st):.2f} GB, "
            f"NaN {sum(x['nan_count'] for x in st)}, alloc retries {sum(x['alloc_retries'] for x in st)}")
    finally:
        awake(0x80000000)


if __name__ == "__main__":
    main()
