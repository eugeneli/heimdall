"""Fixed areas: one soft-edged box per frame, filled from a stored clip. Used by the engine (makes the clips), the full render (blends
them in before its only encode) and, as a program of its own, for a finished file:

  python -I -X utf8 gui/fixes.py JOB.json         JSON lines on stdout: progress {done, total}, done {out}, failed {text}

A fix is a folder: fix.json (frames [lo, hi), box per frame in output pixels, region, fades) and raw_<version>.mp4, that region of every
frame in the approved version, nearly lossless. When a fix goes into a video, the pixels it
replaces are kept in before_<first>_<end>.mp4 (new_* until that video is accepted): undoing puts them back (raw_current.mp4, what the
comparison showed, is the fallback). No torch at the top: the window's helpers import this too.
"""
import json, os, sys
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np

FADE = 8                                            # frames of fade at an end that is not a cut
MAX_RUN = 3000


def feather_of(path, whole):
    """width of the soft edge outside the box, in output pixels"""
    return 0 if whole else int(min(48, max(6, .12 * float(np.median(np.minimum(path[:, 2], path[:, 3]))))))


def region_of(path, f, out):
    """x, y, w, h (even) that holds the box, its soft edge, and the wider soft edge of an undo, in all frames"""
    m = 2 * f + 4; lo = (path[:, :2] - path[:, 2:] / 2 - m).min(0); hi = (path[:, :2] + path[:, 2:] / 2 + m).max(0)
    x0, y0 = (min(o - 16, max(0, int(v) // 2 * 2)) for v, o in zip(lo, out))
    x1, y1 = (min(o, max(16, (int(np.ceil(v)) + 1) // 2 * 2)) for v, o in zip(hi, out))
    return [x0, y0, max(16, x1 - x0), max(16, y1 - y0)]


class Clip:
    """10-bit I420 pictures of a constant frame rate file by frame number; reading on is cheap, jumping seeks"""
    def __init__(self, path, first=0, size=None): self.path, self.first, self.size, self.c, self.at, self.y = str(path), first, size, None, None, None

    def get(self, i):
        import av
        k = i - self.first
        if self.c is not None and self.at == k: return self.y
        if self.c is None:
            self.c = av.open(self.path); self.v = self.c.streams.video[0]; self.v.thread_type = "AUTO"; self.fps = self.v.average_rate
            self.at = None
        if self.at is None or not self.at < k <= self.at + 60:
            self.c.seek(round(Fraction(max(0, k)) / self.fps / self.v.time_base), stream=self.v, backward=True); self.it = self.c.decode(self.v)
        n = -1
        for f in self.it:
            n = round(float(f.pts * self.v.time_base * self.fps))
            if n >= k: break
        if n != k: raise RuntimeError(f"frame {k} of {self.path} can't be read ({n})")
        if self.size and (f.width, f.height) != self.size: f = f.reformat(*self.size, interpolation="BICUBIC")
        self.at, self.y = k, f.to_ndarray(format="yuv420p10le"); return self.y

    def close(self):
        if self.c: self.c.close(); self.c = None
        self.at = self.y = None


class Out:
    """a small H.264 10-bit writer for clips"""
    def __init__(self, path, w, h, fps, crf):
        import av
        self.av, self.c, self.n = av, av.open(str(path), "w"), 0; s = self.s = self.c.add_stream("libx264", rate=fps)
        s.width, s.height, s.pix_fmt = w, h, "yuv420p10le"
        s.options = {"crf": str(crf), "preset": "veryfast", "x264-params": "bframes=0:keyint=24:colorprim=bt709:transfer=bt709:colormatrix=bt709"}
        cc = s.codec_context; cc.colorspace = cc.color_primaries = cc.color_trc = cc.color_range = 1

    def add(self, y):
        f = self.av.VideoFrame.from_ndarray(np.ascontiguousarray(y), format="yuv420p10le"); f.color_range = f.colorspace = 1; f.pts = self.n; self.n += 1
        for p in self.s.encode(f): self.c.mux(p)

    def close(self):
        if self.c is None: return
        for p in self.s.encode(None): self.c.mux(p)
        self.c.close(); self.c = None


def cut_out(y, x0, y0, w, h):
    """a region (all even) of an I420 picture (1.5 H, W), as one"""
    H, W = y.shape[0] * 2 // 3, y.shape[1]; c = y[H:].reshape(2, H // 2, W // 2)[:, y0 // 2:(y0 + h) // 2, x0 // 2:(x0 + w) // 2]
    return np.concatenate([y[y0:y0 + h, x0:x0 + w], np.ascontiguousarray(c).reshape(h // 2, w)])


def put_in(y, raw, m, region):
    """blend a region picture into an I420 picture, in place; m: mask (h, w)"""
    x0, y0, w, h = region; H, W = y.shape[0] * 2 // 3, y.shape[1]; mc = m.reshape(h // 2, 2, w // 2, 2).mean((1, 3))
    Y = y[y0:y0 + h, x0:x0 + w]; C = y[H:].reshape(2, H // 2, W // 2)[:, y0 // 2:(y0 + h) // 2, x0 // 2:(x0 + w) // 2]
    for p, q, k in ((Y, raw[:h], m), (C, raw[h:].reshape(2, h // 2, w // 2), mc)): p[...] = (p + k * (q.astype(np.float32) - p) + .5).astype(np.uint16)


def unwind(L, undo):
    """L: patches or fixes in the order they went in (lo, hi); undo: those to take out. Ones that lie on top of them come out as well,
    the last first, and go in again: -> (to take out, in this order; to put back, in this order)"""
    get = lambda x, k: x[k] if isinstance(x, dict) else getattr(x, k); out = []
    for x in L:
        if x in undo or any(get(x, "lo") < get(u, "hi") and get(x, "hi") > get(u, "lo") for u in out): out.append(x)
    return out[::-1], [x for x in out if x not in undo]


def accept(folder, yes=True):
    """the video with this fix is the valid one now (or was thrown away)"""
    for f in Path(folder).glob("new_*_*.mp4"):
        if yes: os.replace(f, f.with_name("before_" + f.name[4:]))
        else: f.unlink(missing_ok=True)


class Patch:
    """one fix in one version, ready to be blended into pictures of the size out, whatever size it was made for"""
    def __init__(self, folder, version, undo=False, id=None, out=None):
        d = json.loads((Path(folder) / "fix.json").read_text(encoding="utf8")); self.id, self.undo, self.plain = id, undo, "first" in d
        self.lo, self.hi, self.out = d["lo"], d["hi"], tuple(d["out"])
        self.region, self.path, self.fade, self.f, self.whole = d["region"], np.array(d["path"], np.float32), d["fade"], d["feather"], d["whole"]
        if out and tuple(out) != self.out:
            k = np.array([out[0] / self.out[0], out[1] / self.out[1]] * 2); x, y, w, h = (max(0, round(v * q / 2)) * 2 for v, q in zip(self.region, k))
            x, y = min(x, out[0] - 2), min(y, out[1] - 2); self.region = [x, y, max(2, min(w, out[0] - x)), max(2, min(h, out[1] - y))]
            self.path = (self.path * k).astype(np.float32); self.f = max(1, round(self.f * k[1])) if self.f else 0; self.out = tuple(out)
        size = tuple(self.region[2:]); self.folder, self.version, self.rec = Path(folder), version, None
        self.clip = Clip(self.folder / f"raw_{'current' if undo else version}.mp4", self.lo if undo else d.get("first", self.lo), size); self.before = []
        if undo:                                        # the newest first: after a crash some frames were done twice
            for f in sorted(self.folder.glob("before_*_*.mp4"), key=lambda f: -f.stat().st_mtime):
                a, b = map(int, f.stem.split("_")[1:]); self.before.append((a, b, Clip(f, a, size)))

    def within(self, a, b):
        """the video has only frames [a, b): a preview doesn't fade where it starts or ends. (The picture of a fix has its fade in it already)"""
        if self.plain: self.fade = [self.fade[0] and self.lo > a, self.fade[1] and self.hi < b]
        return self

    def picture(self, i):
        for a, b, c in self.before:
            if a <= i < b: return c.get(i)
        return self.clip.get(i)

    def keep(self, i, region, fps):
        """remember what is about to be replaced"""
        if self.undo: return
        if self.rec and self.rec[1] != i: self.close()
        if self.rec is None: f = self.folder / "part.mp4"; self.rec = [i, i, Out(f, *self.region[2:], fps, 4), f]
        self.rec[2].add(region); self.rec[1] = i + 1
        if i + 1 == self.hi: self.close()

    def close(self):
        if self.rec: a, b, o, f = self.rec; self.rec = None; o.close(); os.replace(f, self.folder / f"new_{a}_{b}.mp4")
        self.clip.close()
        for _, _, c in self.before: c.close()

    def mask(self, i):
        x0, y0, w, h = self.region; k = i - self.lo; t = 1.0
        if not self.undo:
            if self.fade[0]: t = min(t, (k + 1) / (FADE + 1))
            if self.fade[1]: t = min(t, (self.hi - i) / (FADE + 1))
        if self.whole: return np.full((h, w), t, np.float32)
        cx, cy, bw, bh = self.path[k]; x = np.maximum(np.abs(np.arange(w, dtype=np.float32) + x0 + .5 - cx) - bw / 2, 0)
        y = np.maximum(np.abs(np.arange(h, dtype=np.float32) + y0 + .5 - cy) - bh / 2, 0)
        d = np.hypot(x[None], y[:, None]); d = np.maximum(d - self.f, 0) if self.undo else d           # an undo covers all that the fix touched
        m = np.clip(1 - d / self.f, 0, 1); return (t * m * m * (3 - 2 * m)).astype(np.float32)

    def blend(self, i, y, fps):
        """into an I420 10-bit numpy picture, in place"""
        self.keep(i, cut_out(y, *self.region), fps); put_in(y, self.picture(i), self.mask(i), self.region)

    def blend_gpu(self, torch, i, y, fps):
        """the same on the GPU"""
        x0, y0, w, h = self.region; H, W = y.shape[0] * 2 // 3, y.shape[1]; m, a = self.mask(i), self.picture(i)
        mc = m.reshape(h // 2, 2, w // 2, 2).mean((1, 3))
        Y = y[y0:y0 + h, x0:x0 + w]; C = y[H:].view(2, H // 2, W // 2)[:, y0 // 2:(y0 + h) // 2, x0 // 2:(x0 + w) // 2]
        self.keep(i, torch.cat([Y.to(torch.int32), C.to(torch.int32).reshape(h // 2, w)]).cpu().numpy().astype(np.uint16), fps)
        for p, q, k in ((Y, a[:h], m), (C, a[h:].reshape(2, h // 2, w // 2), mc)):
            b = p.to(torch.int32).float(); q = torch.from_numpy(q.astype(np.float32)).to(y.device)
            p.copy_((b + torch.from_numpy(k).to(y.device) * (q - b) + .5).clamp_(0, 1023).to(torch.int32))


def splice(video, out, patches, first, crf, preset, tick=lambda done, total: None):
    """video (its frame 0 is frame `first`) -> out, pictures only: the groups of pictures that a patch touches are encoded again with the
    same encoder settings, all other packets are copied. Returns the number of frames encoded again."""
    import av, fast_recavsr as R, recavsr_util as U
    c = av.open(str(video)); v = c.streams.video[0]; fps, tb = v.average_rate, v.time_base; w, h = v.width, v.height; keys, total = [], 0
    for p in c.demux(v):
        if p.pts is None: continue
        if p.is_keyframe: keys.append((total, p.pts))
        total += 1
    c.close(); runs = []; patches = [p for p in patches if p.lo < first + total and p.hi > first]
    for (s, t), e in zip(keys, [k for k, _ in keys[1:]] + [total]):
        if not any(p.lo < first + e and p.hi > first + s for p in patches): continue
        if runs and runs[-1][1] == s and e - runs[-1][0] < MAX_RUN: runs[-1][1] = e
        else: runs.append([s, e, t])
    todo, done, made = sum(e - s for s, e, _ in runs), 0, {}; tmp = [Path(str(out) + f".{s}.run.mp4") for s, _, _ in runs]
    try:
        for (s, e, t), f in zip(runs, tmp):
            W = NS(av=av, w=w, h=h, fps=fps, preset=preset, crf=crf); c = av.open(str(video)); v = c.streams.video[0]
            v.thread_type = "AUTO"; c.seek(t, stream=v, backward=True); n = s
            R.Writer.open(W, f)
            try:
                for fr in c.decode(v):
                    i = round(float(fr.pts * tb * fps))
                    if i < s: continue
                    if i >= e: break
                    if i != n: raise RuntimeError(f"frame {n} of {Path(video).name} can't be read")
                    y = fr.to_ndarray(format="yuv420p10le")
                    for p in patches:
                        if p.lo <= first + i < p.hi: p.blend(first + i, y, fps)
                    g = av.VideoFrame.from_ndarray(y, format="yuv420p10le"); g.color_range = g.colorspace = 1; g.pts = n - s; n += 1; done += 1
                    for p in W.s.encode(g): W.c.mux(p)
                    if done % 8 == 0: tick(done, todo)
                for p in W.s.encode(None): W.c.mux(p)
            finally: W.c.close(); c.close()
            if n != e: raise RuntimeError(f"frames {n} to {e} of {Path(video).name} can't be read")
            made[s] = (e, f)
        c = av.open(str(video)); v = c.streams.video[0]; o = av.open(str(out), "w"); vo = U.video_copy_stream(o, v)
        extra = v.codec_context.extradata; end = n = 0

        def put(p, i): p.pts = p.dts = round(Fraction(i) / fps / p.time_base); p.stream = vo; o.mux(p)
        try:
            for p in c.demux(v):
                if p.pts is None: continue
                if n in made:
                    end, f = made[n]; d = av.open(str(f)); z = d.streams.video[0]; j = n
                    if z.codec_context.extradata != extra: d.close(); raise RuntimeError("the new pieces have other encoder headers than the video")
                    for q in d.demux(z):
                        if q.dts is not None: put(q, j); j += 1
                    d.close()
                    if j != end: raise RuntimeError("a new piece has the wrong length")
                if n >= end: put(p, n)
                n += 1
        finally: o.close(); c.close()
    finally:
        for p in patches: p.close()
        for f in tmp: f.unlink(missing_ok=True)
    return todo


def main(job):
    """the finished file with its fixes as a new file; the old one stays as it is"""
    import shutil, time
    ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); import recavsr_util as U
    J = json.loads(Path(job).read_text(encoding="utf8")); out = Path(J["out"])
    a, b = out.with_name(out.stem + ".video.part.mp4"), out.with_name(out.stem + ".part.mp4"); last = [0.0]
    if J["codec"] == "av1": os.environ["RENDER_CODEC"], os.environ["SVT_CRF"] = "av1", str(J["crf"])

    if sys.platform == "darwin": import platform_mac; platform_mac.Awake()(True)
    else: import ctypes; ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)      # no sleep until this process ends

    def tick(d, t):
        if time.time() - last[0] > .3: last[0] = time.time(); send("progress", done=d, total=t)
    try:
        old = Path(J["rendered"]); need = old.stat().st_size * 2.1
        if (platform_mac.free_gb(out.parent) * 2 ** 30 if sys.platform == "darwin" else shutil.disk_usage(out.parent).free) < need: raise OSError(f"not enough disk space: {need / 2 ** 30:.0f} GB are needed next to the video")
        for p in J["patches"]: accept(p["folder"], False)
        n = U.packets(old); made = splice(old, a, [Patch(**p).within(J["first"], J["first"] + n) for p in J["patches"]], J["first"], J["crf"], J["preset"], tick)
        send("progress", done=1, total=1)
        info, scan = U.probe(J["source"]), U.scan(J["source"], Path(J["folder"]))
        # the same sound again: copied, or encoded the same way
        mode = U.add_audio(J["source"], a, b, scan["t0"] + J["first"] / float(info["fps"]), n / float(info["fps"]))
        if U.packets(b) != n: raise RuntimeError("the new file has the wrong length")
        os.replace(b, out); send("done", out=str(out), frames=made, audio=mode)
    except BaseException as e:
        import traceback; traceback.print_exc(); sys.stderr.flush(); send("failed", text=str(e))
    finally:
        for f in (a, b): f.unlink(missing_ok=True)


if __name__ == "__main__":
    sys.dont_write_bytecode = True; sys.path.insert(0, str(Path(__file__).resolve().parent))
    from messages import end_with_window, send
    end_with_window(); main(sys.argv[1]); os._exit(0)
