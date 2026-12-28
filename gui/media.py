"""Video files for the window: exact frame numbers, background decoding on the CPU, sound. No torch, no Qt widgets.

Index      frame number <-> timestamp. Until the packet list is ready it counts with the frame rate, afterwards it is exact.
Decoder    one background thread per picture (original, upscaled). Only the newest request counts. It shrinks frames to the
           size shown on screen before they reach the window.
Sound      one background thread into the Windows wave device (winmm), so Qt's large multimedia package is not needed.
"""
import ctypes, threading, time
from collections import OrderedDict, deque
from fractions import Fraction

import os, sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import av
import deinterlace                                  # av.open() also reads interlaced videos as progressive ones (*.dei)
import numpy as np
from av.video.reformatter import Interpolation, VideoReformatter
from PySide6.QtCore import QObject, Signal
from PySide6.QtGui import QImage

EARLY = 30                # seek this many frames early: a decoder can drop the very frame of a non-IDR keyframe
KEEP = 6                  # frames kept just before an exact seek's target, so stepping back is instant


class Index:
    def __init__(self, t0, tb, fps, frames):
        self.t0, self.tb, self.fps, self.frames, self.pts = t0, Fraction(tb), Fraction(fps), frames, None

    def pts_of(self, i):
        if self.pts is not None: return int(self.pts[min(max(i, 0), len(self.pts) - 1)])
        return self.t0 + round(i / self.fps / self.tb)

    def frame_of(self, pts):
        if self.pts is not None: return int(np.searchsorted(self.pts, pts, "left"))
        return round((pts - self.t0) * self.tb * self.fps)


class Clip:
    """a file plus its index. first: frame number of the file's first frame in the source video (previews start later)"""

    def __init__(self, path, index, first=0):
        self.path, self.index, self.first = str(path), index, first


class Decoder(QObject):
    ready = Signal()          # something new is in take()
    failed = Signal(str)

    def __init__(self):
        super().__init__()
        self.ahead, self.cv, self.out = 8, threading.Condition(), deque()
        self.job, self.gen, self.stop, self.gone = None, 0, False, set()
        self.open_, self.pos = OrderedDict(), {}
        self.th = threading.Thread(target=self._run, daemon=True); self.th.start()

    # ---- window side
    def seek(self, clip, frame, size, quick=False):
        """the picture of one frame; quick: first the nearest keyframe before it, then the exact one"""
        self._put(("seek", clip, frame, size, quick))

    def play(self, clip, frame, size, last):
        """frames from `frame` on, `ahead` of them at a time, until `last`"""
        self._put(("play", clip, frame, size, last))

    def _put(self, job):
        with self.cv:
            self.job = job; self.gen += 1; self.out.clear(); self.cv.notify_all()

    def idle(self):
        self._put(None)

    def take(self, until=None):
        """finished pictures: [(clip, frame, QImage)], in playback only those up to frame `until` (the rest waits, so the
        decoder does too)"""
        L = []
        with self.cv:
            while self.out and (until is None or self.out[0][1] <= until): L.append(self.out.popleft())
            if L: self.cv.notify_all()
        return L

    def rest(self):
        """close the files (they keep decoded frames in memory); the next request opens them again"""
        self._put(("rest",))

    def let_go(self, folder):
        """close files in this folder, which are about to be deleted or replaced, also one that is playing; whatever else is asked for goes on"""
        with self.cv: self.gone.add(str(folder)); self.cv.notify_all()

    def close(self):
        with self.cv: self.stop = True; self.gen += 1; self.cv.notify_all()
        self.th.join(3)

    # ---- decoder thread
    def _run(self):
        while True:
            with self.cv:
                while not self.stop and self.job is None and not self.gone: self.cv.wait()
                if self.stop: break
                job, gen = self.job, self.gen; self.job = None
            self._leave()
            if job is None: continue
            if job[0] == "rest":
                for p in list(self.open_): self._drop(p)
                continue
            try:
                (self._seek if job[0] == "seek" else self._play)(gen, *job[1:])
            except Exception as e:
                self._drop(job[1].path)
                if self.gen == gen: self.failed.emit(f"{type(e).__name__}: {e}")
        for p in list(self.open_): self._drop(p)

    def _leave(self):
        """close what let_go() named"""
        with self.cv: gone, self.gone = self.gone, set()
        for p in [p for p in self.open_ if any(p.startswith(g) for g in gone)]: self._drop(p)

    def _drop(self, path):
        o = self.open_.pop(path, None); self.pos.pop(path, None)
        if o: o[0].close()

    def _container(self, clip):
        o = self.open_.get(clip.path)
        if o is None:
            while len(self.open_) >= 2: self._drop(next(iter(self.open_)))
            c = av.open(clip.path); v = c.streams.video[0]; v.thread_type = "AUTO"
            v.codec_context.thread_count = 4 if v.width * v.height < 600_000 else 8      # every thread keeps frames in memory
            o = self.open_[clip.path] = (c, v, VideoReformatter())
        self.open_.move_to_end(clip.path)
        return o

    def _image(self, f, o, size):
        w, h = size
        # its threads overwrite pixels at the left edge
        g = o[2].reformat(f, width=w, height=h, format="rgba", interpolation=Interpolation.BILINEAR, src_colorspace=deinterlace.matrix(f), threads=1)
        p = g.planes[0]; im = QImage(w, h, QImage.Format.Format_RGBA8888_Premultiplied); n = im.bytesPerLine()
        a = np.frombuffer(p, np.uint8).reshape(h, p.line_size); np.frombuffer(im.bits(), np.uint8).reshape(h, n)[:, :w * 4] = a[:, :w * 4]
        return im

    def _frames(self, clip, k, gen):
        """decoded (local frame number, frame) from the keyframe before k on; carries on without a seek where it can"""
        c, v, _ = self._container(clip); last = self.pos.get(clip.path)
        it = None
        if last is not None and last[0] < k <= last[0] + 12: it = last[1]
        if it is None:
            it = deinterlace.frames_at(c, v, clip.index.pts_of(max(0, k - EARLY)), clip.index.pts_of(k))
        for f in it:
            if self.gen != gen: self.pos.pop(clip.path, None); return
            if f.pts is None: continue
            i = clip.index.frame_of(f.pts); self.pos[clip.path] = (i, it); yield i, f
        self.pos.pop(clip.path, None)

    def _emit(self, gen, clip, i, im):
        with self.cv:
            if self.gen != gen: return False
            self.out.append((clip, i + clip.first, im))
        self.ready.emit(); return True

    def _seek(self, gen, clip, frame, size, quick):
        k = frame - clip.first; o = self._container(clip); near, first = deque(maxlen=KEEP), quick
        for i, f in self._frames(clip, k, gen):
            if first and i < k:
                first = False; self._emit(gen, clip, i, self._image(f, o, size))
            if i >= k:
                self._emit(gen, clip, i if i == k else k, self._image(f, o, size))
                for j, g in near:
                    if self.gen != gen: break
                    self._emit(gen, clip, j, self._image(g, o, size))
                break
            near.append((i, f))

    def _play(self, gen, clip, frame, size, last):
        k = frame - clip.first; o = self._container(clip)
        for i, f in self._frames(clip, k, gen):
            if i < k: continue
            if not self._emit(gen, clip, i, self._image(f, o, size)): return
            if i + clip.first >= last: return
            while True:
                with self.cv:
                    while len(self.out) >= self.ahead and self.gen == gen and not self.stop and not self.gone: self.cv.wait()
                    if self.gen != gen: return
                if not self.gone: break
                self._leave()
                if clip.path not in self.open_: return


# ============================================================================================== sound
class _Fmt(ctypes.Structure):
    _pack_ = 1
    _fields_ = [("tag", ctypes.c_ushort), ("ch", ctypes.c_ushort), ("rate", ctypes.c_uint), ("bps", ctypes.c_uint), ("align", ctypes.c_ushort),
                ("bits", ctypes.c_ushort), ("cb", ctypes.c_ushort)]


class _Hdr(ctypes.Structure):
    _fields_ = [("data", ctypes.c_void_p), ("len", ctypes.c_uint), ("rec", ctypes.c_uint), ("user", ctypes.c_size_t), ("flags", ctypes.c_uint),
                ("loops", ctypes.c_uint), ("next", ctypes.c_void_p), ("res", ctypes.c_size_t)]


class _MMTime(ctypes.Structure):
    _fields_ = [("type", ctypes.c_uint), ("val", ctypes.c_uint), ("pad", ctypes.c_uint)]


class Sound:
    """plays the sound of `path` from time t on. seconds() = how far it has really been heard, the clock of the playback; None
    while there is no sound (starting, no track, track over): the player then uses the system clock."""
    RATE, BLOCK, BLOCKS = 48000, 2400, 5      # 50 ms blocks, 250 ms ahead

    def __init__(self, path, t, start_time, gain=1.0):
        self.path, self.t, self.start_time, self.gain, self.was = str(path), t, start_time, gain, gain
        self.stop_, self.h, self.lock, self.over = threading.Event(), None, threading.Lock(), False
        self.th = threading.Thread(target=self._run, daemon=True); self.th.start()

    def seconds(self):
        with self.lock:
            if not self.h or self.over: return None
            m = _MMTime(2); ctypes.windll.winmm.waveOutGetPosition(self.h, ctypes.byref(m), ctypes.sizeof(m))
            return m.val / self.RATE if m.type == 2 and m.val else None

    def close(self):
        self.stop_.set(); self.th.join(2)

    def _loud(self, y):
        """a block at today's loudness; a change is spread over the block, so it doesn't click"""
        a, b = self.was, self.gain; self.was = b
        return np.ascontiguousarray(y) if a == b == 1 else (y * np.linspace(a, b, len(y), dtype=np.float32)[:, None]).astype(np.int16)

    def _pcm(self, c, a):
        new = lambda: av.AudioResampler(format="s16", layout="stereo", rate=self.RATE); rs, kind, begun = new(), None, False
        for p in c.demux(a):
            if self.stop_.is_set(): return
            try: frames = p.decode()
            except av.error.InvalidDataError: continue
            for f in frames:
                k = f.format.name, f.layout.name, f.sample_rate
                if kind and k != kind: rs = new()                   # TV recordings change between stereo and 5.1
                kind = k
                for g in rs.resample(f):
                    x = g.to_ndarray().reshape(-1, 2)
                    if not begun:                                   # cut or pad so that sample 0 belongs to time t
                        at = (float(f.pts * f.time_base) if f.pts is not None else self.t + self.start_time) - self.start_time
                        d = round((self.t - at) * self.RATE)
                        if d >= len(x): continue
                        x = x[d:] if d > 0 else np.concatenate([np.zeros((min(-d, self.RATE * 600), 2), np.int16), x]); begun = True
                    yield x

    def _run(self):
        W = ctypes.windll.winmm; h = ctypes.c_void_p(); c = None; H = []
        try:
            c = av.open(self.path)
            if not c.streams.audio: return
            a = c.streams.audio[0]; c.seek(int(max(0, self.t + self.start_time - 0.5) * av.time_base), backward=True)
            f = _Fmt(1, 2, self.RATE, self.RATE * 4, 4, 16, 0)
            if W.waveOutOpen(ctypes.byref(h), 0xFFFFFFFF, ctypes.byref(f), 0, 0, 0): return
            H = [(_Hdr(), (ctypes.c_byte * (self.BLOCK * 4))()) for _ in range(self.BLOCKS)]; used = [False] * self.BLOCKS
            for x, b in H:
                x.data, x.len = ctypes.addressof(b), self.BLOCK * 4; W.waveOutPrepareHeader(h, ctypes.byref(x), ctypes.sizeof(x))
            k, rest, L = 0, np.zeros((0, 2), np.int16), self._pcm(c, a); end = False
            while not self.stop_.is_set() and not end:
                while len(rest) < self.BLOCK:
                    x = next(L, None)
                    if x is None: end = True; break
                    rest = np.concatenate([rest, x]) if len(rest) else x
                if self.stop_.is_set(): break
                y = rest[:self.BLOCK]; rest = rest[self.BLOCK:]
                if len(y) < self.BLOCK: y = np.concatenate([y, np.zeros((self.BLOCK - len(y), 2), np.int16)])
                x, b = H[k]
                while used[k] and not x.flags & 1 and not self.stop_.is_set(): time.sleep(.005)       # WHDR_DONE
                if self.stop_.is_set(): break
                # (a name of its own: .ctypes.data alone doesn't keep the array in memory)
                y = self._loud(y); ctypes.memmove(b, y.ctypes.data, len(b))
                W.waveOutWrite(h, ctypes.byref(x), ctypes.sizeof(x)); used[k] = True; k = (k + 1) % self.BLOCKS
                with self.lock: self.h = h
            while not self.stop_.is_set() and not all(x.flags & 1 for (x, _), u in zip(H, used) if u): time.sleep(.02)
        except Exception: pass
        finally:
            with self.lock: self.over = True; self.h = None
            if h:
                W.waveOutReset(h)
                for x, _ in H: W.waveOutUnprepareHeader(h, ctypes.byref(x), ctypes.sizeof(x))
                W.waveOutClose(h)
            if c: c.close()


if sys.platform == "darwin": import platform_mac; Sound = platform_mac.sound(Sound)


def probe(path):
    """what the window shows at once (no packet scan): a dict, or raises"""
    with av.open(str(path)) as c:
        if not c.streams.video: raise ValueError("there is no video in it")
        v = c.streams.video[0]; f = next(c.decode(v), None)
        if f is None: raise ValueError("none of its frames can be read")
        sar = v.sample_aspect_ratio or Fraction(1)
        rate = Fraction(v.average_rate or v.guessed_rate or 25)
        best = min(deinterlace.STD, key=lambda r: abs(r - rate)); fps = best if abs(best - rate) < 0.01 else rate      # as recavsr_util.snap_fps
        tb = v.time_base; start = f.pts or 0
        dur = float(v.duration * tb) if v.duration else float(c.duration or 0) / av.time_base
        return dict(raw_w=v.width, raw_h=v.height, w=int(round(v.width * float(sar) / 2)) * 2, h=v.height // 2 * 2, fps=fps, tb=tb, t0=start,
                    frames=max(1, v.frames or round(dur * float(fps))), audio=bool(c.streams.audio), turned=int(getattr(f, "rotation", 0) or 0) % 360, hdr=int(v.codec_context.color_trc or 0) in (16, 18))
