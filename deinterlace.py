"""Interlaced video as if it were progressive, and video with missing frames as if it had them all, while it is read: no converted copy on
the disk, and a preview is there at once.

A small text file NAME.dei stands for the video: {"file": VIDEO, "mode": "double" | "same", "order": "tff" | "bff"}. Importing this
module makes av.open() understand such files; everything else goes to PyAV as before. The picture comes from ffmpeg's bwdif filter,
which looks at the frames before and after. double: every half-picture becomes a frame (29.97 -> 59.94 fps), as smooth as the tape;
same: one frame per frame. Sound is the video's own. bwdif only sees its direct neighbours, so a frame comes out the same wherever
the reading began, if that was at least two frames earlier; seek() sees to it.

"fill": {"fps": "30000/1001", "t0": first timestamp, "n": number of frames} (see grid()) gives every frame number a picture: where the
capture dropped a frame, or one is damaged, the one before it is shown again. Else the sound would be late from there on, and one bad
frame in ten hours would stop everything. "mode": "off" fills without deinterlacing.
"""
import json, os
from fractions import Fraction
from pathlib import Path

import av

real_open = getattr(av, "open_without_dei", av.open)


def matrix(f):
    """the colour matrix to read frame (or stream) f with. HD video that doesn't name one is BT.709, as players take it; ffmpeg would take BT.601"""
    return 1 if f.colorspace == 2 and (f.width >= 1280 or f.height > 576) else f.colorspace


def grid(P, tb, fps):
    """(the "fill" entry for sorted timestamps P, how many frames are missing), or (None, 0) if they don't lie on an even grid"""
    import numpy as np
    if len(P) < 2: return None, 0
    x = (np.asarray(P) - int(P[0])) * float(tb * fps); k = np.rint(x); n = int(k[-1]) + 1; holes = n - len(P)
    if np.abs(x - k).max() > .3 or (np.diff(k) < 1).any() or holes > .1 * n: return None, 0
    return dict(fps=str(Fraction(fps)), t0=int(P[0]), n=n), holes


STD = [Fraction(n, d) for n, d in ((24000, 1001), (24, 1), (25, 1), (30000, 1001), (30, 1), (50, 1), (60000, 1001), (60, 1))]


def even(P, tb):
    """the "fill" entry for a video with a variable frame rate: a standard rate if every frame then has a place of its own (film on DVDs is
    shown for 2 and 3 fields in turn), else the rate most of its frames have (60 at most). Where it is slower, frames are shown again;
    where it is faster, some are left out. The length, and so the sound, stays right."""
    import numpy as np
    d = np.diff(np.asarray(P)); d = d[d > 0]
    if not len(d): return None
    x = (np.asarray(P) - int(P[0])) * float(tb); r = (len(P) - 1) / x[-1]; k = np.arange(len(P))
    near = [(float(np.ptp(x * float(s) - k)), s) for s in STD if abs(float(s) - r) < .01 * r]
    if near and (np.rint(x * float(min(near)[1])) == k).all(): return dict(fps=str(min(near)[1]), t0=int(P[0]), n=len(P))
    m = np.median(d); m = m if (np.abs(d - m) <= .25 * m).any() else np.sort(d)[len(d) // 2 - 1]      # half of the frames short, half long: the short ones
    r = min(60.0, 1 / (float(d[np.abs(d - m) <= .25 * m].mean()) * float(tb))); s = min(STD, key=lambda x: abs(float(x) - r))
    fps = s if abs(float(s) - r) < .03 * r else Fraction(r).limit_denominator(1001)
    return dict(fps=str(fps), t0=int(P[0]), n=int(round(float((int(P[-1]) - int(P[0])) * tb * fps))) + 1)


def fields(src):
    """does every half-picture have a time of its own (H.264 of some TV recordings and camcorders)? Then the time from one frame to the next, else None"""
    import numpy as np
    with av.open(str(src)) as c:
        v = c.streams.video[0]
        if v.codec_context.name not in ("h264", "hevc"): return None
        P, F = [], []
        for p in c.demux(v):
            if p.pts is not None: P.append(p.pts)
            try: F += [f.pts for f in p.decode() if f.pts is not None]
            except av.error.InvalidDataError: pass
            if len(P) >= 160: break
    F = np.unique(F)
    if len(F) < 8: return None
    P = np.unique(P); T = float(np.median(np.diff(F))); half = np.setdiff1d(P[(P >= F[0]) & (P <= F[-1])], F)
    if len(half) < .2 * len(F): return None
    at = (half - F[np.searchsorted(F, half) - 1]) / T; return T if np.mean(np.abs(at - .5) < .15) > .8 else None


def whole(P, T):
    """the times of whole frames among sorted times P, some of which are those of second halves; T: from one frame to the next"""
    import numpy as np
    out, last = [], None
    for p in P.tolist():
        if last is None or p - last > .75 * T: out.append(p); last = p
    return np.array(out, np.int64)


def shown(c, v):
    """the packets that are frames of the video: with a time, and not from before the start of one that was cut without encoding it again"""
    return (p for p in c.demux(v) if p.pts is not None and not p.is_discard)


def make(path, video, mode, order, fill=None):
    """writes the .dei file (only if it says something else: its date is part of the keys of the caches) and returns its path"""
    d = dict(file=str(video), mode=mode, order=order); d.update(dict(fill=fill) if fill else {}); p = Path(path)
    try:
        if json.loads(p.read_text(encoding="utf8")) == d: return str(p)
    except (OSError, ValueError): pass
    p.parent.mkdir(parents=True, exist_ok=True); p.write_text(json.dumps(d), encoding="utf8"); return str(p)


class Packet:
    """stands for the packet of a half-picture where only times are asked for"""
    is_discard = False
    def __init__(self, pts, dts, key, tb): self.pts, self.dts, self.is_keyframe, self.time_base = pts, dts, key, tb


class Video:
    """the video stream with the new frame rate; anything else is the real stream's"""
    def __init__(self, v, k, fill=None):
        self.__dict__.update(real=v, k=k, n=fill and fill["n"], rate=Fraction(fill["fps"] if fill else v.average_rate or v.guessed_rate or 25))
        self.__dict__["half"] = round(1 / self.rate / v.time_base)

    def __getattr__(self, n): return getattr(self.real, n)
    def __setattr__(self, n, x): setattr(self.real, n, x)
    average_rate = property(lambda s: s.rate * s.k); guessed_rate = average_rate; base_rate = average_rate
    time_base = property(lambda s: s.real.time_base / s.k)
    frames = property(lambda s: (s.n or s.real.frames or 0) * s.k)
    duration = property(lambda s: None if s.real.duration is None else s.real.duration * s.k)
    start_time = property(lambda s: None if s.real.start_time is None else s.real.start_time * s.k)


class Streams:
    def __init__(self, c, v): self.video, self.audio = [v], c.streams.audio


class Container:
    def __init__(self, path):
        d = json.loads(Path(path).read_text(encoding="utf8")); self.c, self.k = real_open(d["file"]), 2 if d["mode"] == "double" else 1
        self.args = f"mode={'send_field' if self.k == 2 else 'send_frame'}:parity={d['order']}:deint=all" if d["mode"] != "off" else None
        self.fill = d.get("fill"); self.v = Video(self.c.streams.video[0], self.k, self.fill); self.sought = None
        self.streams = Streams(self.c, self.v)

    def __getattr__(self, n): return getattr(self.c, n)
    def __enter__(self): return self
    def __exit__(self, *a): self.close()
    def close(self): self.c.close()

    def seek(self, offset, *, stream=None, **k):
        if stream is self.v: self.sought = offset // self.k; t = max(self.sought - 3 * self.v.half, min(0, self.v.real.start_time or 0)); return self.c.seek(t if offset else 0, stream=self.v.real, **k)      # (.avi files refuse a time before the start)
        self.sought = None if not offset else -1
        return self.c.seek(offset, stream=stream, **k)

    # ---- every frame number once, if there is a "fill"
    def _slot(self, pts): return round((pts - self.fill["t0"]) * self.v.real.time_base * self.v.rate)
    def _time(self, k): return self.fill["t0"] + round(k / self.v.rate / self.v.real.time_base)

    def _packets(self):
        if not self.fill: yield from ((p.pts, p.dts, p.is_keyframe) for p in self.c.demux(self.v.real) if not p.is_discard); return
        n, seen, low = self.fill["n"], set(), 0 if self.sought is None else None
        for p in self.c.demux(self.v.real):
            if p.pts is None or p.is_discard: continue
            s = self._slot(p.pts)
            if low is None: low = s
            if not 0 <= s < n or s in seen or s < low: continue
            seen.add(s); yield self._time(s), self._time(s) if p.dts is None else p.dts, p.is_keyframe
            while low < s - 64:                              # (frames are stored out of order, but not by that much)
                if low not in seen: yield self._time(low), self._time(low), False
                seen.discard(low); low += 1
        for k in range(low or 0, n):
            if k not in seen: yield self._time(k), self._time(k), False

    def _good(self):
        """the frames that can be decoded"""
        for p in self.c.demux(self.v.real):
            try: L = p.decode()
            except av.error.InvalidDataError: continue
            yield from L

    def _frames(self):
        """(frame, timestamp); the frame may be the same object again"""
        if not self.fill: yield from ((f, f.pts) for f in self.c.decode(self.v.real) if f.pts is not None); return
        n, last, at = self.fill["n"], None, -1; goal = self._slot(self.sought) if self.sought is not None and self.sought >= 0 else None; back = 60
        if goal is not None and goal <= 0: goal = None                                        # from the start: pictures missing there are filled in too
        it = self._good()
        while True:
            f = next(it, None)
            if f is None and (last is not None or not goal): break
            if f is not None and f.pts is None: continue
            s = n if f is None else self._slot(f.pts)
            if last is None and goal is not None and s > goal > 0 and back < 100000:      # what it was to start from is damaged: start earlier
                t = goal - back; back *= 4; self.c.seek(self._time(max(0, t)) if t > 0 else 0, stream=self.v.real, backward=True); it = self._good()
                if t <= 0: goal = None; at = -1
                continue
            if f is None: break
            if not 0 <= s < n or s <= at: continue
            if last is None and goal is not None: at = s - 1
            for k in range(at + 1, s): yield last or f, self._time(k)
            yield f, self._time(s); last, at = f, s
        if last is not None:
            for k in range(at + 1, n): yield last, self._time(k)

    def demux(self, *a, **k):
        if not (a and a[0] is self.v or k.get("video") == 0): yield from self.c.demux(*a, **k); return
        tb = self.v.time_base
        for pts, dts, key in self._packets():
            for i in range(self.k): yield Packet(*(None if t is None else t * self.k + i * self.v.half for t in (pts, dts)), key and not i, tb)

    def decode(self, *a, **k):
        if not (a and a[0] is self.v or k.get("video") == 0): yield from self.c.decode(*a, **k); return
        g, wait, n = None, [], 0

        def pull():
            nonlocal n
            while wait:
                try: f = out.pull()
                except (av.error.BlockingIOError, av.error.EOFError): return
                pts, cs, cr = wait[0]; f.pts, f.time_base = pts * self.k + n * self.v.half, tb; f.colorspace, f.color_range = cs, cr; n += 1
                if n == self.k: n = 0; wait.pop(0)
                yield f
        tb = self.v.time_base
        for f, t in self._frames():
            if g is None:
                g = av.filter.Graph(); b = g.add_buffer(width=f.width, height=f.height, format=f.format, time_base=self.v.real.time_base)
                x = g.add("bwdif", self.args) if self.args else g.add("null"); out = g.add("buffersink"); b.link_to(x); x.link_to(out)
                g.configure()
            wait.append((t, f.colorspace, f.color_range)); f.pts, f.time_base = t, self.v.real.time_base; b.push(f); yield from pull()
        if g is not None: b.push(None); yield from pull()


def frames_at(c, v, goal, need):
    """the decoded frames of c from timestamp `goal` or somewhat before it on; the first one is not after `need`. A seek alone doesn't promise
    that: in .ts files it lands anywhere, and the decoder then waits for the next keyframe; in .mpg files one to the start finds the second
    keyframe. So it is done again from further back until it fits."""
    step = 60 / float(v.average_rate or 25) / float(v.time_base); back = 0
    if isinstance(v, Video) and not v.n: need -= 3 * v.half * v.k                               # (bwdif also looks at the frames before)
    while True:
        first = back and goal - back <= 0; c.seek(0 if first else int(goal - back), stream=v, backward=True, any_frame=False); it = c.decode(v)
        try: f = next((f for f in it if f.pts is not None), None)
        except av.error.InvalidDataError:
            if first: raise
            f = None
        if first or f is not None and f.pts <= need: break
        back = back * 4 or step
    if f is not None: yield f; yield from it


def opened(file, *a, **k):
    return Container(file) if isinstance(file, (str, os.PathLike)) and str(file).lower().endswith(".dei") else real_open(file, *a, **k)


av.open_without_dei = real_open; av.open = opened
