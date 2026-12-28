"""Synced playback of the original and the upscaled pictures: one clock, one frame number, both sides change together."""
import time
from collections import OrderedDict

import numpy as np
from PySide6.QtCore import Property, QObject, QRectF, Qt, QTimer, Signal, Slot
from PySide6.QtGui import QImage
from PySide6.QtQuick import QQuickItem, QQuickWindow, QSGSimpleTextureNode, QSGTexture

import media

CACHE_MB = 48             # pictures kept per side, so steps back and forth are instant


class VideoPane(QQuickItem):
    """shows one picture; draws only when it gets another one"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFlag(QQuickItem.Flag.ItemHasContents, True); self.im, self.fresh, self._tiny = None, False, False

    def _set_tiny(self, on): self._tiny = on
    tiny = Property(bool, lambda s: s._tiny, _set_tiny)        # shown much smaller than decoded: needs mipmaps to stay smooth

    def show(self, im):
        if im is self.im: return
        self.im, self.fresh = im, True; self.update()

    def geometryChange(self, new, old):
        super().geometryChange(new, old); self.update()

    def updatePaintNode(self, node, data):
        if self.im is None or self.width() <= 0:
            if node is not None: node.setRect(QRectF())        # (returning None would leave the old picture on screen)
            return node
        if node is None:
            node = QSGSimpleTextureNode(); node.setOwnsTexture(True); node.setFiltering(QSGTexture.Filtering.Linear); self.fresh = True
        if self.fresh:
            O = QQuickWindow.CreateTextureOption; t = self.window().createTextureFromImage(self.im, O.TextureIsOpaque | O.TextureHasMipmaps if self._tiny else O.TextureIsOpaque)
            if self._tiny: t.setMipmapFiltering(QSGTexture.Filtering.Linear)
            node.setTexture(t); self.fresh = False
        node.setRect(QRectF(0, 0, self.width(), self.height()))
        return node


def smooth_scale(n, k):
    """matrix that enlarges n values k times, evenly blended"""
    x = np.clip((np.arange(n * k) + .5) / k - .5, 0, n - 1); i = np.minimum(x.astype(int), n - 2); m = np.zeros((n * k, n), np.float32)
    m[np.arange(n * k), i] = 1 - (x - i); m[np.arange(n * k), i + 1] = x - i; return m


class Backdrop(VideoPane):
    """behind everything: the picture, very blurred and dark. While pictures run it changes slowly, so cuts don't flash"""
    W, H, K = 32, 18, 10

    def __init__(self, parent=None):
        super().__init__(parent); self.now, self.n = None, 0
        def blur(n): g = np.exp(-((np.arange(n)[:, None] - np.arange(n)) / 2.6) ** 2 / 2); return (g / g.sum(1, keepdims=True)).astype(np.float32)
        self.down, self.across = smooth_scale(self.H, self.K) @ blur(self.H), smooth_scale(self.W, self.K) @ blur(self.W)
        self.noise = np.random.default_rng(1).random((self.H * self.K, self.W * self.K, 1), np.float32)       # hides the steps between dark shades

    def tint(self, im, soft):
        self.n += 1
        if soft and self.now is not None and self.n % 3: return
        A, T, W, H = Qt.AspectRatioMode.IgnoreAspectRatio, Qt.TransformationMode, self.W, self.H
        q = im.scaled(W * 4, H * 4, A, T.FastTransformation).scaled(W, H, A, T.SmoothTransformation).convertToFormat(QImage.Format.Format_RGBX8888)
        x = np.frombuffer(q.constBits(), np.uint8).reshape(H, W, 4)[..., :3].astype(np.float32); self.now = x if not soft or self.now is None else self.now + (x - self.now) * .12
        g = self.now.mean(2, keepdims=True); y = (g + (self.now - g) * .85) * .38; y *= 64 / np.maximum(64, y.max(2, keepdims=True))      # never bright: white words are on top
        y = np.einsum("ab,bcd,ec->aed", self.down, y, self.across, optimize=True); out = np.full((*y.shape[:2], 4), 255, np.uint8); out[..., :3] = y + self.noise
        self.show(QImage(out.tobytes(), out.shape[1], out.shape[0], out.shape[1] * 4, QImage.Format.Format_RGBX8888).copy())


class Cache:
    def __init__(self, mb): self.max, self.d, self.n = mb * 2 ** 20, OrderedDict(), 0

    def put(self, k, im):
        self.drop(k); self.d[k] = im; self.n += im.sizeInBytes()
        while self.n > self.max and len(self.d) > 1: self.drop(next(iter(self.d)))

    def drop(self, k):
        x = self.d.pop(k, None)
        if x is not None: self.n -= x.sizeInBytes()

    def clear(self): self.d.clear(); self.n = 0


class Side:
    """one picture: its decoder, its cache, and which clip covers a frame"""

    def __init__(self, on_ready, on_fail):
        self.dec = media.Decoder(); self.dec.ready.connect(on_ready); self.dec.failed.connect(on_fail)
        self.cache, self.pane, self.size = Cache(CACHE_MB), None, (2, 2)
        self.clip_at, self.playing = (lambda f: None), None      # clip_at(frame) -> (clip, first, last) or None

    def get(self, f):
        c = self.clip_at(f); return None if c is None else self.cache.d.get((c[0].path, f))

    def collect(self, until=None):
        got = None
        for clip, f, im in self.dec.take(until):
            if (im.width(), im.height()) == self.size:
                self.cache.put((clip.path, f), im); got = f if got is None else got
        return got


class Player(QObject):
    frameChanged = Signal(); playingChanged = Signal(); failed = Signal(str); mutedChanged = Signal()

    def __init__(self):
        super().__init__()
        self.left, self.right = Side(self._ready, self.failed.emit), Side(self._ready, self.failed.emit)
        self.total, self.fps, self.target, self.shown, self.drag = 0, 25.0, 0, -1, False
        self._play, self._muted, self.sound, self.t0, self.f0, self.info, self.path = False, False, None, 0.0, 0, None, None
        self.timer = QTimer(self); self.timer.setTimerType(Qt.TimerType.PreciseTimer); self.timer.setSingleShot(True); self.timer.timeout.connect(self._tick)
        self._volume = 1.0; self.following, self.at, self.back = False, None, None
        self.quiet = QTimer(self); self.quiet.setSingleShot(True); self.quiet.setInterval(8000); self.quiet.timeout.connect(self._rest)

    frame = Property(int, lambda s: s.target, notify=frameChanged)
    playing = Property(bool, lambda s: s._play, notify=playingChanged)
    muted = Property(bool, lambda s: s._muted, notify=mutedChanged)
    volume = Property(float, lambda s: s._volume, notify=mutedChanged)

    # ---- files
    def open(self, path, info, clip):
        self.close(); self.path, self.info, self.total, self.fps = path, info, info["frames"], float(info["fps"])
        self.left.clip_at = lambda f: (clip, 0, self.total - 1); self.target, self.shown = 0, -1

    def close(self):
        self.pause(); self.total = 0
        for s in (self.left, self.right):
            s.dec.idle(); s.cache.clear(); s.clip_at = lambda f: None
            if s.pane: s.pane.show(None)
        if self.back: self.back.show(None); self.back.now = None

    def resize(self, n):
        """the file is read now and has another number of frames than its header says"""
        self.total = n
        if self.target >= n: self.pause(); self.target = max(0, n - 1); self.frameChanged.emit()

    def shutdown(self):
        self.pause(); self.left.dec.close(); self.right.dec.close()

    def set_size(self, side, size):
        if side.size != size: side.size = size; side.cache.clear(); return True
        return False

    # ---- still pictures
    @Slot(int, bool)
    def goto(self, f, drag=False):
        if not self.total or self.following: return
        f = min(max(0, int(f)), self.total - 1); self.drag = drag; was = self._play
        if was and not drag: self._restart(f); return
        if was: self.pause()
        if f != self.target: self.target = f; self.frameChanged.emit()
        self.refresh()

    def _rest(self):
        """paused for a while: give the decoders' memory back, keep what is on screen"""
        for s in (self.left, self.right):
            s.dec.rest(); a = s.get(self.shown); s.cache.clear()
            c = s.clip_at(self.shown)
            if a is not None and c: s.cache.put((c[0].path, self.shown), a)

    def refresh(self):
        if not self.total or self._play or self.following: return
        self.quiet.start()
        if self.info["audio"] and hasattr(media.Sound, "wake"): media.Sound.wake()                 # (Mac)
        if self._show(self.target): return
        if self.left.get(self.target) is None: self.left.dec.seek(self.left.clip_at(self.target)[0], self.target, self.left.size, quick=self.drag)
        if not self.drag or self.left.get(self.target) is not None: self._seek_right(self.target)

    def _seek_right(self, f):
        c = self.right.clip_at(f)
        if c and self.right.get(f) is None: self.right.dec.seek(c[0], f, self.right.size)

    def _show(self, f):
        """both sides or nothing: True if frame f is now on screen"""
        a, b = self.left.get(f), self.right.get(f)
        if a is None or (b is None and self.right.clip_at(f) is not None): return False
        if a is not self.left.pane.im or b is not self.right.pane.im: self.left.pane.show(a); self.right.pane.show(b); self._tint(a, self._play or self.drag)
        self.shown = f; return True

    def _tint(self, im, soft):
        if self.back: self.back.tint(im, soft)

    def _ready(self):
        if self.following: return
        if self._play:
            if self.starting: self.left.collect(self.f0); self.right.collect(self.f0); self._begin()
            return
        k = self.left.collect(); self.right.collect()
        if self._show(self.target): return
        if self.drag and k is not None and not self._show(k): self._seek_right(k)       # the keyframe nearby, on both sides

    # ---- live pictures of a render: they come from outside, the original is decoded along with them
    def follow_start(self):
        self.pause(); self.quiet.stop(); self.following, self.at = True, None

    def follow_stop(self):
        if self.following: self.following, self.at = False, None; self.left.dec.idle(); self.frameChanged.emit(); self.refresh()

    def follow(self, f, im):
        """show the finished picture of frame f next to the original's; False: the original isn't decoded yet"""
        k = (self.left.size,)
        if self.at is None or self.at[0] != k or not self.at[1] <= f < self.at[1] + 60:
            self.left.dec.play(self.left.clip_at(f)[0], f, self.left.size, self.total - 1)
        self.at = (k, f); self.left.collect(f); a = self.left.get(f)
        if a is None: return False
        self.left.pane.show(a); self.right.pane.show(im); self._tint(a, True); self.shown = self.target = f; self.frameChanged.emit(); return True

    # ---- playback
    @Slot()
    def toggle(self):
        if self._play: self.pause()
        else: self.play()

    @Slot()
    def play(self):
        if not self.total or self._play or self.following: return
        self._play = True; self.quiet.stop(); self.playingChanged.emit(); self._restart(0 if self.target >= self.total - 1 else self.target)

    def _restart(self, f):
        if self.sound: self.sound.close(); self.sound = None
        self.target = f; self.frameChanged.emit(); self.starting = True; self.f0 = f; self.right.playing = None
        c = self.left.clip_at(f)[0]; self.left.dec.play(c, f, self.left.size, self.total - 1); self._feed_right(f); self.timer.start(400); self._begin()

    def _feed_right(self, f):
        """start the right side a little before the playhead reaches the next upscaled part"""
        for g in (f, f + 12):
            c = self.right.clip_at(g)
            if c:
                if self.right.playing != (c[0].path, c[2]):
                    self.right.playing = (c[0].path, c[2]); self.right.dec.play(c[0], max(f, c[1]), self.right.size, c[2])
                return
        self.right.playing = None

    def _begin(self):
        """the clock starts once the first picture of both sides is there"""
        if not self.starting or not self._show(self.f0): return
        self.starting = False; self.t0 = time.perf_counter()
        if self.info["audio"]: self.sound = media.Sound(self.path, self.f0 / self.fps, float(self.info["t0"] * self.info["tb"]), self._gain())
        self.timer.start(1)

    def _clock(self):
        s = self.sound.seconds() if self.sound else None
        if s is None and hasattr(self.sound, "waking") and self.sound.waking(): s = 0.0           # (Mac)
        if s is not None: self.t0 = time.perf_counter() - s          # keeps running evenly when the sound ends
        return time.perf_counter() - self.t0

    def _tick(self):
        if not self._play: return
        if self.starting: self.timer.start(50); self._ready(); return
        pos = self.f0 + self._clock() * self.fps; f = min(int(pos), self.total - 1)
        self.left.collect(f + 1); self.right.collect(f + 1); self._feed_right(f)
        if f != self.shown:
            if self._show(f):
                self.target = f; self.frameChanged.emit()
            elif pos >= self.total + self.fps: self.pause(); return           # the last pictures can't be read
            else: self.timer.start(4); return
        if f >= self.total - 1: self.pause(); return
        self.timer.start(max(1, int((f + 1 - pos) / self.fps * 1000) + 1))

    @Slot()
    def pause(self):
        if not self._play: return
        self._play = False; self.timer.stop(); self.quiet.start(); self.left.dec.idle(); self.right.dec.idle(); self.right.playing = None
        if self.sound: self.sound.close(); self.sound = None
        self.playingChanged.emit()

    @Slot()
    def mute(self):
        self._muted = not self._muted; self._louder()

    @Slot(float)
    def setVolume(self, v):
        """0 to 1. At 0 the sound is muted and the icon brings the last volume back"""
        v = min(1.0, max(0.0, v)); self._muted = v < .005; self._volume = self._volume if self._muted else v; self._louder()

    def _gain(self): return 0.0 if self._muted else self._volume ** 2            # (closer to how loud it seems than the plain number)

    def _louder(self):
        self.mutedChanged.emit()
        if self.sound: self.sound.gain = self._gain()
