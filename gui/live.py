"""Live pictures of a running render: a small ring of finished frames in shared memory between the render process and the window.

The render writes, the window reads, nobody waits: a window that is too slow misses frames. The window says if it wants pictures
at all and how large (toggle off, minimised or hidden: no copies are made). Frames are scaled to that size on the GPU first.
"""
import hashlib, json, mmap, os, struct, sys
from pathlib import Path

SLOTS, PIXELS = 22, 1_200_000                     # pictures in the ring, most pixels per picture
HEAD, META = 64, 32                               # bytes: want, width, height, written | per slot: number, frame, width, height
SLOT = META + PIXELS * 4
SIZE = HEAD + SLOTS * SLOT                        # (only the part that is really written takes memory)


def read_json(path, default=None):
    try: return json.loads(Path(path).read_text(encoding="utf8"))
    except (OSError, ValueError): return default


def file_count(folder):
    """files in a folder and all below it (the window and the engine have to count the kernels the same way)"""
    return sum(len(f) for _, _, f in os.walk(folder))


def lock_name(folder):
    """held by the render of a project folder for as long as it works"""
    return "Local\\upscaler_render_" + hashlib.sha1(str(Path(folder).resolve()).lower().encode()).hexdigest()[:16]


class Ring:
    def __init__(self, name):
        if sys.platform == "darwin": import platform_mac; self.m = platform_mac.shared_memory(name, SIZE)
        else: self.m = mmap.mmap(-1, SIZE, tagname=name)
        self.tail = self._written()

    def _written(self): return struct.unpack_from("<q", self.m, 24)[0]

    def close(self):
        try: self.m.close()
        except BufferError: pass

    # ---- window
    def want(self, on, w=0, h=0):
        if w and h:
            k = min(1.0, (PIXELS / (w * h)) ** .5); w, h = int(w * k) // 2 * 2, int(h * k) // 2 * 2
            struct.pack_into("<qq", self.m, 8, w, h)
        struct.pack_into("<q", self.m, 0, int(bool(on)))

    def waiting(self): return self._written() - self.tail

    def skip(self): self.tail = self._written()

    def take(self):
        """(frame, width, height, RGBA bytes) of the next picture, or None"""
        n = self._written()
        if n <= self.tail: return None
        if n - self.tail > SLOTS - 2: self.tail = n - SLOTS // 2
        at = HEAD + self.tail % SLOTS * SLOT; num, f, w, h = struct.unpack_from("<4q", self.m, at)
        data = self.m[at + META:at + META + w * h * 4] if 0 < w * h <= PIXELS else None
        ok = num == self.tail and struct.unpack_from("<q", self.m, at)[0] == num; self.tail += 1
        return (f, w, h, data) if ok and data else None

    # ---- render
    def wanted(self):
        on, w, h = struct.unpack_from("<3q", self.m, 0); return (w, h) if on and w >= 8 and h >= 8 and w * h <= PIXELS else None

    def put(self, f, w, h, data):
        n = self._written(); at = HEAD + n % SLOTS * SLOT
        struct.pack_into("<q", self.m, at, -1); struct.pack_into("<3q", self.m, at + 8, f, w, h)
        self.m[at + META:at + META + w * h * 4] = data
        struct.pack_into("<q", self.m, at, n); struct.pack_into("<q", self.m, 24, n + 1)


class Sender:
    """in the render process. frame() costs one small GPU pass; the copy to normal memory is picked up by a thread"""

    def __init__(self, torch, name):
        import queue, threading
        self.t, self.ring = torch, Ring(name)
        self.free, self.q = queue.Queue(), queue.Queue(); self.bufs = 0; threading.Thread(target=self._run, daemon=True).start()

    def frame(self, f, plane, w0, h0):
        """plane: the finished (1.5 H, W) 10-bit BT.709 frame on its way to the encoder; only read"""
        s = self.ring.wanted()
        if not s: return
        if self.free.empty():
            if self.bufs == 4: return                                      # the window's copies are behind: drop this one
            self.bufs += 1; self.free.put(self.t.empty(PIXELS * 4, dtype=self.t.uint8, pin_memory=True))
        t, F, (w, h) = self.t, self.t.nn.functional, s; b = self.free.get()
        size = lambda x: F.interpolate(x, size=(h, w), mode="bilinear", antialias=h < x.shape[-2], align_corners=False)[0]
        y = (size(plane[:h0][None, None].float()) - 64) / 876; c = (size(plane[h0:].reshape(1, 2, h0 // 2, w0 // 2).float()) - 512) / 896
        rgb = t.stack([y[0] + 1.5748 * c[1], y[0] - 0.187324 * c[0] - 0.468124 * c[1], y[0] + 1.8556 * c[0], t.ones_like(y[0])], -1)
        x = (rgb.clamp(0, 1) * 255 + .5).to(t.uint8).reshape(-1); b[:x.numel()].copy_(x, non_blocking=True)
        e = t.cuda.Event(); e.record(); self.q.put((b, e, f, w, h))

    def _run(self):
        import time
        while True:
            b, e, f, w, h = self.q.get()
            while not e.query(): time.sleep(.003)
            self.ring.put(f, w, h, memoryview(b.numpy())[:w * h * 4]); self.free.put(b)
