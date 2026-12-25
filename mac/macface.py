"""Face detector for Macs (Apple's Vision framework), in place of winface.ps1: same output as hybrid_faces._detect.

Windows' detector finds upright faces only, so there every frame is searched at 8 rotations and each hit counts as a vote.
Vision finds faces at any angle and reports the angle; the votes are made from it: one for every rotation the Windows
detector would have found the face at. Checked on a film with known faces:
  * size: Vision's box is 0.72 of the height Windows reports (through the pose model, whose sizes were calibrated on 60 heads
    that Windows' detector found too), the same at every angle
  * Vision works at a fixed resolution, about 3-4% of the picture is the smallest face: the frame is searched whole and in
    tiles of TILE pixels, which finds faces from ~20 px on (Windows: ~35)"""
import math
import threading

import cv2
import numpy as np

SCALE, TILE, MAX_TILES = 0.72, 220, 12
REACH, SURE = 35, .65                         # Windows finds a face up to about this tilt; below this confidence: one vote only
_first, _ready = threading.Lock(), False


def _vision(g):
    """_search, but its first run alone: pyobjc looks its functions up on first use, and two threads doing that at once crash it"""
    global _ready
    if not _ready:
        with _first:
            if not _ready: _search(np.zeros((64, 64), np.uint8)); _ready = True
    return _search(g)


def _search(g):
    """grey (h, w) uint8 -> [[cx, cy, height, confidence, degrees counter-clockwise]]"""
    import objc, Quartz, Vision
    h, w = g.shape
    with objc.autorelease_pool():
        d = Quartz.CFDataCreate(None, g.tobytes(), g.size)
        im = Quartz.CGImageCreate(w, h, 8, 8, w, Quartz.CGColorSpaceCreateDeviceGray(), 0, Quartz.CGDataProviderCreateWithCFData(d), None, False, 0)
        r = Vision.VNDetectFaceRectanglesRequest.alloc().init(); r.setRevision_(3)
        ok, e = Vision.VNImageRequestHandler.alloc().initWithCGImage_options_(im, None).performRequests_error_([r], None)
        if not ok: raise RuntimeError(f"Vision face detector: {e}")
        out = []
        for o in r.results() or ():
            b = o.boundingBox(); W, H = b.size.width * w, b.size.height * h
            out.append([b.origin.x * w + W / 2, (1 - b.origin.y) * h - H / 2, H, float(o.confidence()), math.degrees(o.roll() or 0), W])
    return out


def _tiles(w, h):
    """overlapping squares (by a third) that cover the frame"""
    t = TILE
    while True:
        xs, ys = ([0] if n <= t else np.linspace(0, n - t, math.ceil((n - t) / (t * 2 / 3)) + 1).round().astype(int).tolist() for n in (w, h))
        if len(xs) * len(ys) <= MAX_TILES: return [(x, y, min(t, w), min(t, h)) for y in ys for x in xs]
        t = int(t * 1.15)


def faces(g):
    """grey frame -> [[cx, cy, face px as Windows' detector reports it, confidence, roll]], every face once"""
    h, w = g.shape; found = _vision(np.ascontiguousarray(g))
    T = _tiles(w, h)
    if len(T) > 1:
        for x, y, tw, th in T:
            for cx, cy, H, c, r, W in _vision(np.ascontiguousarray(g[y:y + th, x:x + tw])):
                cut = (x > 0 and cx - W / 2 < 2) or (y > 0 and cy - H / 2 < 2) or (x + tw < w and cx + W / 2 > tw - 2) or (y + th < h and cy + H / 2 > th - 2)
                if not cut: found.append([cx + x, cy + y, H, c, r, W])        # a face cut by the tile's edge is whole in another one
    out = []
    for f in sorted(found, key=lambda f: -f[3]):
        if all(math.hypot(f[0] - q[0], f[1] - q[1]) > .5 * max(f[2], q[2]) for q in out): out.append(f)
    return [[cx, cy, H / SCALE, c, r] for cx, cy, H, c, r, _ in out]


def detect(frames, angles):
    """list of grey frames -> per frame [[cx, cy, face px, angle], ...]: angle = the counter-clockwise turn of the frame
    (cv2.getRotationMatrix2D) that puts the face upright"""
    out = []
    for g in frames:
        r = []
        for cx, cy, s, c, roll in faces(g):
            off = sorted((abs((a + roll + 180) % 360 - 180), a) for a in angles)      # turning by -roll makes it upright
            votes = [a for d, a in off if d <= REACH] or [off[0][1]]
            r += [[round(cx, 1), round(cy, 1), round(s, 1), a] for a in (votes if c >= SURE else votes[:1])]
        out.append(r)
    return out
