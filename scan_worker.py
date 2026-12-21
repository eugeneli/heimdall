"""Scene-cut scan worker: python -I scan_worker.py SRC START_PTS END_PTS OUT.npz  (no torch; run in parallel).
Decodes frames with pts in [START_PTS, END_PTS) (END_PTS < 0: to the end) and writes per-frame luma-diff / histogram-diff
vs the previous frame (first = 0) plus first/last 160x120 luma and histograms for stitching."""
import os, sys
sys.dont_write_bytecode = True; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import av
import deinterlace                                  # (av.open also reads *.dei)
import numpy as np

src, a, b, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
c = av.open(src)
v = c.streams.video[0]
v.thread_type = "AUTO"
early = round(30 / float(v.average_rate or 25) / float(v.time_base)) if a else 0     # the decoder can drop the very frame it was sent to
c.seek(max(min(a, 0), a - early), stream=v, backward=True, any_frame=False)
W = np.array([0.299, 0.587, 0.114], np.float32)
d, h, prev, ph, first, t0 = [], [], None, None, None, None
for f in c.decode(v):
    if f.pts < a:
        continue
    if 0 <= b <= f.pts:
        break
    if t0 is None:
        t0 = f.pts
    y = (f.reformat(width=160, height=120, format="rgb24", interpolation="AREA").to_ndarray().astype(np.float32) @ W) / 255
    hist = np.histogram(y, bins=32, range=(0, 1))[0] / y.size
    if first is None:
        first = (y, hist)
    d.append(0.0 if prev is None else float(np.abs(y - prev).mean()))
    h.append(0.0 if ph is None else float(np.abs(hist - ph).sum() / 2))
    prev, ph = y, hist
    if len(d) % 500 == 0:
        with open(os.path.splitext(out)[0] + ".count", "w") as g: g.write(str(len(d)))
np.savez(out + ".part.npz", d=np.array(d), h=np.array(h), fy=first[0], fh=first[1], ly=prev, lh=ph); os.replace(out + ".part.npz", out)
