"""Camera motion per shot (2026-12-18, for --mc-lock auto): median global shift between neighbouring frames, from phase
correlation on quarter-size luma, in source pixels per frame. MC-StaticLock pays off on drifting/panning shots; on still
(tripod) shots StaticLock already holds the background, so auto mode leaves MC off there. ~2 ms per frame on the CPU.
Handheld shots drift a median 0.4-1.7 px/frame; a tripod shot reads < ~0.15 (phase-correlation noise)."""
import json, sys
from pathlib import Path
import numpy as np
import hybrid_faces as HF, recavsr_util as U


def shot_motion(src, a, b, cuts):
    """{shot start: median shift (src px/frame)} for the shots of frames [a, b) (a, b at cuts or the ends)"""
    HF.CV in sys.path or sys.path.append(HF.CV); import av, cv2
    E = sorted({c for c in cuts if a < c < b} | {a, b})
    c = av.open(src); v = c.streams.video[0]; v.thread_type = "AUTO"; fps = float(U.snap_fps(v)); st = U.first_pts(src)
    it = U.deinterlace.frames_at(c, v, round(max(0, a - 30) / fps / v.time_base) + st, int((a + .49) / fps / v.time_base) + st) if a else c.decode(v)
    sh = {}; prev = None; win = None; cut = set(E)
    for f in it:
        i = round(float((f.pts - st) * v.time_base) * fps)
        if i < a: continue
        if i >= b: break
        g = f.reformat(width=max(16, f.width // 4), height=max(16, f.height // 4), format="gray").to_ndarray().astype(np.float32)
        if win is None: win = cv2.createHanningWindow(g.shape[::-1], cv2.CV_32F)
        if prev is not None and i not in cut:
            (dx, dy), _ = cv2.phaseCorrelate(prev, g, win); sh[i] = 4 * float(np.hypot(dx, dy)) * f.width / (4 * g.shape[1])
        prev = g
    c.close()
    out = {}
    for s, e in zip(E, E[1:]):
        m = [sh[i] for i in range(s + 1, e) if i in sh]
        out[s] = round(float(np.median(m)), 3) if m else 0.0
    return out


def segment_motion(src, a, b, cuts, work):
    """cached per segment in the work folder: mo_<a>_<b>.json"""
    f = Path(work) / f"mo_{a}_{b}.json"
    if f.exists(): return {int(k): v for k, v in json.loads(f.read_text()).items()}
    m = shot_motion(src, a, b, cuts); tmp = f.with_suffix(".tmp"); tmp.write_text(json.dumps(m)); tmp.replace(f); return m
