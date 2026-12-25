"""Pose trigger for the hybrid upscaler: finds heads the Windows face detector misses (tiny people in wide shots, faces
under hair, behind a leg, turned away a little) with a person-keypoint model (torchvision Keypoint R-CNN, BSD, weights
in the torch hub cache, 226 MB). Every EVERY-th frame; one GPU pass of its own (~15 min per movie, 1.5 GB), run BEFORE
the render, never next to it.

  python -I hybrid_pose.py SOURCE OUT.json [--start A --end B]

OUT.json: {"every": 32, "heads": {frame: [[x, y, face_px, eyes], ...]}} in source pixels; face_px is the face height the
face detector would report (keypoint span x 1.8 x 0.8, calibrated on 60 heads both found).
merge() adds heads with no detected face to the dense face samples, so the tracker and the < 52 px swap treat them like
any small face; heads from HI px up go to a risky list for review instead (no automatic fix for those).
"""
import json, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
DIR = HERE / "full_run"                                   # where the passes are cached
EVERY, SCORE, KP, CAL, MAXF = 32, .85, 1.0, .8, 150     # frame step, person score, keypoint logit, size calibration, larger = a body part


def run(src, a=0, b=None, out=None):
    """detect heads in frames a, a+EVERY, ... < b; returns {frame: [[x, y, face_px, eyes]]}"""
    import av, numpy as np, torch, torchvision
    sys.path.insert(0, str(HERE)); import recavsr_util as U
    M = torchvision.models.detection.keypointrcnn_resnet50_fpn(weights="DEFAULT").eval().cuda()
    M.rpn._pre_nms_top_n["testing"] = M.rpn._post_nms_top_n["testing"] = 300   # + fp16: 24% faster, all small heads kept (2026-12-16)
    M.roi_heads.score_thresh, M.roi_heads.detections_per_img = SCORE, 16        # keypoint head only on boxes we keep: same heads,
    M.backbone.to(memory_format=torch.channels_last)                            # with channels_last 42 -> 32 ms/frame (2026-12-16)
    c = av.open(str(src)); v = c.streams.video[0]; v.thread_type = "AUTO"; fps = float(U.snap_fps(v))
    a0, a = a, (a + EVERY - 1) // EVERY * EVERY
    first = U.first_pts(src)
    it = U.deinterlace.frames_at(c, v, round(max(0, a - 60) / fps / v.time_base) + first, int((a + .49) / fps / v.time_base) + first) if a else c.decode(v)
    H, buf, t0 = {}, [], time.time()

    def flush():
        x = [torch.from_numpy(im).cuda().permute(2, 0, 1).float() / 255 for _, im in buf]
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16): O = M(x)
        for (i, _), o in zip(buf, O):
            r = []
            for s, kp, kc in zip(o["scores"].float().cpu().numpy(), o["keypoints"].float().cpu().numpy(), o["keypoints_scores"].float().cpu().numpy()):
                ok = [j for j in range(5) if kc[j] > KP]; eyes = sum(j < 3 for j in ok)
                if s < SCORE or len(ok) < 2 or eyes < 1: continue              # no nose/eye: back of the head or not a head
                P = kp[ok, :2]; f = max(24., float(np.ptp(P, 0).max()) * 1.8) * CAL
                if f <= MAXF: r.append([round(float(P[:, 0].mean()), 1), round(float(P[:, 1].mean()), 1), round(f, 1), int(eyes)])
            if r: H[i] = r
        buf.clear()
    for f in it:
        i = round(float((f.pts - first) * v.time_base) * fps)   # frame ordinal also when the stream starts after 0
        if i < a or i % EVERY: continue
        if b is not None and i >= b: break
        buf.append((i, f.to_ndarray(format="rgb24")))
        if len(buf) == 8:
            flush()
            if out: Path(out).with_suffix(".count").write_text(str(i - a0))      # how far it is, for the window
        if i % (EVERY * 250) == 0 and i > a: print(f"  pose {i}, {time.time() - t0:.0f} s", flush=True)
    if buf: flush()
    d = dict(every=EVERY, a=a0, b=b, heads=H, peak_gb=round(torch.cuda.max_memory_reserved() / 2 ** 30, 2))
    if out: tmp = Path(out).with_suffix(".tmp"); tmp.write_text(json.dumps(d)); tmp.replace(out); Path(out).with_suffix(".count").unlink(missing_ok=True)
    return d


def ensure(src, a=0, b=None, gpu=True):
    """heads for [a, b) from a cache in full_run (pose_<source key>[_a_b].json; one covering [a, b) is enough), else, with
    gpu=True, a pass of its own in a separate process so its memory is gone afterwards. gpu=False and no cache: None
    (inside the render the GPU is busy: run the pass before it)."""
    sys.path.insert(0, str(HERE)); import recavsr_util as U
    D = DIR; key = U.source_key(src)
    for p in sorted(D.glob(f"pose_{key}*.json")):
        d = json.loads(p.read_text())
        if d["a"] <= a and (d["b"] is None or (b is not None and b <= d["b"])): break
    else:
        if not gpu: return None
        p = D / (f"pose_{key}.json" if a == 0 and b is None else f"pose_{key}_{a}_{b}.json")
        subprocess.run([sys.executable, "-I", str(HERE / "hybrid_pose.py"), str(src), str(p), "--start", str(a)] + (["--end", str(b)] if b is not None else []), check=True)
        d = json.loads(p.read_text())
    return {int(k): v for k, v in d["heads"].items() if int(k) >= a and (b is None or int(k) < b)}


def merge(idx, F, heads, hi=60):
    """add pose heads with no face-detector face nearby to the dense samples F (in place, two votes each so a track can start
    from them); returns [(frame, x, y, face_px)] of the missed heads from hi px up: the review list"""
    pos = {i: k for k, i in enumerate(idx)}; risky = []
    for i, hs in heads.items():
        k = pos.get(i)
        if k is None: continue
        for x, y, s, _ in hs:
            if any(abs(f[0] - x) < max(12, .6 * max(s, f[2])) and abs(f[1] - y) < max(12, .6 * max(s, f[2])) for f in F[k]): continue
            if s < hi: F[k] = list(F[k]) + [[x, y, s, 999], [x, y, s, 999]]
            else: risky.append((i, x, y, s))
    return risky


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("source"); ap.add_argument("out"); ap.add_argument("--start", type=int, default=0); ap.add_argument("--end", type=int)
    q = ap.parse_args(); t = time.time(); d = run(q.source, q.start, q.end, q.out)
    print(f"pose: {len(d['heads'])} frames with heads, {time.time() - t:.0f} s, peak {d['peak_gb']} GB", flush=True)
