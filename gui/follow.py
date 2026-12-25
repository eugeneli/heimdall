"""Follows a drawn box through a shot, and finds the faces of one frame to click on. CPU only; lives as long as the fix tool is open.

  python -I -X utf8 gui/follow.py VIDEO INDEX.npy
  in:  {"cmd":"faces","id":..,"frame":f}                                  out: faces {id, frame, faces: [[cx, cy, size], ..]}
       {"cmd":"follow","id":..,"lo":a,"hi":b,"keys":{frame:[cx,cy,w,h]}}  out: path {id, path: [[cx, cy, w, h], ..], lost: frame | null}
Pixels are the stored picture's. Between two boxes placed by the user the path is bent so that it meets both.
"""
import json, os, sys, threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]; sys.dont_write_bytecode = True; sys.path.insert(0, str(ROOT))
OUT = os.fdopen(os.dup(1), "w", encoding="utf8", buffering=1); os.dup2(2, 1); sys.stdout = sys.stderr
IN = os.fdopen(os.dup(0), "r", encoding="utf8"); _nul = os.open(os.devnull, os.O_RDONLY); os.dup2(_nul, 0)
import av, numpy as np
import hybrid_faces as HF, hybrid_facefix as FX
if HF.CV not in sys.path: sys.path.append(HF.CV)
import cv2
WIDTH = 480                                          # the pictures used for following


def send(event, **kw): OUT.write(json.dumps(dict(event=event, **kw)) + "\n"); OUT.flush()


def frames(src, pts, a, b):
    with av.open(src) as c:
        v = c.streams.video[0]; v.thread_type = "AUTO"
        for f in FX.U.deinterlace.frames_at(c, v, int(pts[max(0, a - 30)]), int(pts[a])):
            if f.pts is None: continue
            i = int(np.searchsorted(pts, f.pts))
            if i >= b: return
            if i >= a: yield i, f


def step(p, q, box):
    """the box of picture p in picture q; None: lost. Points in its middle vote for the movement and the change of size"""
    x, y, w, h = box; H, W = p.shape; m = np.zeros_like(p); cv2.ellipse(m, (int(x), int(y)), (max(2, int(.38 * w)), max(2, int(.38 * h))), 0, 0, 360, 255, -1)
    P = cv2.goodFeaturesToTrack(p, 60, .01, 3, mask=m) if m.any() else None
    if P is not None and len(P) >= 5:
        k = dict(winSize=(15, 15), maxLevel=3); A, s, _ = cv2.calcOpticalFlowPyrLK(p, q, P, None, **k); B, t, _ = cv2.calcOpticalFlowPyrLK(q, p, A, None, **k)
        P, A, B = (z.reshape(-1, 2) for z in (P, A, B)); ok = (s.ravel() > 0) & (t.ravel() > 0) & (np.abs(B - P).max(1) < 1); a, b = P[ok], A[ok]
        if len(a) >= 5:
            d = np.median(b - a, 0); near = np.hypot(*(b - a - d).T) < 3 + .05 * max(w, h); a, b = a[near], b[near]
            if len(a) >= 4:
                i, j = np.triu_indices(len(a), 1); u, v = np.hypot(*(a[i] - a[j]).T), np.hypot(*(b[i] - b[j]).T); g = u > .15 * min(w, h)
                z = float(np.clip(np.median(v[g] / u[g]), .97, 1.03)) if g.sum() > 5 else 1.0; c = np.array([x, y]) + d + (z - 1) * (np.array([x, y]) - a.mean(0))
                return None if not (-.3 * w < c[0] < W + .3 * w and -.3 * h < c[1] < H + .3 * h) else (float(c[0]), float(c[1]), w * z, h * z)
    r = [max(3, int(.4 * w)), max(3, int(.4 * h))]; R = [n + max(6, n // 2) for n in r]; cx, cy = round(x), round(y)      # flat: look for the same patch nearby
    if not (0 <= cx < W and 0 <= cy < H): return None
    E = lambda g, n: cv2.copyMakeBorder(g, R[1], R[1], R[0], R[0], cv2.BORDER_REPLICATE)[cy + R[1] - n[1]:cy + R[1] + n[1] + 1, cx + R[0] - n[0]:cx + R[0] + n[0] + 1]
    t = E(p, r)
    if t.std() < 1: return box                       # nothing to see in it: it stays
    s = cv2.matchTemplate(E(q, R), t, cv2.TM_CCOEFF_NORMED); k = np.unravel_index(int(np.argmax(s)), s.shape)
    return (x + float(k[1]) - (R[0] - r[0]), y + float(k[0]) - (R[1] - r[1]), w, h) if s[k] > .5 else None


def follow(G, lo, hi, keys):
    path, gone = {}, []

    def walk(a, b, note=True):
        """from the user's box at a on to frame b (or back to it)"""
        d = 1 if b > a else -1; L = {a: tuple(keys[a])}; lost = False
        for i in range(a + d, b + d, d) if b != a else ():
            n = None if lost else step(G[i - d], G[i], L[i - d])
            if n is None:
                if not lost and note: gone.append((abs(i - a), i))
                lost = True; n = L[i - d]
            L[i] = n
        return L
    K = sorted(keys)
    for a, b in zip(K, K[1:]):
        L = walk(a, b, False); e = np.array(keys[b]) - np.array(L[b])            # corrected by hand at b: spread what it was off by
        for i in range(a, b + 1): path[i] = np.array(L[i]) + e * (i - a) / (b - a)
    path.update(walk(K[0], lo)); path.update(walk(K[-1], hi - 1)); P = np.array([path[i] for i in range(lo, hi)], float)
    if len(P) > 4: Q = P.copy(); Q[1:-1] = (P[:-2] + 2 * P[1:-1] + P[2:]) / 4; P = Q
    return P, min(gone)[1] if gone else None


def main(src, index):
    pts = np.load(index, mmap_mode="r"); have, G, size = None, {}, (1, 1); Q, cv = [], threading.Condition()

    def listen():
        for l in IN:
            with cv: m = json.loads(l); Q[:] = [x for x in Q if x["cmd"] != m["cmd"]] + [m]; cv.notify()      # only the newest of each kind counts
        os._exit(0)
    threading.Thread(target=listen, daemon=True).start(); send("ready")
    while True:
        with cv:
            while not Q: cv.wait()
            m = next((x for x in Q if x["cmd"] == "follow"), Q[0]); Q.remove(m)
        try:
            if m["cmd"] == "faces":
                i, f = next(frames(src, pts, m["frame"], m["frame"] + 1)); g = f.reformat(format="gray").to_ndarray()
                send("faces", id=m["id"], frame=m["frame"], faces=[x[:3] for x in FX.cluster(HF._detect([g])[0]) if x[3] >= 2])
            else:
                lo, hi = m["lo"], m["hi"]
                if have is None or not have[0] <= lo < hi <= have[1]:
                    G.clear(); have = None
                    for i, f in frames(src, pts, lo, hi):
                        k = min(1, WIDTH / f.width, (4e8 / ((hi - lo) * f.width * f.height)) ** .5); size = (f.width, f.height); G[i] = f.reformat(width=round(f.width * k / 2) * 2, height=round(f.height * k / 2) * 2, format="gray", interpolation="AREA").to_ndarray()
                    if len(G) != hi - lo: raise RuntimeError("frames are missing")
                    have = (lo, hi)
                g = G[lo]; s = np.array([g.shape[1] / size[0], g.shape[0] / size[1]] * 2); P, lost = follow(G, lo, hi, {int(k): np.array(v) * s for k, v in m["keys"].items()})
                send("path", id=m["id"], path=np.round(P / s, 2).tolist(), lost=lost)
        except Exception as e:
            import traceback; traceback.print_exc(); sys.stderr.flush(); send("failed", id=m["id"], cmd=m["cmd"], text=str(e))


if __name__ == "__main__": main(sys.argv[1], sys.argv[2])
