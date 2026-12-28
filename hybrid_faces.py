"""Face-size scan + per-chunk routing for hybrid_recavsr.py. Uses Windows' built-in FaceDetector (winface.ps1), no downloads.

Every shot is cut into pieces of ~PIECE frames; a piece is
  'T' = small face (largest face below `th` source pixels): no diffusion, frames of the --external file or the source instead
  'R' = medium or large face, or no face at all: ReCaVSR
"""
import hashlib, json, os, subprocess, sys, threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
CV = os.environ.get("HYBRID_CV_DIR", str(HERE / ".pydeps"))   # extra folder searched for cv2 (OpenCV), if this Python has none
PIECE = 245                 # 245 + 8 overlap = 253 = 21 + 8k: no wasted engine frames
LOOK, SAME = 12000, 0.70     # frames searched around a shot, thumbnail correlation that counts as the same framing
C, ANGLES = 1152, (0, -35, 35, -70, 70, -110, 110, 180)


class NoDetector(RuntimeError): pass


def _detect(g):
    """faces in the pictures g. The Windows detector fails once in a while: three tries"""
    for k in range(3):
        try: return _detect_once(g)
        except NoDetector as e:
            if k == 2: raise
            print(repr(e), file=sys.stderr)


def _detect_once(g):
    if sys.platform == "darwin":
        if str(HERE / "mac") not in sys.path: sys.path.append(str(HERE / "mac"))
        import macface
        try: return macface.detect(g, ANGLES)
        except (RuntimeError, ImportError) as e: raise NoDetector(repr(e))
    import cv2, numpy as np
    hh, ww = g[0].shape; s = 1000 / max(ww, hh)
    Ms = [cv2.getRotationMatrix2D((ww / 2, hh / 2), a, s) + np.array([[0, 0, C / 2 - ww / 2], [0, 0, C / 2 - hh / 2]]) for a in ANGLES]
    p = subprocess.Popen(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(HERE / "winface.ps1"), str(C), str(C)],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    got = {}; T = [threading.Thread(target=lambda k, f: got.update({k: f.read()}), args=x) for x in ((0, p.stdout), (1, p.stderr))]; [t.start() for t in T]
    try:                                                # one picture after the other: all of them at once would be 1 GB
        for im in g:
            for M in Ms: p.stdin.write(cv2.warpAffine(im, M, (C, C), flags=cv2.INTER_CUBIC).tobytes())
        p.stdin.close()
    except OSError: pass                                # it ended early: the line count below says so
    [t.join() for t in T]
    if p.wait(): raise NoDetector(f"face detector failed: {got[1][-400:]}")
    L = [l.strip()[1:] for l in got[0].decode().split("\n") if l.startswith("F")]
    if len(L) != len(g) * len(ANGLES):
        raise NoDetector(f"face detector returned {len(L)} lines: {got[1][-400:]}")
    out = []
    for i in range(len(g)):
        r = []
        for q, (a, M) in enumerate(zip(ANGLES, Ms)):
            I = cv2.invertAffineTransform(M)
            for z in L[i * len(ANGLES) + q].split(";"):
                if z:
                    x, y, w, h = map(int, z.split(",")); cx, cy = I @ np.array([x + w / 2, y + h / 2, 1])
                    r.append([round(float(cx), 1), round(float(cy), 1), round(h / s, 1), a])
        out.append(r)
    return out


def cache_file(folder, src):
    import recavsr_util as U
    return Path(folder) / f"faces_{hashlib.sha1(U.source_key(src).encode()).hexdigest()[:10]}.json"


def scan_faces(src, scan, cache, on=None):
    """{idx: sampled frames, faces: [[cx, cy, height, angle], ...] per sample, source pixels}; cached. on(frames, faces, number of
    samples in the video): called from a worker thread with every finished batch."""
    cache = Path(cache)
    if cache.exists(): return json.loads(cache.read_text())
    sys.path.append(CV); import av, cv2
    e = [0] + scan["cuts"] + [scan["frames"]]; want = set()
    for a, b in zip(e, e[1:]):
        n = max(3, (b - a) // 60); want |= {int(a + (b - a) * (i + .5) / n) for i in range(n)}
    old = cache.with_suffix(".part"); have = []                    # finished batches of a scan that was broken off, one per line
    if old.exists():
        for l in old.read_text().split("\n"):
            try: have.append(json.loads(l))
            except ValueError: break
    W = sorted(want); have = [x for k, x in enumerate(have) if x["idx"] == W[100 * k:100 * k + 100]]
    while have and [x["idx"] for x in have] != [W[100 * k:100 * k + 100] for k in range(len(have))]: have.pop()
    old.write_text("".join(json.dumps(x) + "\n" for x in have)); idx, faces, th = ([z for x in have for z in x[k]] for k in ("idx", "faces", "thumb"))
    if on and idx: on(list(idx), list(faces), len(W))
    c = av.open(str(src)); v = c.streams.video[0]; v.thread_type = "AUTO"; buf, fut, at, i = [], [], [], -1; first = idx[-1] + 1 if idx else 0

    def collect(keep):
        """results in order, also into the file; no more than `keep` batches wait, so that a long video doesn't fill the memory"""
        while len(fut) > keep or (fut and fut[0][0].done()):
            z, ix, t = fut.pop(0); r = z.result(); idx.extend(ix); faces.extend(r); th.extend(t)
            with open(old, "a") as f: f.write(json.dumps(dict(idx=ix, faces=r, thumb=t)) + "\n")
    if len(idx) == len(W): go, it = None, ()                       # only the last file wasn't written yet
    elif first > 2000:
        import deinterlace; pts = sorted(p.pts for p in deinterlace.shown(c, v)); go = pts[first]; i = first - 1
        it = deinterlace.frames_at(c, v, pts[first - 30], go)
    else: go, it = None, c.decode(v)
    with ThreadPoolExecutor(5) as ex:
        def submit():
            ix = list(at); z = ex.submit(_detect, list(buf))
            fut.append((z, ix, [cv2.resize(g, (32, 18), interpolation=cv2.INTER_AREA).ravel().tolist() for g in buf])); buf.clear()
            at.clear()
            if on: z.add_done_callback(lambda z: z.exception() or on(ix, z.result(), len(want)))
            collect(8)
        for f in it:
            if go is not None and (f.pts is None or f.pts < go): continue
            i += 1
            if i in want and i >= first:
                at.append(i); buf.append(f.reformat(format="gray").to_ndarray())
                if len(buf) == 100: submit()
        if buf: submit()
        collect(0)
    d = dict(w=v.width, h=v.height, edges=e, idx=idx, faces=faces, thumb=th); half = cache.with_suffix(".new")
    half.write_text(json.dumps(d)); os.replace(half, cache); c.close(); old.unlink(missing_ok=True); return d


def pieces(edges, d, th):
    """[(a, b, kind)] covering every shot; kinds smoothed inside a shot."""
    import numpy as np
    TH = np.array(d["thumb"], np.float32); TH -= TH.mean(1, keepdims=True); TH /= np.linalg.norm(TH, axis=1, keepdims=True) + 1e-6
    idx = np.array(d["idx"]); big = np.array([max((f[2] for f in F), default=0) for F in d["faces"]]); out = []
    for a, b in zip(edges, edges[1:]):
        cs = list(range(a, b, PIECE)) + [b]
        if len(cs) > 2 and cs[-1] - cs[-2] < 96: del cs[-2]
        R = []
        for p, q in zip(cs, cs[1:]):
            z = big[(idx >= max(a, p - 30)) & (idx < min(b, q + 30))]; f = z[z > 0]
            need = 2 if len(z) >= 4 else 1                  # a single hit in a longer piece is usually a false alarm
            R.append("?" if len(f) < need else "T" if np.median(f) < th else "R")
        for i, r in enumerate(R):                           # no face found: same camera framing as a known small-face view nearby?
            if r == "?":
                m = np.flatnonzero((idx >= cs[i]) & (idx < cs[i + 1])); near = np.abs(idx - cs[i]) < LOOK
                t, g = np.flatnonzero(near & (big > 0) & (big < th)), np.flatnonzero(near & (big >= th))
                if len(m) and len(t):
                    ct = np.sort(TH[m] @ TH[t].T, 1)[:, -min(3, len(t)):].mean(1)
                    cg = np.sort(TH[m] @ TH[g].T, 1)[:, -min(3, len(g)):].mean(1) if len(g) else np.zeros(len(m))
                    own = t[(idx[t] >= a) & (idx[t] < b)]   # small faces elsewhere in this very shot: a looser match is enough
                    if np.median(ct) > SAME and np.median(ct - cg) > -.05: R[i] = "T"
                    elif len(own) >= 2 and "R" not in R and np.median((TH[m] @ TH[own].T).max(1)) > .4: R[i] = "T"
        K = [r for r in R]
        for i, r in enumerate(K):                           # missed detections follow the neighbouring piece
            if r == "?":
                nb = [K[j] for j in (i - 1, i + 1) if 0 <= j < len(K) and K[j] != "?"]
                R[i] = "T" if nb and all(x == "T" for x in nb) else "R"
        for i in range(1, len(R) - 1):
            if R[i - 1] == R[i + 1] != R[i]: R[i] = R[i - 1]
        out += [(p, q, r) for p, q, r in zip(cs, cs[1:], R)]
    return out
