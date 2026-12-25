"""Second pass of the hybrid upscaler: fades faces of another upscale (or the source) into a finished file wherever a face is small.

  python -I -X utf8 hybrid_facefix.py SOURCE RENDERED OUTPUT [--external FILE] [--plan plan.json] [--start A --frames N]

hybrid_recavsr.py decides per ~8 s piece; a zoom, a pan or a second person can still leave a small face on the diffusion
model. Here faces are detected every STEP frames, tracked, and blended frame by frame: all external up to LO source pixels,
nothing from HI up, a soft ellipse around the face in between. Only the GOPs that contain such a face are re-encoded,
the rest is copied bit for bit. --plan: pieces that are whole external frames already are skipped.
"""
import argparse, hashlib, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace as NS

HERE = Path(__file__).resolve().parent; sys.dont_write_bytecode = True; sys.path.insert(0, str(HERE))
import recavsr_util as U, hybrid_faces as HF, hybrid_pose as HP
import numpy as np
STEP, LO, HI, TW = 4, 52, 60, 288          # below LO source px ReCaVSR redraws faces (judged on 771 faces), from HI on it beats the external upscale
SCAN_THREADS = None      # face-detector processes per scan; None = cpu_count // 3
say = U.say


def scan_dense(src, total, skip, a, b, work, reuse=None, pose=True):
    """detections every STEP frames (skip[i]: already external) plus the pose heads the face detector missed (hybrid_pose;
    pose=False: from its cache only, never on the GPU), and small grey frames for the tracker; cached."""
    idx, F, th = _scan_dense(src, total, skip, a, b, work, reuse)
    if pose is None: return idx, F, th
    H = HP.ensure(src, a, b, gpu=pose)
    if H is None: say(f"  no pose pass for [{a}, {b}): faces from the face detector only"); return idx, F, th
    F = [list(f) for f in F]; risky = HP.merge(idx, F, H, HI)
    (work / f"risky_{a}_{b}.json").write_text(json.dumps(risky))
    if risky: say(f"  {len(risky)} pose heads of {HI}+ px with no face found in [{a}, {b}): risky_{a}_{b}.json (review)")
    return idx, F, th


def _scan_dense(src, total, skip, a, b, work, reuse=None):
    J, T = work / f"dense_{a}_{b}.json", work / f"dense_{a}_{b}.npy"
    if J.exists() and T.exists(): d = json.loads(J.read_text()); return d["idx"], d["faces"], np.load(T, mmap_mode="r")
    known = {}
    if reuse: d = json.loads(Path(reuse[0]).read_text()); o = reuse[1]; known = {i: f for i, f in zip(d["idx"], d["faces"]) if not o[i]}      # another run's detections
    sys.path.append(HF.CV); import av, cv2
    c = av.open(src); v = c.streams.video[0]; v.thread_type = "AUTO"; fps = float(U.snap_fps(v))
    idx, th, buf, fut = [], [], [], []; t1 = time.time(); one = a if -(-a // STEP) * STEP >= b else None      # so few frames that none would be looked at: the first one is
    t0 = U.first_pts(src)
    it = U.deinterlace.frames_at(c, v, round(max(0, a - 30) / fps / v.time_base) + t0, int((a + .49) / fps / v.time_base) + t0) if a else c.decode(v)
    with ThreadPoolExecutor(SCAN_THREADS or max(2, os.cpu_count() // 3)) as ex:
        for f in it:
            i = round(float((f.pts - t0) * v.time_base) * fps)     # frame ordinal also when the stream starts after 0
            if i < a: continue
            if i >= b: break
            if i % STEP and i != one: continue
            g = f.reformat(format="gray").to_ndarray(); idx.append(i); th.append(cv2.resize(g, (TW, round(TW * f.height / f.width)), interpolation=cv2.INTER_AREA))
            if not skip[i] and i not in known:
                buf.append((len(idx) - 1, g))
                if len(buf) == 40: fut.append(([x[0] for x in buf], ex.submit(HF._detect, [x[1] for x in buf]))); buf = []
                while sum(not z.done() for _, z in fut) > 24: time.sleep(.05)
            if len(idx) % 2500 == 0: say(f"  faces {i}/{b}, {U.hms(time.time() - t1)}")
        if buf: fut.append(([x[0] for x in buf], ex.submit(HF._detect, [x[1] for x in buf])))
        F = [known.get(i, []) for i in idx]
        for ks, z in fut:
            for k, r in zip(ks, z.result()): F[k] = r
    th = np.stack(th); U.save_npy(T, th); J.write_text(json.dumps(dict(idx=idx, faces=F))); return idx, F, th


def cluster(F):
    """the 8 rotated passes -> one [cx, cy, size, votes, tilt] per face; tilt = circular mean of the rotations that found it
    (degrees, None for pose heads)"""
    out = []
    for f in sorted(F, key=lambda f: -f[2]):
        for g in out:
            if np.hypot(f[0] - g[0][0], f[1] - g[0][1]) < .5 * g[0][2]: g.append(f); break
        else: out.append([f])
    def tilt(g):
        r = [np.radians(x[3]) for x in g if x[3] != 999]
        return None if not r else float(np.degrees(np.arctan2(np.mean(np.sin(r)), np.mean(np.cos(r)))))
    return [[*np.median([x[:3] for x in g], 0).tolist(), len(g), tilt(g)] for g in out]


def tilted(idx, faces, tracks, lo=None, hi=210, deg=35, wh=None):
    """face tracks of lo (None: HI)..hi px whose median tilt is >= deg: the shots where ReCaVSR scribbles lids, brows and mouths, for
    review (the tilt is not used for blending). [(first frame, last frame, median px, median tilt, crop, path)]; crop = source
    x,y,w,h around the head over the whole track (x, y multiples of 8), path = [[frame, x, y, px], ...] per sample: for
    hybrid_upright.py"""
    D, out = [cluster(F) for F in faces], []; lo = HI if lo is None else lo
    for k0, P, *_ in tracks:
        A, Z = [], []
        for j, (x, y, s) in enumerate(P):
            m = [f[4] for f in D[k0 + j] if f[4] is not None and np.hypot(f[0] - x, f[1] - y) < .5 * s]
            if m: A.append(m[0]); Z.append(any(f[3] == 0 and np.hypot(f[0] - x, f[1] - y) < .5 * s for f in faces[k0 + j]))
        size = float(np.median(P[:, 2]))
        if len(A) >= 3 and lo <= size <= hi and np.median(np.abs(A)) >= deg:
            m = 1.0 * P[:, 2]; x0, y0 = max(0, int(np.min(P[:, 0] - m)) // 8 * 8), max(0, int(np.min(P[:, 1] - m)) // 8 * 8)
            x1, y1 = int(np.max(P[:, 0] + m)) + 1, int(np.max(P[:, 1] + m)) + 1
            if wh: x1, y1 = min(x1, wh[0]), min(y1, wh[1])
            path = [[int(idx[k0 + j]), round(float(x), 1), round(float(y), 1), round(float(z), 1)] for j, (x, y, z) in enumerate(P)]
            out.append((int(idx[k0]), int(idx[k0 + len(P) - 1]), round(size), round(float(np.median(np.abs(A)))), [x0, y0, x1 - x0, y1 - y0], path,
                        round(float(np.median(A))),          # signed: the detector found the face with the frame turned by this
                        round(float(np.mean(Z)), 2)))        # share of samples where the unturned pass found it too (mild tilt)
    return out


def track(idx, faces, th, edges, w):
    """list of (k0, xyz array): one centre/size per sample from sample k0 on"""
    HF.CV in sys.path or sys.path.append(HF.CV); import cv2       # also when the scan came from cache
    s = th.shape[2] / w; idx = np.array(idx); D = [cluster(F) for F in faces]; out = []

    def step(k, ref, tpl0, tpl, x, y, h):                       # follow a face into sample k
        g = th[k]; r = max(4, int(h * s * .5)); R = r + max(4, int(h * s * .5)); cx, cy = round(x * s), round(y * s)
        G = cv2.copyMakeBorder(np.asarray(g), R, R, R, R, cv2.BORDER_REPLICATE); cx += R; cy += R
        if not (R <= cx < G.shape[1] - R and R <= cy < G.shape[0] - R): return None
        m = cv2.matchTemplate(G[cy - R:cy + R + 1, cx - R:cx + R + 1], tpl, cv2.TM_CCOEFF_NORMED); q = np.unravel_index(m.argmax(), m.shape)
        px, py = cx - R + q[1] + r, cy - R + q[0] + r; new = G[py - r:py + r + 1, px - r:px + r + 1]
        if m.max() < .6 or float(cv2.matchTemplate(new, tpl0, cv2.TM_CCOEFF_NORMED).max()) < .3: return None
        return (px - R) / s, (py - R) / s, new

    def patch(k, x, y, h):
        r = max(4, int(h * s * .5)); G = cv2.copyMakeBorder(np.asarray(th[k]), 2 * r, 2 * r, 2 * r, 2 * r, cv2.BORDER_REPLICATE)
        cx, cy = min(max(round(x * s), 0), th.shape[2] - 1) + 2 * r, min(max(round(y * s), 0), th.shape[1] - 1) + 2 * r
        return G[cy - r:cy + r + 1, cx - r:cx + r + 1]

    for a, b in zip(edges, edges[1:]):
        k0, k1 = np.searchsorted(idx, a), np.searchsorted(idx, b); T = []
        for k in range(k0, k1):
            free = [t for t in T if k - max(t) <= 12]
            for f in sorted(D[k], key=lambda f: -f[3]):
                best = None
                for t in free:
                    g = t[max(t)]; d = np.hypot(f[0] - g[0], f[1] - g[1]) / max(f[2], g[2])
                    if d < .6 + .04 * (k - max(t)) and max(f[2], g[2]) / min(f[2], g[2]) < 1.8 and (best is None or d < best[0]): best = (d, t)
                if best: best[1][k] = f; free = [t for t in free if t is not best[1]]
                else: T.append({k: f})
        T = [t for t in T if sum(f[3] for f in t.values()) >= 2]
        Q = []
        for t in T:
            ks = sorted(t); z = np.array([t[k][:3] for k in ks]); L = []
            sz = [float(np.median(z[max(0, i - 2):i + 3, 2])) for i in range(len(ks))]
            P = {k: (z[i][0], z[i][1], sz[i]) for i, k in enumerate(ks)}
            for i in range(len(ks) - 1):                       # gaps: straight line
                for k in range(ks[i] + 1, ks[i + 1]): q = (k - ks[i]) / (ks[i + 1] - ks[i]); P[k] = tuple((1 - q) * np.array(P[ks[i]]) + q * np.array(P[ks[i + 1]]))
            for k, d in ((ks[0], -1), (ks[-1], 1)):             # ends: follow the picture up to 5 s
                x, y, h = P[k]; tpl0 = tpl = patch(k, x, y, h)
                for _ in range(150 // STEP):
                    k += d
                    if not k0 <= k < k1: break
                    q = step(k, None, tpl0, tpl, x, y, h)
                    if q is None: break
                    x, y, tpl = q; P[k] = (x, y, h)
            Q.append((P, {k: P[k] for k in range(min(t), max(t) + 1)}))          # (followed, really detected) span
        for P, N in Q:                                          # nose, mouth or glasses taken for a face inside a bigger one
            inside = {k for k in P if any(k in O and O[k][2] > 1.6 * P[k][2] and np.hypot(O[k][0] - P[k][0], O[k][1] - P[k][1]) < .6 * O[k][2] for _, O in Q)}
            if len(inside & N.keys()) >= .25 * len(N): continue
            ks = list(N)                                       # the followed ends stop where a bigger detected face covers them
            for d in (-1, 1):
                k = (ks[0] if d < 0 else ks[-1]) + d
                while k in P and k not in inside: ks = [k] + ks if d < 0 else ks + [k]; k += d
            out.append((int(ks[0]), np.array([P[k] for k in ks]), int(k0), int(k1)))
    return out


def weights(tracks, idx, n0, n1, skip, edges, swap=()):
    """per frame: [(x, y, size, weight)]"""
    from scipy.ndimage import gaussian_filter1d as G
    W = {}; idx = np.array(idx); E = np.array(edges)
    for k0, P, s0, s1, *hand in tracks:
        f = idx[k0:k0 + len(P)]; a = E[np.searchsorted(E, f[0], "right") - 1]; b = E[np.searchsorted(E, f[-1], "right")]
        at0, at1 = k0 == s0, k0 + len(P) == s1                  # touches the cut: full strength there, otherwise fade 8 frames
        g = np.arange(a if at0 else f[0], b if at1 else f[-1] + 1); X = np.stack([np.interp(g, f, P[:, j]) for j in range(3)], 1)
        if len(g) > 8: X = G(X, 3, axis=0, mode="nearest")
        w = np.clip((HI - X[:, 2]) / (HI - LO), 0, 1) if not hand else np.ones(len(X)); w = G(w, 4, mode="nearest") if len(g) > 8 else w
        for p, q in swap: w = np.maximum(w, np.where((g >= p) & (g < q), 1, np.clip(1 - np.maximum(p - g, g - q + 1) / 8, 0, 1)))          # (tracks never cross a cut)
        if not at0: w = w * np.clip((g - g[0] + 1) / 8, 0, 1)
        if not at1: w = w * np.clip((g[-1] - g + 1) / 8, 0, 1)
        for i, x, q in zip(g, X, w):
            if q > .02 and n0 <= i < n1 and not skip[i]: W.setdefault(int(i), []).append((*map(float, x), float(q)))
    return W


def patched(patches, i, y, cuts, fps, st={}):
    """frame i of the old file -> newly upscaled clip (--patches), crossfaded where it starts / ends inside a shot"""
    import av
    for p, q, q2, f in patches:
        if p <= i < q2:
            if st.get("f") != f or st["n"] > i:
                c = av.open(f); v = c.streams.video[0]; v.thread_type = "AUTO"; st.update(f=f, n=p, it=c.decode(v), c=c)
            while st["n"] <= i: z = next(st["it"]); st["n"] += 1
            w = 1. if p in cuts else min(1., max(0., (i - p - 7) / 16))
            if i >= q: w = min(w, 1 - min(1., max(0., (i - q - 7) / 16)))
            z = z.to_ndarray(); return z if w == 1 else (y + w * (z.astype(np.float32) - y) + .5).astype(np.uint16)
    return None


def segment_weights(src, total, skip, a, b, cuts, w, work, pose=False):
    """face weights of frames [a, b) (a and b at cuts): the same scan, tracks and weights as this pass over the whole movie"""
    E = [a] + [c for c in cuts if a < c < b] + [b]; idx, faces, th = scan_dense(src, total, skip, a, b, work, pose=pose)
    import av                                                   # faces are found on the stored frame; w is the display width
    with av.open(src) as c: wc = c.streams.video[0].width       # (they differ on non-square-pixel sources, e.g. DVDs)
    tr = track(idx, faces, th, E, wc); tl = tilted(idx, faces, tr, wh=(wc, 10 ** 6))
    if wc != w: tl = [(f0, f1, z, t, [c[0] * w / wc, c[1], c[2] * w / wc, c[3]], [[i, x * w / wc, y, q] for i, x, y, q in pa], *r) for f0, f1, z, t, c, pa, *r in tl]
    (work / f"tilted_{a}_{b}.json").write_text(json.dumps(tl))
    W = weights(tr, idx, a, b, skip, E)
    if wc != w: W = {i: [(x * w / wc, y, z, q) for x, y, z, q in v] for i, v in W.items()}    # x to display pixels
    return W


class Mixer:
    """This pass inside the main render: blends the face into frame i's I420 10-bit planes (GPU, in place) before its
    one and only encode. W: {frame: [(x, y, size, weight)]}; lr(i): the deblocked source frame (h, w, 3) uint8."""

    def __init__(self, torch, F, dev, Fixer, wh, size, W, external=None, span=False):
        self.torch, self.F, self.dev, self.W, self.external, self.n = torch, F, dev, W, external, 0
        ow, oh = size; self.hw = (oh, ow); self.px = oh / wh[1]
        self.rt = NS(torch=torch, F=F, device=dev, lw=torch.tensor([.2126, .7152, .0722], device=dev))      # BT.709, as above
        self.fix = Fixer(self.rt, wh[1], (oh, ow), 0)
        self.yy, self.xx = torch.meshgrid(torch.arange(oh, device=dev) + .5, torch.arange(ow, device=dev) + .5, indexing="ij")
        self.sp = None
        if span: import hybrid_span; self.sp = hybrid_span.Span(torch, dev, (oh, ow))
        ks = sorted(W); self.runs = []                          # the external file is read only around the faces: runs with gaps < 250
        for k in ks:
            if self.runs and k - self.runs[-1][1] < 250: self.runs[-1][1] = k
            else: self.runs.append([k, k])
        self.ext = self.last = None

    def _external(self, i):
        import fast_recavsr as R
        if self.last != i - 1: self.fix.hold = None               # another face, maybe in another shot
        self.last = i
        if self.ext is None or not (self.ext[1] <= i <= self.ext[2]):
            r = next(r for r in self.runs if r[0] <= i <= r[1]); self.fix.hold = None
            self.ext = [R.Reader(self.external, i, r[1] + 1 - i, (self.hw[1], self.hw[0]), self.torch), i, r[1]]
        while self.ext[1] < i: self.ext[0].get(); self.ext[1] += 1
        self.ext[1] += 1; return self.ext[0].get()

    def span(self, S, fs, margin=48):
        """SPAN only on the source around the faces (the rest: bicubic, never inside a face mask). Same frame as
        hybrid_span.Span inside the masks: the margin covers SPAN's reach and the tone blur."""
        torch, F, sp = self.torch, self.F, self.sp; h, w = S.shape[:2]
        x = S.to(self.dev).permute(2, 0, 1)[None].float() / 255
        box = lambda f: [max(0, int(f[0] - f[2]) - margin), min(w, int(f[0] + f[2]) + margin + 1),
                         max(0, int(f[1] - f[2]) - margin), min(h, int(f[1] + f[2]) + margin + 1)]
        boxes = [box(f) for f in fs]
        # one SPAN call per group of overlapping boxes
        merged = True
        while merged and len(boxes) > 1:
            merged = False
            for a_ in range(len(boxes)):
                for b_ in range(a_ + 1, len(boxes)):
                    p, q = boxes[a_], boxes[b_]
                    if p[0] < q[1] and q[0] < p[1] and p[2] < q[3] and q[2] < p[3]:
                        boxes[a_] = [min(p[0], q[0]), max(p[1], q[1]), min(p[2], q[2]), max(p[3], q[3])]; del boxes[b_]; merged = True; break
                if merged: break
        full = None
        for x0, x1, y0, y1 in boxes:
            y = sp.m(x[..., y0:y1, x0:x1]).clamp(0, 1).float(); k = y.shape[-1] // (x1 - x0)
            if full is None: full = F.interpolate(x, size=(h * k, w * k), mode="bicubic").clamp(0, 1)
            full[..., y0 * k:y1 * k, x0 * k:x1 * k] = y
        if tuple(full.shape[-2:]) != tuple(sp.size): full = F.interpolate(full, size=sp.size, mode="bicubic", antialias=True).clamp(0, 1)
        assert bool(torch.isfinite(full).all()), "SPAN produced NaN"
        return full[0] * 2 - 1

    def _face(self, i, S, fs):              # the replacement frame x (3,H,W) in 0..1 and the blend mask m (H,W)
        torch, F, dev, (oh, ow) = self.torch, self.F, self.dev, self.hw
        x = F.interpolate(S.to(dev).permute(2, 0, 1)[None].float(), size=(oh, ow), mode="bicubic").clamp(0, 255)[0] / 127.5 - 1
        if self.external: x = self.fix.external(self._external(i).to(dev).permute(2, 0, 1).float() / 127.5 - 1, x)
        if self.sp: x = self.fix.tone(self.span(S, fs), x, 1.)
        x = x.clamp(-1, 1) / 2 + .5; m = torch.zeros((oh, ow), device=dev); px = self.px
        for cx, cy, h, q in fs:
            d = torch.sqrt(((self.xx - cx * px) ** 2 + (self.yy - cy * px) ** 2)) / (h * px)
            t = ((1.0 - d) / .35).clamp(0, 1); m = torch.maximum(m, q * t * t * (3 - 2 * t))
        return x, m


    def __call__(self, i, S, plane):
        fs = self.W.get(i)
        if not fs: return
        torch, F, dev, (oh, ow), M = self.torch, self.F, self.dev, self.hw, (876., 896.)
        x, m = self._face(i, S, fs)
        I = plane.to(torch.int32).float()
        Y = (x * self.rt.lw.view(3, 1, 1)).sum(0); B = torch.stack([(x[2] - Y) / 1.8556, (x[0] - Y) / 1.5748]); B = F.avg_pool2d(B[None], 2)[0]; mc = F.avg_pool2d(m[None, None], 2)[0, 0]
        I[:oh] += m * (64 + M[0] * Y - I[:oh]); C = I[oh:].reshape(2, oh // 2, ow // 2); C += mc * (512 + M[1] * B - C)
        plane.copy_(I.add_(.5).clamp_(0, 1023).to(torch.int32)); self.n += 1


def signature(a, W, s, e, patches):
    ff = [a.face_file, [U.source_key(x.rsplit("@", 1)[0]) for x in a.face_file.split(";")], a.face_r] if a.face_file else []
    return hashlib.sha1(json.dumps([a.crf, a.preset, [W.get(i) for i in range(s, e)], [(*p, U.source_key(p[3])) for p in patches if p[0] < e and p[2] > s]] + (["span"] if a.span else []) + ff).encode()).hexdigest()


class FaceFile:
    """--face-file CLIP@START[;CLIP@START...]: frame i of the movie = frame i - START of CLIP (already at output size), e.g.
    another upscaler's. Each clip is opened when first needed and read forward only. Where two clips overlap (chunks of one
    moving head), the frame crossfades linearly from the earlier clip to the later one."""

    def __init__(self, spec):
        self.clips = []
        for x in spec.split(";"):
            path, st = x.rsplit("@", 1); self.clips.append([path, int(st), U.packets(path), None, -1, None])

    def _read(self, c, i):
        import av
        path, st, n, it, k0, z = c; k = i - st
        if it is None or k < k0:
            ct = av.open(path); v = ct.streams.video[0]; v.thread_type = "AUTO"; it, k0, z = ct.decode(v), -1, None
        while k0 < k: z = next(it); k0 += 1
        c[3:] = [it, k0, z]; return z.to_ndarray(format="rgb24")

    def get(self, i):
        C = sorted((c for c in self.clips if c[1] <= i < c[1] + c[2]), key=lambda c: c[1])
        if not C: return None
        if len(C) == 1: return self._read(C[0], i)
        e, l = C[0], C[-1]; w = min(1.0, max(0.0, (i - l[1] + .5) / max(1, e[1] + e[2] - l[1])))
        return (self._read(e, i) * (1 - w) + self._read(l, i) * w + .5).astype(np.uint8)


def blend(a, W, runs, parts, wh, size, fps, patches=(), cuts=()):
    import av, torch, torch.nn.functional as F
    import fast_recavsr as R, hybrid_recavsr as H
    dev = torch.device("cuda"); ow, oh = size; px = oh / wh[1]
    rt = NS(torch=torch, F=F, device=dev, lw=torch.tensor([.2126, .7152, .0722], device=dev))
    yy, xx = torch.meshgrid(torch.arange(oh, device=dev) + .5, torch.arange(ow, device=dev) + .5, indexing="ij"); M = 876., 896.
    H.Reader.deblock = True; done = 0; t0 = time.time(); tot = sum(e - s for s, e in runs)
    if a.span: import hybrid_span; sp = hybrid_span.Span(torch, dev, (oh, ow))
    r0, r1 = (float(v) for v in a.face_r.split(","))
    ffile = FaceFile(a.face_file) if a.face_file else None
    with torch.inference_mode():
        for (s, e), out in zip(runs, parts):
            sig = signature(a, W, s, e, patches); ok = out.with_suffix(".sig")
            if out.exists() and ok.exists() and ok.read_text() == sig and U.packets(out) == e - s: done += e - s; t0 = time.time(); tot -= done; done = 0; continue   # resume
            fix = H.Fixer(rt, wh[1], (oh, ow), 0); src = H.Reader(a.source, s, e - s, wh, torch); ext = R.Reader(a.external, s, e - s, size, torch) if a.external else None
            c = av.open(a.rendered); v = c.streams.video[0]; v.thread_type = "AUTO"; c.seek(round(Fraction(s) / fps / v.time_base), stream=v)
            o = av.open(str(out), "w"); st = o.add_stream("libx264", rate=fps); st.width, st.height, st.pix_fmt = ow, oh, "yuv420p10le"
            st.options = {"crf": str(a.crf), "preset": a.preset, "x264-params": "bframes=0:colorprim=bt709:transfer=bt709:colormatrix=bt709"}
            cc = st.codec_context; cc.colorspace = cc.color_primaries = cc.color_trc = cc.color_range = 1; n = 0
            for f in c.decode(v):
                i = round((f.pts - (v.start_time or 0)) * v.time_base * fps)
                if i < s: continue
                if i >= e: break
                assert i == s + n; S = src.get(); Z = ext.get() if ext else None; fs = W.get(i); cr, cs = f.color_range, f.colorspace
                y0 = f.to_ndarray() if fs or patches else None; y = patched(patches, i, y0, cuts, fps) if patches else None
                if y is not None: f = av.VideoFrame.from_ndarray(y, format="yuv420p10le"); f.color_range, f.colorspace = cr, cs; f.pts = None
                else: y = y0
                if fs:
                    I = torch.from_numpy(y.astype(np.int32)).to(dev).float()
                    x = F.interpolate(S.to(dev).permute(2, 0, 1)[None].float(), size=(oh, ow), mode="bicubic").clamp(0, 255)[0] / 127.5 - 1
                    if ext: x = fix.external(Z.to(dev).permute(2, 0, 1).float() / 127.5 - 1, x)
                    zf = ffile.get(i) if ffile else None
                    if zf is not None: x = fix.tone(torch.from_numpy(zf).to(dev).permute(2, 0, 1).float() / 127.5 - 1, x, 1.)
                    elif a.span: x = fix.tone(sp(S), x, 1.)               # source colours and brightness
                    x = x.clamp(-1, 1) / 2 + .5; m = torch.zeros((oh, ow), device=dev)
                    for cx, cy, h, q in fs:
                        d = torch.sqrt(((xx - cx * px) ** 2 + (yy - cy * px) ** 2)) / (h * px)
                        t = ((r1 - d) / (r1 - r0)).clamp(0, 1); m = torch.maximum(m, q * t * t * (3 - 2 * t))      # full to r0 of the face size, gone at r1 (default .65, 1.0)
                    Y = (x * rt.lw.view(3, 1, 1)).sum(0); B = torch.stack([(x[2] - Y) / 1.8556, (x[0] - Y) / 1.5748]); B = F.avg_pool2d(B[None], 2)[0]; mc = F.avg_pool2d(m[None, None], 2)[0, 0]
                    I[:oh] += m * (64 + M[0] * Y - I[:oh]); C = I[oh:].reshape(2, oh // 2, ow // 2); C += mc * (512 + M[1] * B - C)
                    y = I.add_(.5).clamp_(0, 1023).to(torch.int32).cpu().numpy().astype(np.uint16)
                    f = av.VideoFrame.from_ndarray(y, format="yuv420p10le"); f.color_range, f.colorspace = cr, cs
                f.pts, f.time_base = n, 1 / fps; f.pict_type = 0; o.mux(st.encode(f)); n += 1
            o.mux(st.encode(None)); o.close(); c.close(); assert n == e - s, (n, s, e); ok.write_text(sig); done += n
            say(f"  blended [{s}, {e}) {done}/{tot}, ETA {U.hms((time.time() - t0) / done * (tot - done))}")


def main():
    ap = argparse.ArgumentParser(); [ap.add_argument(x) for x in ("source", "rendered", "output")]
    ap.add_argument("--no-pose", action="store_true", help="faces from the face detector only (no hybrid_pose.py heads)")
    ap.add_argument("--external"); ap.add_argument("--span", action="store_true", help="without --external: faces from the SPAN model instead of the plainly scaled source"); ap.add_argument("--plan"); ap.add_argument("--patches", help="folder of re-upscaled pieces: patches.json and the plan.json they replace")
    ap.add_argument("--reuse", nargs=2, metavar=("DENSE.json", "PLAN.json"), help="face scan of an earlier run and the plan it was made with"); ap.add_argument("--start", type=int, default=0); ap.add_argument("--frames", type=int, default=0)
    ap.add_argument("--add", default="", help="faces the detector missed: frame:x,y,size/frame:x,y,size;... (source pixels, one path per ';')")
    ap.add_argument("--swap", default="", help="frame ranges A-B,C-D where every tracked face is swapped whatever its size (looked wrong)")
    ap.add_argument("--face-file", help="CLIP@START[;CLIP@START...]: faces from these clips at output size, movie frame i = clip frame i-START; other frames as before")
    ap.add_argument("--face-r", default="0.65,1.0", help="mask: full up to this share of the face size, gone at the second (e.g. 0.3,0.55 = inner face, no hair)")
    ap.add_argument("--faces-done", action="store_true", help="RENDERED already has its faces blended (hybrid_recavsr.py default): blend only the --patches frames")
    ap.add_argument("--crf", type=int, default=14); ap.add_argument("--preset", default="slow"); ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--no-join", action="store_true", help="test: stop after the re-encoded runs")
    a = ap.parse_args(); assert not (a.span and a.external), "use --external or --span, not both"; out = Path(a.output).resolve()
    if out.exists() and not a.dry_run: sys.exit(f"{out} exists, not overwriting")
    import av
    sys.path.append(HF.CV)
    info = U.probe(a.source); r = U.probe(a.rendered); wh, size, fps = (info["width"], info["height"]), (r["width"], r["height"]), r["fps"]
    scan = U.scan(a.source); total = scan["frames"]; assert U.packets(a.rendered) == total, "RENDERED and SOURCE have different frame counts"
    n0, n1 = a.start, min(total, a.start + a.frames) if a.frames else total; edges = [0] + scan["cuts"] + [total]
    def external_frames(f):
        z = np.zeros(total, bool)
        for p, q, k in json.loads(Path(f).read_text()) if f else (): z[p:q] = k == "T"
        return z
    patches = json.loads((Path(a.patches) / "patches.json").read_text()) if a.patches else []
    if a.patches: a.plan = str(Path(a.patches) / "plan.json")
    skip = external_frames(a.plan); reuse = a.reuse and (a.reuse[0], external_frames(a.reuse[1]))
    work = HERE / "full_run" / ("ff_" + hashlib.sha1((U.source_key(a.source) + U.source_key(a.rendered) + str(a.patches or '')).encode()).hexdigest()[:10]); work.mkdir(parents=True, exist_ok=True)
    e0, e1 = max(x for x in edges if x <= n0), min(x for x in edges if x >= n1)          # whole shots
    if a.faces_done and (a.swap or a.add or patches):          # only the --swap / --add / patched frames change: detect in their shots only
        sp = []; rg = [tuple(int(v) for v in r.split("-")) for r in a.swap.split(",") if r] + [(p, q2) for p, _, q2, _ in patches]
        rg += [(int(float(p.split(":")[0])), int(float(p.split("/")[-1].split(":")[0])) + 1) for p in filter(None, a.add.split(";"))]
        for p, q in sorted(rg):
            p, q = max(x for x in edges if x <= p), min(x for x in edges if x >= q)
            if max(p, e0) < min(q, e1): sp = sp[:-1] + [(sp[-1][0], max(q, sp[-1][1]))] if sp and p <= sp[-1][1] else sp + [(p, q)]
        sp = [(max(p, e0), min(q, e1)) for p, q in sorted(sp)]; parts = [scan_dense(a.source, total, skip, p, q, work, reuse, None if a.no_pose else True) for p, q in sp]
        idx = [i for d in parts for i in d[0]]; faces = [f for d in parts for f in d[1]]; th = np.concatenate([np.asarray(d[2]) for d in parts])
    else: idx, faces, th = scan_dense(a.source, total, skip, e0, e1, work, reuse, None if a.no_pose else True)
    E = [x for x in edges if e0 <= x <= e1]
    with av.open(a.source) as c: wc = c.streams.video[0].width   # faces are found on the stored frame: x to display pixels, as in segment_weights
    r = wh[0] / wc; tr = track(idx, faces, th, E, wc); ia = np.array(idx); tl = tilted(idx, faces, tr, wh=(wc, wh[1]))
    if r != 1:
        tl = [(f0, f1, z, t, [c[0] * r, c[1], c[2] * r, c[3]], [[i, x * r, y, q] for i, x, y, q in pa], *q2) for f0, f1, z, t, c, pa, *q2 in tl]
        tr = [(k0, P * np.array([r, 1, 1]), *q2) for k0, P, *q2 in tr]
    (work / f"tilted_{e0}_{e1}.json").write_text(json.dumps(tl))
    if tl: say(f"{len(tl)} tilted face tracks ({HI}-210 px, >= 35 deg) for review: {work / f'tilted_{e0}_{e1}.json'}")
    for path in filter(None, a.add.split(";")):
        z = np.array([[float(v) for v in q.replace(":", ",").split(",")] for q in path.split("/")]); i0, i1 = np.searchsorted(ia, [z[0, 0], z[-1, 0] + 1])
        s0 = max(x for x in E if x <= z[0, 0]); s1 = min(x for x in E if x > z[-1, 0])
        tr.append((int(i0), np.stack([np.interp(ia[i0:i1], z[:, 0], z[:, j]) for j in (1, 2, 3)], 1), int(np.searchsorted(ia, s0)), int(np.searchsorted(ia, s1)), True))                # placed by hand: always swapped
    W = weights(tr, idx, n0, n1, skip, E, [tuple(int(v) for v in r.split('-')) for r in a.swap.split(',') if r])
    if a.faces_done:                                           # already blended: only patched, --swap and --add frames again
        keep = [(p, q2) for p, _, q2, _ in patches] + [(int(r.split("-")[0]) - 8, int(r.split("-")[1]) + 8) for r in a.swap.split(",") if r]   # +8: the fade out of a swap range inside a shot
        keep += [(int(float(p.split(":")[0])), int(float(p.split("/")[-1].split(":")[0])) + 1) for p in filter(None, a.add.split(";"))]
        W = {i: f for i, f in W.items() if any(p <= i < q for p, q in keep)}
    c = av.open(a.rendered); v = c.streams.video[0]; keys = [round(p.pts * p.time_base * fps) for p in c.demux(v) if p.pts is not None and p.is_keyframe] + [total]; c.close()
    runs = []
    for s, e in zip(keys, keys[1:]):
        if any(i in W for i in range(s, e)) or any(p < e and q2 > s and s < n1 and e > n0 for p, _, q2, _ in patches): runs = runs[:-1] + [(runs[-1][0], e)] if runs and runs[-1][1] == s and e - runs[-1][0] < 3000 else runs + [(s, e)]
    say(f"{len(tr)} face tracks; {len(W)} frames get a replacement face; re-encoding {sum(e - s for s, e in runs)} of {total} frames in {len(runs)} runs; work {work}")
    (work / "weights.json").write_text(json.dumps(W))
    if a.dry_run: return
    blend(a, W, runs, P := [work / f"run_{s}.mp4" for s, _ in runs], wh, size, fps, patches, set(edges))
    if a.no_join: return
    # copied packets + new runs; same encoder settings = same headers
    tmp = out.with_name(out.stem + ".video.part.mp4"); c = av.open(a.rendered); v = c.streams.video[0]; o = av.open(str(tmp), "w"); vo = o.add_stream_from_template(v); extra = v.codec_context.extradata; n = 0
    R_ = {s: (e, p) for (s, e), p in zip(runs, P)}; end = -1
    def put(p, i): p.pts = p.dts = round(Fraction(i) / fps / p.time_base); p.stream = vo; o.mux(p)
    for p in c.demux(v):
        if p.pts is None: continue
        i = n
        if i in R_:
            end, f = R_[i]; d = av.open(str(f)); w = d.streams.video[0]; assert w.codec_context.extradata == extra, "different H.264 headers"
            j = i
            for z in d.demux(w):
                if z.dts is not None: put(z, j); j += 1
            assert j == end; d.close()
        if i >= end: put(p, i)
        n += 1
    o.close(); c.close(); assert U.packets(tmp) == total
    part = out.with_name(out.stem + ".part.mp4"); mode = U.add_audio(a.source, tmp, part, scan["t0"], total / float(fps)); assert U.packets(part) == total
    os.replace(part, out); tmp.unlink(missing_ok=True); say(f"DONE {out} ({out.stat().st_size / 2 ** 30:.2f} GB, audio {mode})")


if __name__ == "__main__": main()
