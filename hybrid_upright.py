"""Tilted faces through ReCaVSR upright. ReCaVSR learned faces upright: on a face lying sideways it draws the lids and lips as dark
lines (eyeliner, drawn mouth) or warps it. So for each track of the tilted list (60-210 px, median tilt >= 35 deg,
`tilted_<a>_<b>.json` from the face scan) the head crop is turned upright, run through the same engine on its own, turned
back, and its inner face (full to 0.30 of the face size, gone at 0.50: hair and surroundings stay) replaces the render's
before StaticLock, so the grain and the rest of the post chain treat it like any other pixel. Low frequencies come from
the render (tone and shading match), detail from the upright run.

build(...) runs at the start of a segment (before the main engine exists) and returns hook(job frame k, u8 (H,W,3)) or None."""
import math, sys
import numpy as np

R0, R1 = 0.30, 0.50                          # inner-face mask: full to R0 x face size, gone at R1
SNAP = 20  # tilts within SNAP deg of a multiple of 90 use an exact (lossless) quarter turn
FADE = 8                                     # frames of fade in/out at track ends that are not cuts


def _turn(torch, F, x, deg):
    """(3,h,w) float -> turned counter-clockwise by deg on a canvas that holds all of it (quarter turns are exact)"""
    k = round(deg / 90)
    if abs(deg - 90 * k) <= SNAP: return torch.rot90(x, k % 4, (1, 2))
    h, w = x.shape[1:]; t = math.radians(deg); c, s = abs(math.cos(t)), abs(math.sin(t))
    H, W = int(math.ceil(h * c + w * s)), int(math.ceil(w * c + h * s))
    ys, xs = torch.meshgrid(torch.arange(H, device=x.device) + .5 - H / 2, torch.arange(W, device=x.device) + .5 - W / 2, indexing="ij")
    ct, st = math.cos(t), math.sin(t)                       # output pixel -> source pixel (inverse of a CCW turn, y down)
    sx, sy = ct * xs - st * ys, st * xs + ct * ys
    g = torch.stack((sx / (w / 2), sy / (h / 2)), -1)[None]
    return F.grid_sample(x[None], g, mode="bicubic", padding_mode="border", align_corners=False)[0]


def _unturn(torch, F, y, deg, hw):
    """inverse of _turn: back to the crop's (h, w) orientation and size"""
    k = round(deg / 90)
    if abs(deg - 90 * k) <= SNAP: return torch.rot90(y, (-k) % 4, (1, 2))
    z = _turn(torch, F, y, -deg); H, W = z.shape[1:]; h, w = hw    # the crop sits in the middle of the turned-back canvas
    t0, l0 = (H - h) // 2, (W - w) // 2
    return z[:, t0:t0 + h, l0:l0 + w]


def _engine_run(rt, FC, u8, esize, piece, ov, warm, sink):
    """u8: (n,h,w,3) uint8 upright crops (source scale, GPU) -> sink(j, (3,eh,ew) float [-1,1] at esize) in order, with the
    render's restarts (every `piece` frames, `ov` overlap: `warm` dropped, the rest crossfaded)"""
    torch = rt.torch; dev = rt.device; n = u8.shape[0]; eh, ew = esize
    H, W = rt.padded_size(eh, ew); eng = FC.Engine(rt.model, H, W, 42, dev)
    tail = {}
    for s in range(0, n, piece):
        e = min(s + piece, n); e2 = min(e + ov, n); eng.reset(42); g = s
        for start, valid, block in rt.block_schedule(e2 - s):
            lq = FC.prepare_block_gpu(u8[s + start:s + start + valid].to(dev), valid, block, esize, dev)
            lat = eng.step(lq); left = valid
            for rgb in eng.decode(lat, lq):
                take = min(left, rgb.shape[2])
                for c in range(take):
                    x = rgb[0, :, c, :eh, :ew].float()
                    if g in tail:
                        w = min(1.0, max(0.0, (g - s - (warm - 1)) / max(1, ov - warm)))
                        x = torch.lerp(tail.pop(g), x, w)
                    if g >= e: tail[g] = x
                    else: sink(g, x)
                    g += 1
                left -= take
        eng.release()
    eng.release(keep_kv=False); del eng


if sys.platform == "darwin": from mac_render import engine_run as _engine_run

MAX_PX = 0.8                                 # upright engine pixels <= this x the main engine's (a head that moves across the frame makes a wide crop)


def build(rt, FC, tilted, reader, A, B, cuts, wh, size, piece, ov, warm, say=print, main_px=1472 * 828, max_px=130, zero_max=0.25):
    """tilted: the segment's tilted list; reader(f0, n) -> iterator of (h,w,3) uint8 source frames (deblocked like the
    render); wh = source (w, h); size = output (oh, ow). Returns hook(k, u8) or None."""
    torch, F = rt.torch, rt.F
    oh, ow = size; m = oh / wh[1]; mx = ow / wh[0]
    memo = getattr(rt, "kept", None); memo = memo if hasattr(memo, "tag") else None      # a preview: faces from the previews before (gui/engine.py)
    jobs = {}                                   # absolute frame -> [(region uint8 (rh,rw,3) cpu, x0, y0, cx, cy, face px, time weight)]
    kept = []                                   # the tracker can split one face into overlapping tracks: merge them into the
    for t in sorted(tilted, key=lambda t: t[0] - t[1]):     # longest (its samples win where both have one)
        P = np.array(t[5], float); hit = None
        for K in kept:
            Q = np.array(K[5], float); fr = P[(P[:, 0] >= Q[0, 0]) & (P[:, 0] <= Q[-1, 0])]
            if len(fr) and np.median(np.hypot(fr[:, 1] - np.interp(fr[:, 0], Q[:, 0], Q[:, 1]), fr[:, 2] - np.interp(fr[:, 0], Q[:, 0], Q[:, 2]))) < .8 * np.median(P[:, 3]):
                hit = K; break                  # same face: centres jitter up to ~0.55 face size between detector angles
        if hit is None: kept.append(list(t)); continue
        Q = np.array(hit[5], float); extra = [p for p in t[5] if not Q[0, 0] <= p[0] <= Q[-1, 0]]
        c, d = hit[4], t[4]; x0, y0 = min(c[0], d[0]), min(c[1], d[1])
        hit[0], hit[1] = min(hit[0], t[0]), max(hit[1], t[1]); hit[5] = sorted(hit[5] + extra)
        hit[4] = [x0, y0, max(c[0] + c[2], d[0] + d[2]) - x0, max(c[1] + c[3], d[1] + d[3]) - y0]
        say(f"  upright: track [{t[0]}, {t[1]}] is the same face as [{hit[0]}, {hit[1]}]: merged")
    for t in kept:
        f0, f1, z, _, crop, path, tilt, found = t
        if z > max_px or found >= zero_max:           # big faces and mild tilts render fine as they are
            say(f"  upright: skip [{f0}, {f1}) ~{z} px" + f", unturned pass found it in {found:.0%}"); continue
        c0 = max([c for c in cuts if c <= f0] + [A]); c1 = min([c for c in cuts if c > f1] + [B])    # never past a cut
        a0, a1 = max(c0, f0 - FADE), min(c1, f1 + 1 + FADE)
        if a1 - a0 < 8: continue
        x0, y0, cw, ch = (int(round(v)) for v in crop)       # crop sizes rounded up to 32 px: few distinct engine sizes, so the
        cw, ch = min(wh[0] // 2 * 2, -(-cw // 32) * 32), min(wh[1] // 2 * 2, -(-ch // 32) * 32)   # kernels compiled for one are reused
        x0, y0 = min(max(0, x0 - (cw - int(crop[2])) // 2), wh[0] - cw), min(max(0, y0 - (ch - int(crop[3])) // 2), wh[1] - ch)
        key = "upright", a0, a1, c0, c1, x0, y0, cw, ch, tilt, z, repr(path), size, main_px, piece
        if memo and (L := memo.get(key)):
            for i, x in L: jobs.setdefault(i, []).append(x)
            continue
        L = []; frames = []
        for f in reader(a0, a1 - a0):
            c = f[y0:y0 + ch, x0:x0 + cw].to(rt.device).permute(2, 0, 1).float()
            frames.append(_turn(torch, F, c, tilt).clamp_(0, 255).round_().to(torch.uint8).permute(1, 2, 0).cpu())
        u8 = torch.stack(frames).contiguous(); del frames          # on the CPU: a long track would not fit on the GPU
        hr, wr = u8.shape[1:3]; sc = min(2.0, math.sqrt(MAX_PX * main_px / (hr * wr)))
        esize = (int(sc * hr) // 2 * 2, int(sc * wr) // 2 * 2); se = esize[0] / hr
        rx0, ry0, rw, rh = round(x0 * mx), round(y0 * m), round(cw * mx), round(ch * m)
        P = np.array(sorted(path), float)

        def sink(j, y):
            i = a0 + j
            b = _unturn(torch, F, y.float(), tilt, (round(ch * se), round(cw * se)))   # crop size at the engine's scale
            b = F.interpolate(b[None], size=(rh, rw), mode="bicubic", align_corners=False)[0]
            reg = ((b.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).permute(1, 2, 0).cpu()
            cx, cy, px = (float(np.interp(i, P[:, 0], P[:, q])) for q in (1, 2, 3))
            tw = min(1.0, (i - a0 + 1) / FADE if a0 > c0 else 1.0, (a1 - i) / FADE if a1 < c1 else 1.0)
            L.append((i, (reg, rx0, ry0, cx * mx, cy * m, px * m, max(0.0, tw)))); jobs.setdefault(i, []).append(L[-1][1])
        _engine_run(rt, FC, u8, esize, piece, ov, warm, sink); del u8
        if memo: memo.add(key, L, sum(x[0].numel() for _, x in L))
        import gc; gc.collect(); torch.cuda.empty_cache()
        say(f"  upright tilted face [{a0}, {a1}) turned {tilt} deg, crop {cw}x{ch}, engine {esize[1]}x{esize[0]}, ~{round(z)} px")
    if not jobs: return None

    def hook(k, f):                             # f: (oh, ow, 3) uint8 on the GPU, edited in place
        for reg, rx0, ry0, cx, cy, px, tw in jobs.pop(A + k, ()):
            r = reg.to(f.device).float(); rh, rw = r.shape[:2]
            h1, w1 = min(rh, oh - ry0), min(rw, ow - rx0)
            r = r[:h1, :w1]; base = f[ry0:ry0 + h1, rx0:rx0 + w1].float()
            sg = max(1.5, 0.12 * px)                 # tone/shading from the render, detail from the upright run
            low = lambda x: _blur(torch, F, x, sg)
            r = r - low(r) + low(base)
            yy, xx = torch.meshgrid(torch.arange(h1, device=f.device) + ry0 + .5, torch.arange(w1, device=f.device) + rx0 + .5, indexing="ij")
            d = torch.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / px
            w = ((R1 - d) / (R1 - R0)).clamp(0, 1)[..., None] * tw
            f[ry0:ry0 + h1, rx0:rx0 + w1] = torch.lerp(base, r, w).round().clamp(0, 255).to(torch.uint8)
    return hook


def _blur(torch, F, x, s):                     # (h,w,3) float -> gaussian blur (separable, reflect)
    r = int(math.ceil(3 * s)); t = torch.arange(-r, r + 1, device=x.device, dtype=torch.float32); k = torch.exp(-t * t / (2 * s * s)); k /= k.sum()
    y = x.permute(2, 0, 1)[:, None]
    y = F.conv2d(F.pad(y, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1))
    y = F.conv2d(F.pad(y, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1))
    return y[:, 0].permute(1, 2, 0)
