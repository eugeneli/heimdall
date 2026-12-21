"""Fused Triton kernels of the post chain (fast_recavsr.Post):
  static-lock apply (per frame): bilinear-up soft mask, bicubic-up source grain residual * 0.6, delta = sum16/16 - x,
      y = round(x + soft*(delta - lp5(delta) + grain)) -> uint8
  realism (per frame): +-0.08 halo clamp around the bilinear-up source 3x3 min/max, 30 % BT.709 chroma anchor to the source,
      midtone grain, then BT.709 limited-range Y'CbCr with 2x2 box chroma straight into the writer's I420 plane
  realism_pre / grain_yuv: the same in two steps, with MC-StaticLock on the luma in between
  lanczos_u8 / lanczos_f32: banded Lanczos resizes
fp32 math, round-half-even, no FP contraction: every multiply/add rounds like separate torch ops.
"""
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

KW = dict(enable_fp_fusion=False)          # mirror torch's separately rounded elementwise ops


# ============================================================================================ K2 static-lock apply
@triton.jit
def _cubic(t):
    """PyTorch's get_cubic_upsample_coefficients (A = -0.75)."""
    A: tl.constexpr = -0.75
    x1 = t + 1.0
    c0 = ((A * x1 - 5.0 * A) * x1 + 8.0 * A) * x1 - 4.0 * A
    c1 = ((A + 2.0) * t - (A + 3.0)) * t * t + 1.0
    x2 = 1.0 - t
    c2 = ((A + 2.0) * x2 - (A + 3.0)) * x2 * x2 + 1.0
    x3 = x2 + 1.0
    c3 = ((A * x3 - 5.0 * A) * x3 + 8.0 * A) * x3 - 4.0 * A
    return c0, c1, c2, c3


@triton.jit
def _sl_apply_kernel(X, SUM, SOFT, RES, OUT, COV, H, W, h, w, sh, sw, inv_n, gain,
                     BY: tl.constexpr, BQ: tl.constexpr):
    """X (H,W,3) u8 frame, SUM (H,W,3) int16 16-frame sum, SOFT/RES (h,w) fp32 LR mask / grain residual."""
    pq, py = tl.program_id(0), tl.program_id(1)
    y = py * BY + tl.arange(0, BY)
    q = pq * BQ + tl.arange(0, BQ)
    x, c = q // 3, q % 3
    my, mq = y < H, q < 3 * W
    m = my[:, None] & mq[None, :]
    yc, xc = tl.minimum(y, H - 1), tl.minimum(x, W - 1)
    # bilinear (align_corners=False) of the LR soft mask, PyTorch's index/lambda formula and evaluation order
    ry = tl.maximum(sh * (yc.to(tl.float32) + 0.5) - 0.5, 0.0)
    rx = tl.maximum(sw * (xc.to(tl.float32) + 0.5) - 0.5, 0.0)
    y1 = ry.to(tl.int32)
    x1 = rx.to(tl.int32)
    y1p = tl.where(y1 < h - 1, 1, 0)
    x1p = tl.where(x1 < w - 1, 1, 0)
    ly1 = ry - y1.to(tl.float32)
    lx1 = rx - x1.to(tl.float32)
    ly0 = 1.0 - ly1
    lx0 = 1.0 - lx1
    ra, rb = (y1 * w)[:, None], ((y1 + y1p) * w)[:, None]
    ca, cb = x1[None, :], (x1 + x1p)[None, :]
    soft = (ly0[:, None] * (lx0[None, :] * tl.load(SOFT + ra + ca) + lx1[None, :] * tl.load(SOFT + ra + cb))
            + ly1[:, None] * (lx0[None, :] * tl.load(SOFT + rb + ca) + lx1[None, :] * tl.load(SOFT + rb + cb)))
    soft = tl.minimum(tl.maximum(soft, 0.0), 1.0)
    tl.atomic_add(COV, tl.sum(tl.sum(((soft > 0.0) & m & (c == 0)[None, :]).to(tl.int64), 1), 0))
    # bicubic (A=-0.75, align_corners=False, border-clamped taps) of the LR grain residual: rows of x, then y
    by = sh * (yc.to(tl.float32) + 0.5) - 0.5
    bx = sw * (xc.to(tl.float32) + 0.5) - 0.5
    iy = tl.floor(by)
    ix = tl.floor(bx)
    wy0, wy1, wy2, wy3 = _cubic(by - iy)
    wx0, wx1, wx2, wx3 = _cubic(bx - ix)
    iy = iy.to(tl.int32)
    ix = ix.to(tl.int32)
    cx0 = tl.minimum(tl.maximum(ix - 1, 0), w - 1)[None, :]
    cx1 = tl.minimum(tl.maximum(ix, 0), w - 1)[None, :]
    cx2 = tl.minimum(tl.maximum(ix + 1, 0), w - 1)[None, :]
    cx3 = tl.minimum(tl.maximum(ix + 2, 0), w - 1)[None, :]
    grain = tl.zeros((BY, BQ), tl.float32)
    for k in tl.static_range(4):
        rr = (tl.minimum(tl.maximum(iy + (k - 1), 0), h - 1) * w)[:, None]
        row = (tl.load(RES + rr + cx0) * wx0[None, :] + tl.load(RES + rr + cx1) * wx1[None, :]
               + tl.load(RES + rr + cx2) * wx2[None, :] + tl.load(RES + rr + cx3) * wx3[None, :])
        if k == 0:
            grain = row * wy0[:, None]
        elif k == 1:
            grain = grain + row * wy1[:, None]
        elif k == 2:
            grain = grain + row * wy2[:, None]
        else:
            grain = grain + row * wy3[:, None]
    grain = grain * gain
    # lp5 (replicate) of delta = SUM/16 - X: horizontal 5 taps per row, then vertical (weights .125 .25 .25 .25 .125)
    lp = tl.zeros((BY, BQ), tl.float32)
    for i in tl.static_range(5):
        yy = tl.minimum(tl.maximum(yc + (i - 2), 0), H - 1)[:, None] * (3 * W)
        hrow = tl.zeros((BY, BQ), tl.float32)
        for j in tl.static_range(5):
            xx = (tl.minimum(tl.maximum(xc + (j - 2), 0), W - 1) * 3 + c)[None, :]
            d = tl.load(SUM + yy + xx).to(tl.float32) * inv_n - tl.load(X + yy + xx).to(tl.float32)
            hrow += (0.125 if (j == 0 or j == 4) else 0.25) * d
        lp += (0.125 if (i == 0 or i == 4) else 0.25) * hrow
    off = yc[:, None] * (3 * W) + (xc * 3 + c)[None, :]
    xv = tl.load(X + off).to(tl.float32)
    d0 = tl.load(SUM + off).to(tl.float32) * inv_n - xv
    o = libdevice.rint(xv + soft * ((d0 - lp) + grain))
    o = tl.minimum(tl.maximum(o, 0.0), 255.0)
    tl.store(OUT + off, o.to(tl.uint8), mask=m)


@triton.jit
def _sl_line_kernel(X, OUT, MUL, H, W, R: tl.constexpr, AXIS: tl.constexpr, SUM: tl.constexpr, HAS_MUL: tl.constexpr,
                    BLOCK: tl.constexpr):
    """StaticLock mask morphology: one 1-D pass over a (H,W) fp32 plane along AXIS (0 = y, 1 = x). SUM=0: max with
    zero outside (dilation of a mask >= 0, == max_pool2d's -inf pad there); SUM=1: sum with replicated edges. Then * MUL."""
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ok = i < H * W
    y, x = i // W, i % W
    acc = tl.zeros((BLOCK,), tl.float32)
    for d in tl.static_range(2 * R + 1):
        if AXIS == 0:
            yy, xx, pos, n = y + (d - R), x, y + (d - R), H
        else:
            yy, xx, pos, n = y, x + (d - R), x + (d - R), W
        if SUM:
            yy, xx = tl.minimum(tl.maximum(yy, 0), H - 1), tl.minimum(tl.maximum(xx, 0), W - 1)
            acc += tl.load(X + yy * W + xx, mask=ok, other=0.0)
        else:
            acc = tl.maximum(acc, tl.load(X + yy * W + xx, mask=ok & (pos >= 0) & (pos < n), other=0.0))
    if HAS_MUL:
        acc = acc * tl.load(MUL + i, mask=ok, other=0.0)
    tl.store(OUT + i, acc, mask=ok)


def _sl_line(x, r, axis, total, mul=None, B=1024):
    x = x.contiguous(); H, W = x.shape[-2:]; out = torch.empty_like(x)
    _sl_line_kernel[(triton.cdiv(H * W, B),)](x, out, x if mul is None else mul, H, W, r, axis, total, mul is not None, B,
                                              num_warps=4, **KW)
    return out


def sl_dilate(m, r, mul=None):
    """(1,1,h,w) fp32 mask of 0/1 -> max_pool2d(m, 2r+1, 1, r) (then * mul), bit-identical, as a row and a column pass"""
    return _sl_line(_sl_line(m, r, 0, False), r, 1, False, mul)


def sl_box01(x, k):
    """(1,1,h,w) fp32 mask of 0/1, odd k -> fast_recavsr._sl_pool(x, k): exact integer row + column sums, divided by
    k*k once like avg_pool2d (bit-identical)"""
    return _sl_line(_sl_line(x, k // 2, 0, True), k // 2, 1, True) / (k * k)


def sl_apply(x, ssum, soft, res, n_win, gain, cov, BY=4, BQ=256):
    """x (H,W,3) uint8, ssum (H,W,3) int16, soft/res (h,w) fp32 -> (H,W,3) uint8; adds #(up(soft) > 0) to `cov`."""
    H, W, _ = x.shape
    h, w = soft.shape[-2:]
    soft, res = soft.reshape(h, w).contiguous(), res.reshape(h, w).contiguous()
    out = torch.empty_like(x)
    grid = (triton.cdiv(3 * W, BQ), triton.cdiv(H, BY))
    _sl_apply_kernel[grid](x, ssum, soft, res, out, cov, H, W, h, w, h / H, w / W, 1.0 / n_win, float(gain),
                           BY, BQ, num_warps=4, **KW)
    return out


# ============================================================================================ K3 realism -> I420
@triton.jit
def _lr_minmax_kernel(LR, MM, h, w, BQ: tl.constexpr):
    """MM[0/1] = 3x3 min / max (pad = ignore) of the (h,w,3) uint8 LR frame, per channel."""
    q = tl.program_id(0) * BQ + tl.arange(0, BQ)
    y = tl.program_id(1)
    x, c = q // 3, q % 3
    m = q < 3 * w
    lo = tl.full((BQ,), 255, tl.int32)
    hi = tl.full((BQ,), 0, tl.int32)
    for i in tl.static_range(3):
        for j in tl.static_range(3):
            yy, xx = y + (i - 1), x + (j - 1)
            ok = m & (yy >= 0) & (yy < h) & (xx >= 0) & (xx < w)
            v = tl.load(LR + (yy * w + xx) * 3 + c, mask=ok, other=0).to(tl.int32)
            lo = tl.where(ok, tl.minimum(lo, v), lo)
            hi = tl.where(ok, tl.maximum(hi, v), hi)
    tl.store(MM + y * 3 * w + q, lo.to(tl.uint8), mask=m)
    tl.store(MM + (h + y) * 3 * w + q, hi.to(tl.uint8), mask=m)


@triton.jit
def _bil(P, base, ra, rb, ca, cb, ly0, ly1, lx0, lx1):
    """PyTorch bilinear of uint8 / 255 taps (the chain divides before pooling/upsampling)."""
    a = libdevice.div_rn(tl.load(P + base + ra + ca).to(tl.float32), 255.0)
    b = libdevice.div_rn(tl.load(P + base + ra + cb).to(tl.float32), 255.0)
    cc = libdevice.div_rn(tl.load(P + base + rb + ca).to(tl.float32), 255.0)
    d = libdevice.div_rn(tl.load(P + base + rb + cb).to(tl.float32), 255.0)
    return ly0 * (lx0 * a + lx1 * b) + ly1 * (lx0 * cc + lx1 * d)


@triton.jit
def _real_yuv_kernel(F, S, MM, NZ, OUT, CLIP, H, W, h, w, sh, sw, halo, anchor, gs4, kr, kg, kb, dcb, dcr,
                     ym, ya, cm, coff, BY: tl.constexpr, BX: tl.constexpr):
    """One program = BY x BX 2x2 quads. F (H,W,3) u8 frame, S (3,H,W) u8 anchor, MM (2,h,w,3) LR min/max, NZ (H,W)
    fp32 grain noise. OUT = I420 planes (1.5H, W): Y, then U (H/2,W/2), then V."""
    qy = tl.program_id(1) * BY + tl.arange(0, BY)
    qx = tl.program_id(0) * BX + tl.arange(0, BX)
    mq = (qy < H // 2)[:, None] & (qx < W // 2)[None, :]
    qyc, qxc = tl.minimum(qy, H // 2 - 1), tl.minimum(qx, W // 2 - 1)
    cbs = tl.zeros((BY, BX), tl.float32)
    crs = tl.zeros((BY, BX), tl.float32)
    nclip = tl.zeros((BY, BX), tl.int32)
    for k in tl.static_range(4):
        py = qyc * 2 + (k // 2)
        px = qxc * 2 + (k % 2)
        ry = tl.maximum(sh * (py.to(tl.float32) + 0.5) - 0.5, 0.0)
        rx = tl.maximum(sw * (px.to(tl.float32) + 0.5) - 0.5, 0.0)
        y1 = ry.to(tl.int32)
        x1 = rx.to(tl.int32)
        ly1 = (ry - y1.to(tl.float32))[:, None]
        lx1 = (rx - x1.to(tl.float32))[None, :]
        ly0, lx0 = 1.0 - ly1, 1.0 - lx1
        ra = (y1 * (3 * w))[:, None]
        rb = ((y1 + tl.where(y1 < h - 1, 1, 0)) * (3 * w))[:, None]
        ca = (x1 * 3)[None, :]
        cb = ((x1 + tl.where(x1 < w - 1, 1, 0)) * 3)[None, :]
        pix = py[:, None] * W + px[None, :]
        f0 = libdevice.div_rn(tl.load(F + pix * 3).to(tl.float32), 255.0)
        f1 = libdevice.div_rn(tl.load(F + pix * 3 + 1).to(tl.float32), 255.0)
        f2 = libdevice.div_rn(tl.load(F + pix * 3 + 2).to(tl.float32), 255.0)
        s0 = libdevice.div_rn(tl.load(S + pix).to(tl.float32), 255.0)
        s1 = libdevice.div_rn(tl.load(S + H * W + pix).to(tl.float32), 255.0)
        s2 = libdevice.div_rn(tl.load(S + 2 * H * W + pix).to(tl.float32), 255.0)
        hi_base = h * 3 * w
        g0 = tl.minimum(tl.maximum(f0, _bil(MM, 0, ra, rb, ca, cb, ly0, ly1, lx0, lx1) - halo),
                        _bil(MM, hi_base, ra, rb, ca, cb, ly0, ly1, lx0, lx1) + halo)
        g1 = tl.minimum(tl.maximum(f1, _bil(MM, 1, ra, rb, ca, cb, ly0, ly1, lx0, lx1) - halo),
                        _bil(MM, hi_base + 1, ra, rb, ca, cb, ly0, ly1, lx0, lx1) + halo)
        g2 = tl.minimum(tl.maximum(f2, _bil(MM, 2, ra, rb, ca, cb, ly0, ly1, lx0, lx1) - halo),
                        _bil(MM, hi_base + 2, ra, rb, ca, cb, ly0, ly1, lx0, lx1) + halo)
        nclip += (g0 != f0).to(tl.int32) + (g1 != f1).to(tl.int32) + (g2 != f2).to(tl.int32)
        t = ((g0 - s0) * kr + (g1 - s1) * kg + (g2 - s2) * kb) * anchor
        o0 = tl.minimum(tl.maximum((g0 + anchor * (s0 - g0)) + t, 0.0), 1.0)
        o1 = tl.minimum(tl.maximum((g1 + anchor * (s1 - g1)) + t, 0.0), 1.0)
        o2 = tl.minimum(tl.maximum((g2 + anchor * (s2 - g2)) + t, 0.0), 1.0)
        y2 = o0 * kr + o1 * kg + o2 * kb
        nz = tl.load(NZ + pix) * ((y2 * (1.0 - y2)) * gs4)
        o0 = tl.minimum(tl.maximum(o0 + nz, 0.0), 1.0)
        o1 = tl.minimum(tl.maximum(o1 + nz, 0.0), 1.0)
        o2 = tl.minimum(tl.maximum(o2 + nz, 0.0), 1.0)
        yv = kr * o0 + kg * o1 + kb * o2
        tl.store(OUT + pix, libdevice.rint(yv * ym + ya).to(OUT.dtype.element_ty), mask=mq)
        cbs += libdevice.div_rn(o2 - yv, dcb)
        crs += libdevice.div_rn(o0 - yv, dcr)
    tl.atomic_add(CLIP, tl.sum(tl.sum(tl.where(mq, nclip, 0).to(tl.int64), 1), 0))
    cpos = H * W + qy[:, None] * (W // 2) + qx[None, :]
    tl.store(OUT + cpos, libdevice.rint((cbs / 4.0) * cm + coff).to(OUT.dtype.element_ty), mask=mq)
    tl.store(OUT + cpos + (H // 2) * (W // 2), libdevice.rint((crs / 4.0) * cm + coff).to(OUT.dtype.element_ty), mask=mq)


@triton.jit
def _real_pre_kernel(F, S, MM, O, CLIP, H, W, h, w, sh, sw, halo, anchor, kr, kg, kb, BY: tl.constexpr, BX: tl.constexpr):
    """--mc-lock first half (2026-12-18): halo clamp + chroma anchor only, RGB 0..1 as fp16 into O (H,W,3); the grain
    and the I420 write follow in _grain_yuv_kernel once MC-StaticLock has steadied the luma. Same quads/maths as:
    One program = BY x BX 2x2 quads. F (H,W,3) u8 frame, S (3,H,W) u8 anchor, MM (2,h,w,3) LR min/max, NZ (H,W)
    fp32 grain noise. OUT = I420 planes (1.5H, W): Y, then U (H/2,W/2), then V."""
    qy = tl.program_id(1) * BY + tl.arange(0, BY)
    qx = tl.program_id(0) * BX + tl.arange(0, BX)
    mq = (qy < H // 2)[:, None] & (qx < W // 2)[None, :]
    qyc, qxc = tl.minimum(qy, H // 2 - 1), tl.minimum(qx, W // 2 - 1)
    nclip = tl.zeros((BY, BX), tl.int32)
    for k in tl.static_range(4):
        py = qyc * 2 + (k // 2)
        px = qxc * 2 + (k % 2)
        ry = tl.maximum(sh * (py.to(tl.float32) + 0.5) - 0.5, 0.0)
        rx = tl.maximum(sw * (px.to(tl.float32) + 0.5) - 0.5, 0.0)
        y1 = ry.to(tl.int32)
        x1 = rx.to(tl.int32)
        ly1 = (ry - y1.to(tl.float32))[:, None]
        lx1 = (rx - x1.to(tl.float32))[None, :]
        ly0, lx0 = 1.0 - ly1, 1.0 - lx1
        ra = (y1 * (3 * w))[:, None]
        rb = ((y1 + tl.where(y1 < h - 1, 1, 0)) * (3 * w))[:, None]
        ca = (x1 * 3)[None, :]
        cb = ((x1 + tl.where(x1 < w - 1, 1, 0)) * 3)[None, :]
        pix = py[:, None] * W + px[None, :]
        f0 = libdevice.div_rn(tl.load(F + pix * 3).to(tl.float32), 255.0)
        f1 = libdevice.div_rn(tl.load(F + pix * 3 + 1).to(tl.float32), 255.0)
        f2 = libdevice.div_rn(tl.load(F + pix * 3 + 2).to(tl.float32), 255.0)
        s0 = libdevice.div_rn(tl.load(S + pix).to(tl.float32), 255.0)
        s1 = libdevice.div_rn(tl.load(S + H * W + pix).to(tl.float32), 255.0)
        s2 = libdevice.div_rn(tl.load(S + 2 * H * W + pix).to(tl.float32), 255.0)
        hi_base = h * 3 * w
        g0 = tl.minimum(tl.maximum(f0, _bil(MM, 0, ra, rb, ca, cb, ly0, ly1, lx0, lx1) - halo),
                        _bil(MM, hi_base, ra, rb, ca, cb, ly0, ly1, lx0, lx1) + halo)
        g1 = tl.minimum(tl.maximum(f1, _bil(MM, 1, ra, rb, ca, cb, ly0, ly1, lx0, lx1) - halo),
                        _bil(MM, hi_base + 1, ra, rb, ca, cb, ly0, ly1, lx0, lx1) + halo)
        g2 = tl.minimum(tl.maximum(f2, _bil(MM, 2, ra, rb, ca, cb, ly0, ly1, lx0, lx1) - halo),
                        _bil(MM, hi_base + 2, ra, rb, ca, cb, ly0, ly1, lx0, lx1) + halo)
        nclip += (g0 != f0).to(tl.int32) + (g1 != f1).to(tl.int32) + (g2 != f2).to(tl.int32)
        t = ((g0 - s0) * kr + (g1 - s1) * kg + (g2 - s2) * kb) * anchor
        o0 = tl.minimum(tl.maximum((g0 + anchor * (s0 - g0)) + t, 0.0), 1.0)
        o1 = tl.minimum(tl.maximum((g1 + anchor * (s1 - g1)) + t, 0.0), 1.0)
        o2 = tl.minimum(tl.maximum((g2 + anchor * (s2 - g2)) + t, 0.0), 1.0)
        tl.store(O + pix * 3, o0.to(tl.float16), mask=mq)
        tl.store(O + pix * 3 + 1, o1.to(tl.float16), mask=mq)
        tl.store(O + pix * 3 + 2, o2.to(tl.float16), mask=mq)
    tl.atomic_add(CLIP, tl.sum(tl.sum(tl.where(mq, nclip, 0).to(tl.int64), 1), 0))


@triton.jit
def _grain_yuv_kernel(O, D, NZ, OUT, H, W, gs4, kr, kg, kb, dcb, dcr, ym, ya, cm, coff, BY: tl.constexpr, BX: tl.constexpr):
    """--mc-lock second half: O (H,W,3) fp16 RGB + D (H,W) fp32 luma change (added to R, G, B) -> grain -> I420 planes
    (same tail as _real_yuv_kernel)."""
    qy = tl.program_id(1) * BY + tl.arange(0, BY)
    qx = tl.program_id(0) * BX + tl.arange(0, BX)
    mq = (qy < H // 2)[:, None] & (qx < W // 2)[None, :]
    qyc, qxc = tl.minimum(qy, H // 2 - 1), tl.minimum(qx, W // 2 - 1)
    cbs = tl.zeros((BY, BX), tl.float32)
    crs = tl.zeros((BY, BX), tl.float32)
    for k in tl.static_range(4):
        py = qyc * 2 + (k // 2)
        px = qxc * 2 + (k % 2)
        pix = py[:, None] * W + px[None, :]
        d = tl.load(D + pix)
        o0 = tl.minimum(tl.maximum(tl.load(O + pix * 3).to(tl.float32) + d, 0.0), 1.0)
        o1 = tl.minimum(tl.maximum(tl.load(O + pix * 3 + 1).to(tl.float32) + d, 0.0), 1.0)
        o2 = tl.minimum(tl.maximum(tl.load(O + pix * 3 + 2).to(tl.float32) + d, 0.0), 1.0)
        y2 = o0 * kr + o1 * kg + o2 * kb
        nz = tl.load(NZ + pix) * ((y2 * (1.0 - y2)) * gs4)
        o0 = tl.minimum(tl.maximum(o0 + nz, 0.0), 1.0)
        o1 = tl.minimum(tl.maximum(o1 + nz, 0.0), 1.0)
        o2 = tl.minimum(tl.maximum(o2 + nz, 0.0), 1.0)
        yv = kr * o0 + kg * o1 + kb * o2
        tl.store(OUT + pix, libdevice.rint(yv * ym + ya).to(OUT.dtype.element_ty), mask=mq)
        cbs += libdevice.div_rn(o2 - yv, dcb)
        crs += libdevice.div_rn(o0 - yv, dcr)
    cpos = H * W + qy[:, None] * (W // 2) + qx[None, :]
    tl.store(OUT + cpos, libdevice.rint((cbs / 4.0) * cm + coff).to(OUT.dtype.element_ty), mask=mq)
    tl.store(OUT + cpos + (H // 2) * (W // 2), libdevice.rint((crs / 4.0) * cm + coff).to(OUT.dtype.element_ty), mask=mq)

def realism_pre(f, s_u8, lr, out, clip, halo, anchor, kr, kb, BY=8, BX=32):
    """--mc-lock: f (H,W,3) u8 -> out (H,W,3) fp16 RGB after halo clamp + chroma anchor (no grain, no I420)."""
    H, W, _ = f.shape
    h, w, _ = lr.shape
    mm = lr_minmax(lr)
    grid = (triton.cdiv(W // 2, BX), triton.cdiv(H // 2, BY))
    _real_pre_kernel[grid](f, s_u8, mm, out, clip, H, W, h, w, h / H, w / W, halo, anchor, kr, 1 - kr - kb, kb, BY, BX,
                           num_warps=4, **KW)
    return out


def grain_yuv(o, d, noise, out, sigma, kr, kb, hi_bits, BY=8, BX=32):
    """--mc-lock: o (H,W,3) fp16 RGB, d (H,W) fp32 luma change (0..1 units) -> grain -> out (1.5H, W) I420."""
    H, W, _ = o.shape
    m = 4.0 if hi_bits else 1.0
    grid = (triton.cdiv(W // 2, BX), triton.cdiv(H // 2, BY))
    _grain_yuv_kernel[grid](o, d, noise, out, H, W, 4 * sigma, kr, 1 - kr - kb, kb, 2 * (1 - kb), 2 * (1 - kr),
                            219 * m, 16 * m, 224 * m, 128 * m, BY, BX, num_warps=4, **KW)
    return out


def lr_minmax(lr, BQ=256):
    """(h,w,3) uint8 -> (2,h,w,3) uint8 3x3 min / max."""
    h, w, _ = lr.shape
    mm = torch.empty((2, h, w, 3), device=lr.device, dtype=torch.uint8)
    _lr_minmax_kernel[(triton.cdiv(3 * w, BQ), h)](lr, mm, h, w, BQ, num_warps=4)
    return mm


def realism_yuv(f, s_u8, lr, noise, out, clip, halo, anchor, sigma, kr, kb, hi_bits, BY=8, BX=32):
    """f (H,W,3) u8, s_u8 (3,H,W) u8, lr (h,w,3) u8, noise (H,W) fp32 -> out (1.5H, W) I420 planes (uint16 10-bit codes
    if hi_bits else uint8); adds the number of halo-clamped channel values to `clip`."""
    H, W, _ = f.shape
    h, w, _ = lr.shape
    assert f.is_contiguous() and s_u8.is_contiguous() and lr.is_contiguous() and noise.is_contiguous() and out.is_contiguous()
    mm = lr_minmax(lr)
    m = 4.0 if hi_bits else 1.0
    kg = 1 - kr - kb
    grid = (triton.cdiv(W // 2, BX), triton.cdiv(H // 2, BY))
    _real_yuv_kernel[grid](f, s_u8, mm, noise, out, clip, H, W, h, w, h / H, w / W, halo, anchor, 4 * sigma,
                           kr, kg, kb, 2 * (1 - kb), 2 * (1 - kr), 219 * m, 16 * m, 224 * m, 128 * m, BY, BX,
                           num_warps=4, **KW)
    return out


# ============================================================================================ S: banded Lanczos-3 -> uint8
@triton.jit
def _lz_h_kernel(LR, ST, WT, T, h, w, W, K: tl.constexpr, BY: tl.constexpr, BX: tl.constexpr):
    """T[n,c,y,X] = sum_k WT[X,k] * LR[n,y,ST[X]+k,c]  (LR (n,h,w,3) uint8 -> fp32 (n,3,h,W))."""
    px, py, nc = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    n, c = nc // 3, nc % 3
    y = py * BY + tl.arange(0, BY)
    X = px * BX + tl.arange(0, BX)
    m = (y < h)[:, None] & (X < W)[None, :]
    Xc = tl.minimum(X, W - 1)
    st = tl.load(ST + Xc)
    acc = tl.zeros((BY, BX), tl.float32)
    for k in tl.static_range(K):
        v = tl.load(LR + ((n * h + tl.minimum(y, h - 1)[:, None]) * w + (st + k)[None, :]) * 3 + c).to(tl.float32)
        acc += tl.load(WT + Xc * K + k)[None, :] * v
    tl.store(T + ((nc * h + y[:, None]) * W + X[None, :]), acc, mask=m)


@triton.jit
def _lz_v_kernel(T, ST, WT, OUT, h, H, W, K: tl.constexpr, BY: tl.constexpr, BX: tl.constexpr):
    """OUT[n,c,Y,X] = u8(clamp(round(sum_k WT[Y,k] * T[n,c,ST[Y]+k,X])))."""
    px, py, nc = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    Y = py * BY + tl.arange(0, BY)
    X = px * BX + tl.arange(0, BX)
    m = (Y < H)[:, None] & (X < W)[None, :]
    Yc = tl.minimum(Y, H - 1)
    st = tl.load(ST + Yc)
    acc = tl.zeros((BY, BX), tl.float32)
    for k in tl.static_range(K):
        v = tl.load(T + ((nc * h + (st + k)[:, None]) * W + tl.minimum(X, W - 1)[None, :]))
        acc += tl.load(WT + Yc * K + k)[:, None] * v
    o = tl.minimum(tl.maximum(libdevice.rint(acc), 0.0), 255.0)
    tl.store(OUT + ((nc * H + Y[:, None]) * W + X[None, :]), o.to(tl.uint8), mask=m)


_BANDS = {}


def band(m):
    """Dense (n_out, n_in) resampling matrix -> (start int32 [n_out], weights fp32 [n_out, K]) of its nonzero band."""
    key = (m.data_ptr(), tuple(m.shape))
    if key not in _BANDS:
        nz = m != 0
        idx = torch.arange(m.shape[1], device=m.device)
        lo = torch.where(nz, idx, m.shape[1]).amin(1)
        hi = torch.where(nz, idx, -1).amax(1)
        K = int((hi - lo).max()) + 1
        lo = lo.clamp(max=m.shape[1] - K)
        cols = lo[:, None] + torch.arange(K, device=m.device)
        _BANDS[key] = (lo.to(torch.int32).contiguous(), m.gather(1, cols).contiguous(), K, m)   # keep m alive (ptr key)
    return _BANDS[key][:3]


def lanczos_u8(lr, mh, mw, BY=8, BX=128):
    """(n,h,w,3) uint8 LR -> (n,3,H,W) uint8 = round/clamp(mh @ (x @ mw^T)) computed on the bands (horizontal first)."""
    n, h, w, _ = lr.shape
    H, W = mh.shape[0], mw.shape[0]
    sw, ww, kw_ = band(mw)
    sh, wh, kh = band(mh)
    t = torch.empty((n, 3, h, W), device=lr.device, dtype=torch.float32)
    out = torch.empty((n, 3, H, W), device=lr.device, dtype=torch.uint8)
    lr = lr.contiguous()
    _lz_h_kernel[(triton.cdiv(W, BX), triton.cdiv(h, BY), n * 3)](lr, sw, ww, t, h, w, W, kw_, BY, BX, num_warps=4, **KW)
    _lz_v_kernel[(triton.cdiv(W, BX), triton.cdiv(H, BY), n * 3)](t, sh, wh, out, h, H, W, kh, BY, BX, num_warps=4, **KW)
    return out


@triton.jit
def _lzf_h_kernel(X, ST, WT, T, h, w, W, K: tl.constexpr, BY: tl.constexpr, BX: tl.constexpr):
    """T[nc,y,Xo] = sum_k WT[Xo,k] * X[nc,y,ST[Xo]+k]  (fp32 planes, (n*c, h, w) contiguous)"""
    px, py, nc = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    y = py * BY + tl.arange(0, BY)
    Xo = px * BX + tl.arange(0, BX)
    m = (y < h)[:, None] & (Xo < W)[None, :]
    Xc = tl.minimum(Xo, W - 1)
    st = tl.load(ST + Xc)
    acc = tl.zeros((BY, BX), tl.float32)
    for k in tl.static_range(K):
        v = tl.load(X + (nc * h + tl.minimum(y, h - 1)[:, None]) * w + (st + k)[None, :])
        acc += tl.load(WT + Xc * K + k)[None, :] * v
    tl.store(T + ((nc * h + y[:, None]) * W + Xo[None, :]), acc, mask=m)


@triton.jit
def _lzf_v_kernel(T, ST, WT, OUT, h, H, W, K: tl.constexpr, BY: tl.constexpr, BX: tl.constexpr):
    """OUT[nc,Y,X] = sum_k WT[Y,k] * T[nc,ST[Y]+k,X]  (fp32)"""
    px, py, nc = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    Y = py * BY + tl.arange(0, BY)
    X = px * BX + tl.arange(0, BX)
    m = (Y < H)[:, None] & (X < W)[None, :]
    Yc = tl.minimum(Y, H - 1)
    st = tl.load(ST + Yc)
    acc = tl.zeros((BY, BX), tl.float32)
    for k in tl.static_range(K):
        v = tl.load(T + ((nc * h + (st + k)[:, None]) * W + tl.minimum(X, W - 1)[None, :]))
        acc += tl.load(WT + Yc * K + k)[:, None] * v
    tl.store(OUT + ((nc * H + Y[:, None]) * W + X[None, :]), acc, mask=m)


def lanczos_f32(x, mh, mw, BY=8, BX=128):
    """(n,c,h,w) float -> (n,c,H,W) fp32 = mh @ (x @ mw^T) on the bands only (Runtime.resize without the dense GEMMs:
    ~6 taps instead of 828/1472; same weights, fp32 sums in another order). 2026-12-16."""
    n, c, h, w = x.shape
    H, W = mh.shape[0], mw.shape[0]
    sw, ww, kw_ = band(mw)
    sh, wh, kh = band(mh)
    x = x.float().contiguous()
    t = torch.empty((n, c, h, W), device=x.device, dtype=torch.float32)
    out = torch.empty((n, c, H, W), device=x.device, dtype=torch.float32)
    _lzf_h_kernel[(triton.cdiv(W, BX), triton.cdiv(h, BY), n * c)](x, sw, ww, t, h, w, W, kw_, BY, BX, num_warps=4, **KW)
    _lzf_v_kernel[(triton.cdiv(W, BX), triton.cdiv(H, BY), n * c)](t, sh, wh, out, h, H, W, kh, BY, BX, num_warps=4, **KW)
    return out
