"""fast_recavsr_core: optimized ReCaVSR streaming engine for Blackwell sm_120 (RTX 5070).

Same model, same int8 ConvRot weights, same streaming semantics as recavsr/session.py's VideoStream/DecoderStream
(kernels="fast"); only the execution changes:

  1. LQ prep on the GPU: uint8 frames are uploaded (7 MB instead of a 118 MB float32 tensor) and bilinear-resized on
     the GPU. 2x bilinear weights are 0.25/0.75, so the result is bit-identical to the CPU path.
  2. LQ projection (two causal 4x3x3 Conv3d, 3.3 TFLOP per block, 16 % of the baseline): a Triton channels-last
     implicit-GEMM conv with fp16 tensor-core accumulation promoted to fp32 every 4 K-tiles (107 TF vs 63 TF for cuDNN
     bf16, and 2.6x more precise than bf16 inputs). The bf16 weights are re-laid out in place to channels_last_3d (the
     module stays usable, no extra VRAM) and converted to fp16 in registers.
  3. Fused QKV: to_q/to_k/to_v int8 ConvRot weights concatenated into one [9216, 3072] buffer (the modules keep views of
     it, no extra VRAM): one activation rotate+quantize and one wider GEMM instead of three.
  4. Self-attention (Sage-style): a pre-pass applies the temporal RoPE once per key (the reference kernel re-rotates
     every key in every query tile), and quantizes Q and K per token/head to int8; V goes to fp16. The windowed kernel
     then runs QK^T on int8 tensor cores (exact int32 accumulation) and PV with fp16 accumulation per 64-key tile,
     promoted into an fp32 accumulator.
  5. FlashDecoder in fp16 (linear weights pre-cast once instead of an fp32->bf16 cast per call) with cuBLAS fp16
     accumulation (117 vs 68 TF; fp16 operands are more precise than the reference's bf16 ones).

What already was optimal and is kept: comfy-kitchen's int8 ConvRot cutlass GEMMs (~215 TOPS, above our Triton FP8
fp16-acc 188 TFLOPS and Triton int8 160 TOPS), its fused adaln / rope / gated-residual epilogues, the fixed-timestep
modulation and cross-attention K/V computed once per video (recavsr.dit.Conditioning).
"""
import dataclasses

import numpy as np
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

import offload
import layers as L
from layers import QuantizedTensor
from recavsr.cache import KVCache, ROPE_WINDOW, RollingRoPE
from recavsr.dit import BODY_LATENTS, PATCH, PREFIX_LATENTS, ROUTER, Conditioning
from recavsr.session import STRIDE, WINDOW, DecoderStream

ck = L.ck
LOG2E = 1.4426950408889634

# Set by hybrid_recavsr.py before the engine is built
NO_ANCHOR = False            # strip periodic anchor planes from ROUTER["actions"] (~39.1 dB, -0.35-0.52 GB VRAM at 2.5x)
NVFP4_FFN_BLOCKS = ()        # in-place Blackwell NVFP4 FFN on selected gentle blocks (e.g. GENTLE_12 -> ~39.96 dB at 2.5x)
RESIDENT = 30                # transformer blocks whose weights and KV history stay on the card; the others wait in normal memory
#                              (offload.py: same picture, less GPU memory, slower)
MID_WINDOW = None            # optional (wh, ww) spatial attention window for middle blocks 6..23 (e.g. (14, 22))
GENTLE_12 = (2, 3, 4, 8, 9, 11, 12, 13, 14, 16, 22, 23)
GENTLE_20 = tuple(i for i in range(30) if i not in (0, 1, 5, 19, 24, 25, 26, 27, 28, 29))
_ANCHOR_MAP = {"recent_2_anchor": "recent_2", "recent_4_anchor": "recent_4", "anchor": "none"}


# ===================================================================================== 1. LQ prep on the GPU
def prepare_block_gpu(frames, valid, block, size, device):
    """Same as recavsr.session.prepare_block (torch bilinear path), computed on the GPU from uint8 frames: a CUDA
    tensor (already resident, no upload) or a numpy array (pageable upload). Stays 8-bit (1/4 of the memory, the values are
    whole numbers anyway); the engine turns what it needs into [-1, 1] (as_float)."""
    if isinstance(frames, torch.Tensor) and frames.is_cuda:
        x = frames[:valid]
    else:
        x = torch.from_numpy(np.ascontiguousarray(frames[:valid])).to(device, non_blocking=True)
    x = torch.cat([F.interpolate(y.permute(0, 3, 1, 2).float(), size=size, mode="bilinear", align_corners=False).round_().to(torch.uint8)
                   for y in x.split(4)])
    x = x.permute(1, 0, 2, 3).unsqueeze(0)
    if valid < block:
        x = torch.cat((x, x[:, :, -1:].expand(-1, -1, block - valid, -1, -1)), 2)
    ph, pw = (-size[0]) % STRIDE, (-size[1]) % STRIDE
    for dim, p, n in ((4, pw, size[1]), (3, ph, size[0])):                    # reflected (a side shorter than its padding: repeated)
        if p:
            x = torch.cat((x, x.index_select(dim, torch.tensor([n - 2 - k if p < n else n - 1 for k in range(p)], device=x.device))), dim)
    return x.contiguous()


def as_float(x):
    """the engine's input range from the 8-bit block"""
    return x.float().div_(127.5).sub_(1.0) if x.dtype == torch.uint8 else x


# ===================================================================================== 2. LQ projection convs
@triton.jit
def _conv3d_cl_kernel(X, Wt, Bias, Y, M, Hi, Wi, Ho, Wo, Cin: tl.constexpr, Cout: tl.constexpr, KT: tl.constexpr,
                      KS: tl.constexpr, ST: tl.constexpr, SS: tl.constexpr, PAD: tl.constexpr, BM: tl.constexpr,
                      BN: tl.constexpr, BK: tl.constexpr, PROM: tl.constexpr, GM: tl.constexpr):
    """Channels-last implicit-GEMM Conv3d. X (Ti,Hi,Wi,Cin) fp16; Wt (Cout, KT*KS*KS*Cin) fp16 (channels_last_3d
    weight); Y (To,Ho,Wo,Cout) bf16 = conv + bias. fp16 MMA accumulation, promoted to fp32 every PROM K-tiles."""
    pid = tl.program_id(0)
    npm = tl.cdiv(M, BM)
    npn: tl.constexpr = Cout // BN
    gid = pid // (GM * npn)
    fm = gid * GM
    gs = min(npm - fm, GM)
    pm = fm + (pid % (GM * npn)) % gs
    pn = (pid % (GM * npn)) // gs
    offs_m = pm * BM + tl.arange(0, BM)
    mmask = offs_m < M
    HWo = Ho * Wo
    t_i = offs_m // HWo
    y_i = (offs_m % HWo) // Wo * SS - PAD
    x_i = offs_m % Wo * SS - PAD
    row = ((t_i * ST) * Hi + y_i) * Wi + x_i  # first-tap input pixel (int32; <2^31 elements asserted by caller)
    offs_n = pn * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    KC: tl.constexpr = Cin // BK
    KTOT: tl.constexpr = KT * KS * KS * Cin
    NK: tl.constexpr = KT * KS * KS * KC
    a_base = X + row[:, None] * Cin + offs_k[None, :]
    w_base = Wt + offs_n[None, :] * KTOT + offs_k[:, None]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    part = tl.zeros((BM, BN), dtype=tl.float16)
    for kk in range(NK):
        tap = kk // KC
        c0 = (kk % KC) * BK
        dt = tap // (KS * KS)
        dy = (tap // KS) % KS
        dx = tap % KS
        yy = y_i + dy
        xx = x_i + dx
        am = mmask & (xx >= 0) & (xx < Wi) & (yy >= 0) & (yy < Hi)
        a = tl.load(a_base + ((dt * Hi + dy) * Wi + dx) * Cin + c0, mask=am[:, None], other=0.0)
        b = tl.load(w_base + tap * Cin + c0)
        part = tl.dot(a, b, part, out_dtype=tl.float16)
        if kk % PROM == PROM - 1:
            acc += part.to(tl.float32)
            part = tl.zeros((BM, BN), dtype=tl.float16)
    out = acc + tl.load(Bias + offs_n).to(tl.float32)[None, :]
    tl.store(Y + offs_m[:, None].to(tl.int64) * Cout + offs_n[None, :], out.to(Y.dtype.element_ty), mask=mmask[:, None])


@triton.jit
def _rms_silu_kernel(X, Wn, Y, C: tl.constexpr, BC: tl.constexpr, EPS: tl.constexpr):
    """Per-row (pixel) RMSNorm over channels * weight, then SiLU; fp32 math."""
    row = tl.program_id(0).to(tl.int64)
    c = tl.arange(0, BC)
    m = c < C
    x = tl.load(X + row * C + c, mask=m, other=0.0).to(tl.float32)
    r = tl.rsqrt(tl.sum(x * x, 0) / C + EPS)
    y = x * r * tl.load(Wn + c, mask=m, other=0.0)
    y = y / (1.0 + tl.exp(-y))
    tl.store(Y + row * C + c, y.to(Y.dtype.element_ty), mask=m)


def rms_silu(x, weight, eps, out_dtype):
    C = x.shape[-1]
    y = torch.empty(x.shape, device=x.device, dtype=out_dtype)
    _rms_silu_kernel[(x.numel() // C,)](x, weight, y, C, triton.next_power_of_2(C), eps, num_warps=8)
    return y


@triton.jit
def _gelu_tanh_amax_kernel(X, AMAX, N, BS: tl.constexpr):
    """In-place gelu_tanh + global absmax in one DRAM pass (bit-identical to F.gelu(..., approximate='tanh') + amax)."""
    pid = tl.program_id(0)
    offs = pid * BS + tl.arange(0, BS)
    m = offs < N
    x = tl.load(X + offs, mask=m, other=0.0).to(tl.float32)
    z = 0.7978845608028654 * (x + 0.044715 * x * x * x)
    y = (x * tl.sigmoid(2.0 * z)).to(X.dtype.element_ty)
    tl.store(X + offs, y, mask=m)
    tl.atomic_max(AMAX, tl.max(tl.abs(y.to(tl.float32)), 0))


_AMAX = {}                   # one reused float per device: each block reads it before the next block clears it


def _gelu_tanh_amax_inplace(x):
    """Mutates contiguous x in-place with gelu_tanh and returns scalar float32 absmax (0.0 max error vs torch)."""
    amax = _AMAX.get(x.device)
    if amax is None: amax = _AMAX[x.device] = torch.zeros(1, device=x.device, dtype=torch.float32)
    else: amax.zero_()
    n = x.numel()
    _gelu_tanh_amax_kernel[(triton.cdiv(n, 2048),)](x, amax, n, 2048, num_warps=8)
    return amax[0]


class _CausalConvCL:
    """Strided causal Conv3d over a streamed video in channels-last (T, H, W, C) layout: the same chunk/history logic
    as recavsr.dit.causal_conv (first frame replicated backwards in time)."""

    BM, BN, BK, PROM, GM, WARPS, STAGES = 128, 128, 64, 4, 8, 8, 4  # 92 / 87 TF on conv1 / conv2 (cuDNN bf16: 58 / 32)

    def __init__(self, conv):
        w = conv.weight
        assert not isinstance(w, QuantizedTensor) and w.is_cuda
        if w.dtype != torch.float16 or not w.is_contiguous(memory_format=torch.channels_last_3d):
            # in place and same bytes as bf16: fp16 channels_last_3d (the layer still works, it casts per call)
            conv.weight.data = w.data.to(torch.float16).contiguous(memory_format=torch.channels_last_3d)
        self.w = conv.weight.data
        self.b = conv.bias.data.float().contiguous()
        self.Cout, self.Cin, self.KT, self.KS, _ = self.w.shape
        self.ST, self.SS = conv.stride[0], conv.stride[1]
        self.PAD = conv.padding[1]
        assert self.Cin % self.BK == 0 and self.Cout % self.BN == 0 and (self.KT * self.KS * self.KS * self.Cin // self.BK) % self.PROM == 0
        self.history, self.seen = None, 0

    def _conv(self, x):
        T, Hi, Wi, Cin = x.shape
        To = (T - self.KT) // self.ST + 1
        Ho = (Hi + 2 * self.PAD - self.KS) // self.SS + 1
        Wo = (Wi + 2 * self.PAD - self.KS) // self.SS + 1
        y = torch.empty((To, Ho, Wo, self.Cout), device=x.device, dtype=torch.bfloat16)
        M = To * Ho * Wo
        assert x.numel() < 2**31 and y.numel() < 2**31
        grid = (triton.cdiv(M, self.BM) * (self.Cout // self.BN),)
        _conv3d_cl_kernel[grid](x, self.w, self.b, y, M, Hi, Wi, Ho, Wo, Cin, self.Cout, self.KT, self.KS, self.ST,
                                self.SS, self.PAD, self.BM, self.BN, self.BK, self.PROM, self.GM, num_warps=self.WARPS,
                                num_stages=self.STAGES)
        return y

    def __call__(self, x):
        kernel, stride = self.KT, self.ST
        next_end = -(-self.seen // stride) * stride
        last_end = (self.seen + x.shape[0] - 1) // stride * stride
        if self.history is None:
            combined, start = x, self.seen
        else:
            combined, start = torch.cat((self.history, x), 0), self.seen - self.history.shape[0]
        needed = next_end - (kernel - 1)
        inp = combined[max(needed, 0) - start:last_end - start + 1]
        if needed < 0:
            inp = torch.cat((combined[:1].expand(-needed, -1, -1, -1), inp), 0)
        self.history = combined[-(kernel - 1):].clone()
        self.seen += x.shape[0]
        return self._conv(inp.contiguous()) if last_end >= next_end else None


@triton.jit
def _wino_out_kernel(Mi, Bias, Y, NT, TW, Ho, Wo, Cout: tl.constexpr, BT: tl.constexpr, BC: tl.constexpr):
    """y[2ty+r, 2tx+s] = sum_ij AT[r,i] AT[s,j] M_ij + bias; A^T = [[1,1,1,0],[0,1,-1,-1]]"""
    t = tl.program_id(0) * BT + tl.arange(0, BT)
    tm = t < NT
    c = tl.program_id(1) * BC + tl.arange(0, BC)
    ty = t // TW
    tx = t % TW
    base = Mi + t[:, None].to(tl.int64) * Cout + c[None, :]
    S = NT * Cout
    m = tm[:, None]
    # rows of M (4 x 4) combined along j first: r_i = (row i of M) @ A  -> two values per row
    q0 = tl.zeros((BT, BC), dtype=tl.float32); q1 = tl.zeros((BT, BC), dtype=tl.float32)
    q2 = tl.zeros((BT, BC), dtype=tl.float32); q3 = tl.zeros((BT, BC), dtype=tl.float32)
    for i in tl.static_range(4):
        m0 = tl.load(base + (4 * i + 0) * S, mask=m, other=0.0)
        m1 = tl.load(base + (4 * i + 1) * S, mask=m, other=0.0)
        m2 = tl.load(base + (4 * i + 2) * S, mask=m, other=0.0)
        m3 = tl.load(base + (4 * i + 3) * S, mask=m, other=0.0)
        c0 = m0 + m1 + m2
        c1 = m1 - m2 - m3
        if i == 0:
            q0 += c0; q1 += c1
        elif i == 1:
            q0 += c0; q1 += c1; q2 += c0; q3 += c1
        elif i == 2:
            q0 += c0; q1 += c1; q2 -= c0; q3 -= c1
        else:
            q2 -= c0; q3 -= c1
    b = tl.load(Bias + c).to(tl.float32)[None, :]
    yy = 2 * ty; xx = 2 * tx
    for r in tl.static_range(2):
        for s in tl.static_range(2):
            v = (q0 if s == 0 else q1) if r == 0 else (q2 if s == 0 else q3)
            py = yy + r; px = xx + s
            ok = m & ((py < Ho) & (px < Wo))[:, None]
            tl.store(Y + ((py * Wo + px)[:, None]).to(tl.int64) * Cout + c[None, :], (v + b).to(Y.dtype.element_ty), mask=ok)

@triton.jit
def _ld(base, yy, xx, tm, Hi, Wi, Cin: tl.constexpr):
    m = (tm & (yy >= 0) & (yy < Hi) & (xx >= 0) & (xx < Wi))[:, None]
    return tl.load(base + ((yy * Wi + xx) * Cin)[:, None], mask=m, other=0.0).to(tl.float32)

@triton.jit
def _st(out, off, v, tm):
    tl.store(out + off, v.to(tl.float16), mask=tm[:, None])

@triton.jit
def _wino_in_kernel(X, V, f, slot, Hi, Wi, TW, NT, Cin: tl.constexpr, BT: tl.constexpr, BC: tl.constexpr):
    """V[ij, slot, t, c] = (B^T d B)_ij of frame f's 4x4 input tile t (stride 2, 1-pixel zero pad), fp16"""
    t = tl.program_id(0) * BT + tl.arange(0, BT)
    tm = t < NT
    c = tl.program_id(1) * BC + tl.arange(0, BC)
    y0 = 2 * (t // TW) - 1
    x0 = 2 * (t % TW) - 1
    base = X + c[None, :]                                    # X = frame f (a view)
    S = NT * Cin
    out = V + (slot * NT + t[:, None]).to(tl.int64) * Cin + c[None, :]
    d00 = _ld(base, y0 + 0, x0 + 0, tm, Hi, Wi, Cin)
    d01 = _ld(base, y0 + 0, x0 + 1, tm, Hi, Wi, Cin)
    d02 = _ld(base, y0 + 0, x0 + 2, tm, Hi, Wi, Cin)
    d03 = _ld(base, y0 + 0, x0 + 3, tm, Hi, Wi, Cin)
    d10 = _ld(base, y0 + 1, x0 + 0, tm, Hi, Wi, Cin)
    d11 = _ld(base, y0 + 1, x0 + 1, tm, Hi, Wi, Cin)
    d12 = _ld(base, y0 + 1, x0 + 2, tm, Hi, Wi, Cin)
    d13 = _ld(base, y0 + 1, x0 + 3, tm, Hi, Wi, Cin)
    d20 = _ld(base, y0 + 2, x0 + 0, tm, Hi, Wi, Cin)
    d21 = _ld(base, y0 + 2, x0 + 1, tm, Hi, Wi, Cin)
    d22 = _ld(base, y0 + 2, x0 + 2, tm, Hi, Wi, Cin)
    d23 = _ld(base, y0 + 2, x0 + 3, tm, Hi, Wi, Cin)
    d30 = _ld(base, y0 + 3, x0 + 0, tm, Hi, Wi, Cin)
    d31 = _ld(base, y0 + 3, x0 + 1, tm, Hi, Wi, Cin)
    d32 = _ld(base, y0 + 3, x0 + 2, tm, Hi, Wi, Cin)
    d33 = _ld(base, y0 + 3, x0 + 3, tm, Hi, Wi, Cin)
    e00 = d00 - d02; e01 = d01 + d02; e02 = d02 - d01; e03 = d01 - d03
    e10 = d10 - d12; e11 = d11 + d12; e12 = d12 - d11; e13 = d11 - d13
    e20 = d20 - d22; e21 = d21 + d22; e22 = d22 - d21; e23 = d21 - d23
    e30 = d30 - d32; e31 = d31 + d32; e32 = d32 - d31; e33 = d31 - d33
    _st(out, 0 * 4 * S, e00 - e20, tm)
    _st(out, 4 * 4 * S, e10 + e20, tm)
    _st(out, 8 * 4 * S, e20 - e10, tm)
    _st(out, 12 * 4 * S, e10 - e30, tm)
    _st(out, 1 * 4 * S, e01 - e21, tm)
    _st(out, 5 * 4 * S, e11 + e21, tm)
    _st(out, 9 * 4 * S, e21 - e11, tm)
    _st(out, 13 * 4 * S, e11 - e31, tm)
    _st(out, 2 * 4 * S, e02 - e22, tm)
    _st(out, 6 * 4 * S, e12 + e22, tm)
    _st(out, 10 * 4 * S, e22 - e12, tm)
    _st(out, 14 * 4 * S, e12 - e32, tm)
    _st(out, 3 * 4 * S, e03 - e23, tm)
    _st(out, 7 * 4 * S, e13 + e23, tm)
    _st(out, 11 * 4 * S, e23 - e13, tm)
    _st(out, 15 * 4 * S, e13 - e33, tm)

@triton.jit
def _wino_vgemm_kernel(V, U, Mout, NT, t0, Cin: tl.constexpr, Cout: tl.constexpr, KT: tl.constexpr,
                       BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, PROM: tl.constexpr, GM: tl.constexpr):
    pid = tl.program_id(0)
    ij = tl.program_id(1)
    npm = tl.cdiv(NT, BM)
    npn: tl.constexpr = Cout // BN
    gid = pid // (GM * npn)
    fm = gid * GM
    gs = min(npm - fm, GM)
    pm = fm + (pid % (GM * npn)) % gs
    pn = (pid % (GM * npn)) // gs
    offs_m = pm * BM + tl.arange(0, BM)
    mmask = offs_m < NT
    rows = tl.minimum(offs_m, NT - 1)
    offs_n = pn * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    KC: tl.constexpr = Cin // BK
    NK: tl.constexpr = KT * KC
    u_base = U + ij.to(tl.int64) * (KT * Cin * Cout) + offs_k[:, None] * Cout + offs_n[None, :]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    part = tl.zeros((BM, BN), dtype=tl.float16)
    for kk in range(NK):
        dt = kk // KC
        c0 = (kk % KC) * BK
        slot = (t0 + dt) % 4
        a = tl.load(V + ((ij * 4 + slot) * NT + rows[:, None]).to(tl.int64) * Cin + c0 + offs_k[None, :])
        b = tl.load(u_base + (dt * Cin + c0) * Cout)
        part = tl.dot(a, b, part, out_dtype=tl.float16)
        if kk % PROM == PROM - 1:
            acc += part.to(tl.float32)
            part = tl.zeros((BM, BN), dtype=tl.float16)
    o = Mout + (ij * NT + offs_m[:, None]).to(tl.int64) * Cout + offs_n[None, :]
    tl.store(o, acc.to(Mout.dtype.element_ty), mask=mmask[:, None])


class _CausalConvCLWino(_CausalConvCL):
    """conv1 of the LQ projection (4x3x3, stride (2,1,1), pad 1) as Winograd F(2x2, 3x3), 2026-12-16: 2.25x fewer
    multiplies. Per frame, the 16 transformed 4x4 input tiles go to a 4-slot ring (V, fp16); per output frame 16 GEMMs
    V_ij @ U_ij (U = G g G^T, fp16, made once) with fp16 MMA promoted to fp32 every K-tile, M in fp32, then
    y = A^T M A + bias. Error vs fp32 = the direct kernel's (1.6e-3 relative); conv1 21.7 -> 11.8 ms per call.
    V + M are ~0.27 GB at 1472x828 during the call."""

    WBM, WBN, WWARPS, WSTAGES = 64, 128, 4, 3

    def __init__(self, conv):
        if getattr(conv, "_U", None) is not None:               # made before: the plain weight is gone
            self.__dict__.update(conv._wino); self.U = conv._U; return
        super().__init__(conv)
        assert self.KS == 3 and self.SS == 1 and self.PAD == 1 and self.Cout % self.WBN == 0
        G = torch.tensor([[1, 0, 0], [.5, .5, .5], [.5, -.5, .5], [0, 0, 1]], dtype=torch.float32, device=self.w.device)
        U = torch.einsum("ia,octab,jb->ijtco", G, self.w.float(), G)             # (4, 4, KT, Cin, Cout)
        self.U = conv._U = U.reshape(16, self.KT * self.Cin, self.Cout).to(torch.float16).contiguous()
        self.w = conv.weight = None                             # only its transformed form is used from here on (108 MB)
        conv._wino = {k: v for k, v in vars(self).items() if k != "U"}

    def _conv(self, x):
        T, Hi, Wi, Cin = x.shape
        To = (T - self.KT) // self.ST + 1
        TH, TW = (Hi + 1) // 2, (Wi + 1) // 2
        NT = TH * TW
        y = torch.empty((To, Hi, Wi, self.Cout), device=x.device, dtype=torch.bfloat16)
        # V and M are per call (back to the caching allocator after it, for the rest of the step)
        M = torch.empty((16, NT, self.Cout), device=x.device, dtype=torch.float32)
        V = torch.empty((16, 4, NT, Cin), device=x.device, dtype=torch.float16)
        assert M.numel() < 2**31 and V.numel() < 2**31
        grid = (triton.cdiv(NT, self.WBM) * (self.Cout // self.WBN), 16)
        done = 0
        for o in range(To):
            while done < o * self.ST + self.KT:                  # input transform of each frame, once
                _wino_in_kernel[(triton.cdiv(NT, 32), Cin // 64)](x[done], V, 0, done % 4, Hi, Wi, TW, NT, Cin,
                                                                  32, 64, num_warps=4)
                done += 1
            _wino_vgemm_kernel[grid](V, self.U, M, NT, o * self.ST, Cin, self.Cout, self.KT, self.WBM,
                                     self.WBN, 64, 1, self.GM, num_warps=self.WWARPS, num_stages=self.WSTAGES)
            _wino_out_kernel[(triton.cdiv(NT, 32), self.Cout // 128)](M, self.b, y[o], NT, TW, Hi, Wi, self.Cout,
                                                                      32, 128, num_warps=4)
        return y


class FastLQProj:
    """recavsr.dit.LQProj on channels-last tensors: pixel unshuffle -> conv1 -> RMS+SiLU -> conv2 -> RMS+SiLU ->
    out_proj (int8 ConvRot linear, unchanged)."""

    def __init__(self, lq_proj):
        self.m = lq_proj
        self.c1, self.c2 = _CausalConvCLWino(lq_proj.conv1), _CausalConvCL(lq_proj.conv2)
        self.c2.BM, self.c2.WARPS, self.c2.STAGES = 64, 4, 3    # conv2: 6.76 -> 6.23 ms, bit-identical (sweep 2026-12-16)
        self.n1 = lq_proj.norm1.weight.detach().float().reshape(-1).contiguous()
        self.n2 = lq_proj.norm2.weight.detach().float().reshape(-1).contiguous()
        self.e1, self.e2 = lq_proj.norm1.eps, lq_proj.norm2.eps

    chunk = 0               # frames per pass, 0 = all at once (causal along time: same tokens, smaller maps)

    def __call__(self, video):
        n = self.chunk or video.shape[2]
        out = [y for i in range(0, video.shape[2], n) if (y := self._pass(as_float(video[:, :, i:i + n]))) is not None]
        return out[0] if len(out) == 1 else torch.cat(out, 1)

    def _pass(self, video):
        _, c, t, h, w = video.shape
        # the reference feeds the block in bf16: round through bf16 (exact in fp16 afterwards) for parity
        x = video[0].to(torch.bfloat16).view(c, t, h // 16, 16, w // 16, 16).permute(1, 2, 4, 0, 3, 5)
        x = x.reshape(t, h // 16, w // 16, c * 256).to(torch.float16)
        y = self.c1(x)
        if y is None:
            return None
        y = self.c2(rms_silu(y, self.n1, self.e1, torch.float16))
        if y is None:
            return None
        y = rms_silu(y, self.n2, self.e2, torch.bfloat16)
        return self.m.out_proj(y.reshape(1, -1, y.shape[-1]))


# ===================================================================================== 4. int8 windowed attention
@triton.jit
def _qk_prep_kernel(HK, HV, CK, CV, TAB, POS, COS, SIN, K8, KSC, V16,
                    hk0, hk1, hv0, hv1, ck0, ck1, cv0, cv1,
                    SPAN: tl.constexpr, HEADS: tl.constexpr, D: tl.constexpr, TD: tl.constexpr, BT: tl.constexpr,
                    IS_Q: tl.constexpr, QSCALE: tl.constexpr):
    """Gather one plane's rows (history slot TAB>=0 from HK/HV, current plane -1-TAB from CK/CV), apply the temporal
    RoPE at position POS, scale (queries), quantize per (token, head) to int8; V -> fp16. Outputs are packed
    [planes * SPAN, HEADS, D]."""
    pid = tl.program_id(0)
    head = tl.program_id(1)
    row0 = pid * BT
    plane = row0 // SPAN
    src = tl.load(TAB + plane)
    pos = tl.load(POS + plane)
    r = tl.arange(0, BT)
    d = tl.arange(0, D)
    local = row0 - plane * SPAN + r
    if src >= 0:
        srow = (src * SPAN + local).to(tl.int64)
        k = tl.load(HK + srow[:, None] * hk0 + head * hk1 + d[None, :]).to(tl.float32)
        if not IS_Q:
            v = tl.load(HV + srow[:, None] * hv0 + head * hv1 + d[None, :])
    else:
        srow = ((-1 - src) * SPAN + local).to(tl.int64)
        k = tl.load(CK + srow[:, None] * ck0 + head * ck1 + d[None, :]).to(tl.float32)
        if not IS_Q:
            v = tl.load(CV + srow[:, None] * cv0 + head * cv1 + d[None, :])
    pair = tl.gather(k, tl.broadcast_to((d ^ 1)[None, :], (BT, D)), axis=1)
    c = tl.load(COS + pos * (TD // 2) + d // 2, mask=d < TD, other=1.0)
    s = tl.load(SIN + pos * (TD // 2) + d // 2, mask=d < TD, other=0.0)
    sign = tl.where(d % 2 == 0, -1.0, 1.0)
    k = k * c[None, :] + pair * (s * sign)[None, :]
    if IS_Q:
        k = k * QSCALE
    scale = tl.maximum(tl.max(tl.abs(k), 1), 1e-30) / 127.0
    q8 = tl.floor(k / scale[:, None] + 0.5)
    q8 = tl.minimum(tl.maximum(q8, -127.0), 127.0)
    orow = (row0 + r).to(tl.int64)
    tl.store(K8 + orow[:, None] * (HEADS * D) + head * D + d[None, :], q8.to(tl.int8))
    tl.store(KSC + orow * HEADS + head, scale)
    if not IS_Q:
        tl.store(V16 + orow[:, None] * (HEADS * D) + head * D + d[None, :], v.to(tl.float16))


@triton.jit
def _win_attn_i8_kernel(Q8, QS, K8, KS, V16, OUT, P,
                        HEIGHT: tl.constexpr, WIDTH: tl.constexpr, QT: tl.constexpr, HEADS: tl.constexpr,
                        D: tl.constexpr, WH: tl.constexpr, WW: tl.constexpr, BH: tl.constexpr, BW: tl.constexpr,
                        BT: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, ROWS: tl.constexpr, COLS: tl.constexpr):
    """Same visibility as recavsr's _paired_local (clamped spatial window over every listed plane), on pre-rotated
    int8 Q/K (scores in log2 units) and fp16 V. The key box is what the tile's clamped windows cover (at most
    ROWS x COLS; on the 26x46 grid with a 22x40 window almost every tile needs 22x40 of 25x46: 14 of 18 chunks).
    Per call as exact as before; 2026-12-16."""
    spatial_tile, temporal_tile, head = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    SPAN: tl.constexpr = HEIGHT * WIDTH
    y0 = spatial_tile // tl.cdiv(WIDTH, BW) * BH
    x0 = spatial_tile % tl.cdiv(WIDTH, BW) * BW
    r = tl.arange(0, BM)
    qt = temporal_tile * BT + r // (BH * BW)
    qy = y0 + r // BW % BH
    qx = x0 + r % BW
    good_q = (qt < QT) & (qy < HEIGHT) & (qx < WIDTH)
    qi = (qt * SPAN + qy * WIDTH + qx).to(tl.int64)
    d = tl.arange(0, D)
    q = tl.load(Q8 + qi[:, None] * (HEADS * D) + head * D + d[None, :], good_q[:, None], 0)
    qs = tl.load(QS + qi * HEADS + head, good_q, 0.0)
    top = tl.minimum(tl.maximum(qy - WH // 2, 0), HEIGHT - WH)
    left = tl.minimum(tl.maximum(qx - WW // 2, 0), WIDTH - WW)
    base_y = tl.minimum(tl.maximum(y0 - WH // 2, 0), HEIGHT - WH)
    base_x = tl.minimum(tl.maximum(x0 - WW // 2, 0), WIDTH - WW)
    last_y = tl.minimum(tl.maximum(tl.minimum(y0 + BH - 1, HEIGHT - 1) - WH // 2, 0), HEIGHT - WH)
    last_x = tl.minimum(tl.maximum(tl.minimum(x0 + BW - 1, WIDTH - 1) - WW // 2, 0), WIDTH - WW)
    nc = last_x - base_x + WW
    tot = (last_y - base_y + WH) * nc
    maximum = tl.full((BM,), -float("inf"), tl.float32)
    denominator = tl.full((BM,), 0, tl.float32)
    acc = tl.full((BM, D), 0, tl.float32)
    for plane in range(P):
        for chunk in range(tl.cdiv(tot, BN)):
            p = chunk * BN + tl.arange(0, BN)
            ky, kx = base_y + p // nc, base_x + p % nc
            good_k = p < tot
            ki = (plane * SPAN + ky * WIDTH + kx).to(tl.int64)
            k = tl.load(K8 + ki[None, :] * (HEADS * D) + head * D + d[:, None], good_k[None, :], 0)
            ks = tl.load(KS + ki * HEADS + head, good_k, 0.0)
            score = tl.dot(q, k).to(tl.float32) * qs[:, None] * ks[None, :]
            allowed = (good_q[:, None] & good_k[None, :]
                       & (ky[None, :] >= top[:, None]) & (ky[None, :] < top[:, None] + WH)
                       & (kx[None, :] >= left[:, None]) & (kx[None, :] < left[:, None] + WW))
            score = tl.where(allowed, score, -float("inf"))
            next_max = tl.maximum(maximum, tl.max(score, 1))
            safe_max = tl.where(next_max == -float("inf"), 0.0, next_max)
            prob = tl.exp2(score - safe_max[:, None])
            correction = tl.exp2(maximum - safe_max)
            v = tl.load(V16 + ki[:, None] * (HEADS * D) + head * D + d[None, :], good_k[:, None], 0.0)
            pv = tl.dot(prob.to(tl.float16), v, out_dtype=tl.float16)
            acc = acc * correction[:, None] + pv.to(tl.float32)
            denominator = denominator * correction + tl.sum(prob, 1)
            maximum = next_max
    out = acc / tl.maximum(denominator[:, None], 1e-20)
    tl.store(OUT + (qi[:, None] * HEADS + head) * D + d[None, :], out.to(OUT.dtype.element_ty), good_q[:, None])


ATTN_TILE = dict(BH=4, BW=8, BT=2, BN=64, warps=4, stages=2)  # 2.12 ms vs 2.40 for 8x8x2 (P=6 planes, 30x40 grid)


def _row_block(span):
    bt = 16
    while span % bt:
        bt //= 2
    return bt


# ===================================================================================== 5b. decoder refinement attention
@triton.jit
def _dec_local_acc16_kernel(Q, K, V, OUT, HEIGHT: tl.constexpr, WIDTH: tl.constexpr, HQ: tl.constexpr, HK: tl.constexpr,
                            D: tl.constexpr, WH: tl.constexpr, WW: tl.constexpr, COLS: tl.constexpr, QF: tl.constexpr,
                            NF: tl.constexpr, Q_OFFSET: tl.constexpr, TW: tl.constexpr, R: tl.constexpr,
                            BH: tl.constexpr, BW: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
                            ACC16: tl.constexpr = True):
    """recavsr.flashdecoder._local_forward (block-causal groups, windowed GQA) with the PV product accumulated in fp16
    per 64-key tile and promoted to fp32 (2x MMA rate on GeForce Blackwell); QK^T keeps fp32 accumulation.
    ACC16=False keeps fp32 PV accumulation (used for the backbone's R=1 call, which replaces ck.window_attention)."""
    n: tl.constexpr = HEIGHT * WIDTH
    tile_y, tile_x, bh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    qt = tile_y // tl.cdiv(HEIGHT, BH)
    tile_y = tile_y % tl.cdiv(HEIGHT, BH)
    batch, head = bh // HQ, bh % HQ
    kv_head = head // (HQ // HK)
    row = tl.arange(0, BM)
    qy, qx = tile_y * BH + row // BW, tile_x * BW + row % BW
    qi = qt * n + qy * WIDTH + qx
    valid_q = (qy < HEIGHT) & (qx < WIDTH)
    d = tl.arange(0, D)
    q = tl.load(Q + ((batch * HQ + head) * QF * n + qi[:, None]) * D + d[None, :], valid_q[:, None], 0)
    acc = tl.full((BM, D), 0, tl.float32)
    maximum = tl.full((BM,), -float("inf"), tl.float32)
    denominator = tl.full((BM,), 0, tl.float32)
    scale: tl.constexpr = D**-0.5 * 1.4426950408889634
    rows: tl.constexpr = min(WH + BH - 1, HEIGHT)
    for source in tl.static_range(TW * R):
        plane = ((qt + Q_OFFSET) // R - TW + 1) * R + source
        valid_plane = (plane >= 0) & (plane < NF)
        if valid_plane:
            top, left = tl.maximum(tile_y * BH - WH // 2, 0), tl.maximum(tile_x * BW - WW // 2, 0)
            for offset in range(tl.cdiv(rows * COLS, BN)):
                p = offset * BN + tl.arange(0, BN)
                ky, kx = top + p // COLS, left + p % COLS
                valid_k = (p < rows * COLS) & (ky >= 0) & (ky < HEIGHT) & (kx >= 0) & (kx < WIDTH) & valid_plane
                ki = plane * n + ky * WIDTH + kx
                k = tl.load(K + ((batch * HK + kv_head) * NF * n + ki[None, :]) * D + d[:, None], valid_k[None, :], 0)
                scores = tl.dot(q, k).to(tl.float32) * scale
                allowed = (valid_k[None, :]
                           & (ky[None, :] >= qy[:, None] - WH // 2) & (ky[None, :] < qy[:, None] + WH // 2)
                           & (kx[None, :] >= qx[:, None] - WW // 2) & (kx[None, :] < qx[:, None] + WW // 2))
                scores = tl.where(allowed, scores, -float("inf"))
                new_max = tl.maximum(maximum, tl.max(scores, 1))
                safe_max = tl.where(new_max == -float("inf"), 0.0, new_max)
                probabilities = tl.exp2(scores - safe_max[:, None])
                correction = tl.exp2(maximum - safe_max)
                v = tl.load(V + ((batch * HK + kv_head) * NF * n + ki[:, None]) * D + d[None, :], valid_k[:, None], 0)
                if ACC16:
                    pv = tl.dot(probabilities.to(tl.float16), v, out_dtype=tl.float16).to(tl.float32)
                else:
                    pv = tl.dot(probabilities.to(tl.float16), v)
                acc = acc * correction[:, None] + pv
                denominator = denominator * correction + tl.sum(probabilities, 1)
                maximum = new_max
    tl.store(OUT + ((batch * HQ + head) * QF * n + qi[:, None]) * D + d[None, :], acc / denominator[:, None], valid_q[:, None])


@triton.jit
def _dec_hg_kernel(Q, K, V, OUT, HEIGHT: tl.constexpr, WIDTH: tl.constexpr, HQ: tl.constexpr, HK: tl.constexpr,
                   D: tl.constexpr, WH: tl.constexpr, WW: tl.constexpr, QF: tl.constexpr, NF: tl.constexpr,
                   Q_OFFSET: tl.constexpr, TW: tl.constexpr, R: tl.constexpr, GH: tl.constexpr, BT: tl.constexpr,
                   BH: tl.constexpr, BW: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, ACC16: tl.constexpr):
    """_dec_local_acc16_kernel with GH query heads (those of one KV head) x BT query frames (they share
    (qt + Q_OFFSET) // R, so the same key planes) x BH x BW positions per tile, so all of them use each loaded key tile;
    the key halo is cut to the window's exact extent and clamped at the frame border. 2026-12-16:
    frames -13%, heads + exact halo another -6% of the decoder; per call as exact as the old kernel; 66-68 dB after the
    decoder's frame caches = the rounding level."""
    n: tl.constexpr = HEIGHT * WIDTH
    S: tl.constexpr = BH * BW
    pid0, tile_x, bk = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    tg = pid0 // tl.cdiv(HEIGHT, BH)
    tile_y = pid0 % tl.cdiv(HEIGHT, BH)
    batch, kv_head = bk // HK, bk % HK
    row = tl.arange(0, BM)
    head = kv_head * GH + row // (BT * S)
    r2 = row % (BT * S)
    qt = tg * BT + r2 // S
    qy, qx = tile_y * BH + (r2 % S) // BW, tile_x * BW + (r2 % S) % BW
    qi = qt * n + qy * WIDTH + qx
    valid_q = (qy < HEIGHT) & (qx < WIDTH)
    d = tl.arange(0, D)
    qptr = ((batch * HQ + head) * QF * n + qi)[:, None] * D + d[None, :]
    q = tl.load(Q + qptr, valid_q[:, None], 0)
    acc = tl.full((BM, D), 0, tl.float32)
    maximum = tl.full((BM,), -float("inf"), tl.float32)
    denominator = tl.full((BM,), 0, tl.float32)
    scale: tl.constexpr = D**-0.5 * 1.4426950408889634
    y0, x0 = tile_y * BH, tile_x * BW
    top, bot = tl.maximum(y0 - WH // 2, 0), tl.minimum(y0 + BH - 2 + WH // 2, HEIGHT - 1)
    left, right = tl.maximum(x0 - WW // 2, 0), tl.minimum(x0 + BW - 2 + WW // 2, WIDTH - 1)
    nc = right - left + 1
    tot = (bot - top + 1) * nc
    group = (tg * BT + Q_OFFSET) // R
    for source in tl.static_range(TW * R):
        plane = (group - TW + 1) * R + source
        if (plane >= 0) & (plane < NF):
            for offset in range(tl.cdiv(tot, BN)):
                p = offset * BN + tl.arange(0, BN)
                ky, kx = top + p // nc, left + p % nc
                valid_k = p < tot
                ki = plane * n + ky * WIDTH + kx
                k = tl.load(K + ((batch * HK + kv_head) * NF * n + ki[None, :]) * D + d[:, None], valid_k[None, :], 0)
                scores = tl.dot(q, k).to(tl.float32) * scale
                allowed = (valid_k[None, :]
                           & (ky[None, :] >= qy[:, None] - WH // 2) & (ky[None, :] < qy[:, None] + WH // 2)
                           & (kx[None, :] >= qx[:, None] - WW // 2) & (kx[None, :] < qx[:, None] + WW // 2))
                scores = tl.where(allowed, scores, -float("inf"))
                new_max = tl.maximum(maximum, tl.max(scores, 1))
                safe_max = tl.where(new_max == -float("inf"), 0.0, new_max)
                probabilities = tl.exp2(scores - safe_max[:, None])
                correction = tl.exp2(maximum - safe_max)
                v = tl.load(V + ((batch * HK + kv_head) * NF * n + ki[:, None]) * D + d[None, :], valid_k[:, None], 0)
                if ACC16:
                    pv = tl.dot(probabilities.to(tl.float16), v, out_dtype=tl.float16).to(tl.float32)
                else:
                    pv = tl.dot(probabilities.to(tl.float16), v)
                acc = acc * correction[:, None] + pv
                denominator = denominator * correction + tl.sum(probabilities, 1)
                maximum = new_max
    tl.store(OUT + qptr, acc / denominator[:, None], valid_q[:, None])




def _make_dec_local_attention(original):
    def local_attention(query, key, value, height, width, window, group_size, temporal_window, kernels="exact"):
        # group_size == 1 is the backbone: the reference "fast" path is ck.window_attention(clamp=False), i.e. the same
        # cut-off [q - w/2, q + w/2) window as _local_forward (max |diff| 1.95e-3 = the exact kernel's own distance)
        backbone = group_size == 1 and kernels == "fast"
        if not (query.is_cuda and query.dtype == torch.float16 and query.shape[-1] == 64 and (group_size > 1 or backbone)):
            return original(query, key, value, height, width, window, group_size, temporal_window, kernels)
        n = height * width
        qf, nf = query.shape[2] // n, key.shape[2] // n
        wh, ww = window
        q, k, v = query.contiguous(), key.contiguous(), value.contiguous()
        out = torch.empty_like(q)
        t, (bh, bw) = (4, (2, 2)) if group_size > 1 else (1, (2, 4))
        gh = q.shape[1] // k.shape[1]
        if not ((nf - qf) % group_size or qf % t or group_size % t or q.shape[1] % k.shape[1]):
            grid = (qf // t * triton.cdiv(height, bh), triton.cdiv(width, bw), k.shape[0] * k.shape[1])
            _dec_hg_kernel[grid](q, k, v, out, height, width, q.shape[1], k.shape[1], q.shape[-1], wh, ww, qf, nf,
                                 nf - qf, temporal_window, group_size, gh, t, bh, bw, gh * t * bh * bw, 64, group_size > 1,
                                 num_warps=4, num_stages=2)
            return out
        bh, bw = 4, 8
        grid = (qf * triton.cdiv(height, bh), triton.cdiv(width, bw), q.shape[0] * q.shape[1])
        _dec_local_acc16_kernel[grid](q, k, v, out, height, width, q.shape[1], k.shape[1], q.shape[-1], wh, ww,
                                      min(triton.next_power_of_2(ww + bw - 1), triton.next_power_of_2(width)),
                                      qf, nf, nf - qf, temporal_window, group_size, bh, bw, bh * bw, 64, group_size > 1,
                                      num_warps=4, num_stages=2)
        return out
    local_attention._fast = True
    return local_attention


# ===================================================================================== decoder block glue (2026-12-16)


@triton.jit
def _rms_cast_kernel(X, Wn, Y, C: tl.constexpr, EPS: tl.constexpr):
    """Y (fp16) = rms_norm(X.float(), C, Wn fp32, eps): attention_norm(x.float()).to(fp16) in one pass"""
    row = tl.program_id(0).to(tl.int64)
    c = tl.arange(0, C)
    x = tl.load(X + row * C + c).to(tl.float32)
    r = tl.rsqrt(tl.sum(x * x, 0) / C + EPS)
    tl.store(Y + row * C + c, (x * r * tl.load(Wn + c)).to(tl.float16))


@triton.jit
def _kv_norm_kernel(QKV, s_row, WK, WV, OK, OV, N, QD: tl.constexpr, G: tl.constexpr, D: tl.constexpr, EPS: tl.constexpr):
    """k/v heads of the fused projection: rms_norm(.float(), D) -> fp32 [B, G, N, D] (the layout the cache cat expects)"""
    row = tl.program_id(0)                       # token
    g = tl.program_id(1)                         # group
    which = tl.program_id(2)                     # 0 key, 1 value
    d = tl.arange(0, D)
    x = tl.load(QKV + row.to(tl.int64) * s_row + QD + which * G * D + g * D + d).to(tl.float32)
    r = tl.rsqrt(tl.sum(x * x, 0) / D + EPS)
    if which == 0:
        tl.store(OK + (g * N + row).to(tl.int64) * D + d, x * r * tl.load(WK + d))
    else:
        tl.store(OV + (g * N + row).to(tl.int64) * D + d, (x * r * tl.load(WV + d)).to(OV.dtype.element_ty))


@triton.jit
def _silu_mul_kernel(G, U, N, BS: tl.constexpr):
    """G <- (silu(G) rounded to fp16) * U, rounded to fp16: F.silu(g) * u in one pass"""
    offs = tl.program_id(0) * BS + tl.arange(0, BS)
    m = offs < N
    g = tl.load(G + offs, mask=m, other=0.0).to(tl.float32)
    s = (g / (1.0 + tl.exp(-g))).to(tl.float16).to(tl.float32)
    tl.store(G + offs, (s * tl.load(U + offs, mask=m, other=0.0).to(tl.float32)).to(tl.float16), mask=m)


def _rms_cast(x, norm):
    C = x.shape[-1]
    y = torch.empty(x.shape, device=x.device, dtype=torch.float16)
    _rms_cast_kernel[(x.numel() // C,)](x, norm.weight, y, C, norm.eps, num_warps=4)
    return y


def _dec_block_forward(original):
    def forward(self, x, cache, query_rope, key_rope, spec, dtype, kernels):
        a = self.attention
        if not (kernels == "fast" and x.dtype == torch.float16 and dtype == torch.float16 and x.shape[0] == 1
                and self.attention_norm.weight.dtype == torch.float32 and getattr(a, "_qkv", None) is not None):
            return original(self, x, cache, query_rope, key_rope, spec, dtype, kernels)
        b, n, dim = x.shape
        x = x.contiguous()
        qkv = F.linear(_rms_cast(x, self.attention_norm), *a._qkv)                 # [1, n, dim + 2 * G * D]
        G, D = a.groups, a.head_dim
        query = qkv[..., :dim].view(b, n, a.heads, D).transpose(1, 2)
        key = torch.empty((b, G, n, D), device=x.device, dtype=torch.float32)
        value = torch.empty_like(key, dtype=torch.float16)   # used only as fp16
        _kv_norm_kernel[(n, G, 2)](qkv, qkv.stride(1), a.key_norm.weight, a.value_norm.weight, key, value, n, dim, G, D,
                                   a.key_norm.eps, num_warps=1)
        if cache is not None:
            key = torch.cat((cache[0], key), dim=2)
            value = torch.cat((cache[1], value), dim=2)
        query = L.ck.apply_rope1(query.transpose(1, 2), query_rope[2]).transpose(1, 2)
        rotated = FD_rotate_pairs(key, *key_rope[:2]).to(query.dtype)
        import recavsr.flashdecoder as FD
        out = FD.local_attention(query, rotated, value.to(query.dtype), **spec, kernels=kernels)
        x = x + a.output(out.transpose(1, 2).reshape(b, n, -1))
        f = self.feed_forward
        h = _rms_cast(x, self.feed_forward_norm)
        g, u = f.gate(h), f.up(h)
        _silu_mul_kernel[(triton.cdiv(g.numel(), 2048),)](g, u, g.numel(), 2048, num_warps=4)
        return x + f.down(g), (key, value)
    forward._fast = True
    return forward


def _prepare_dec_glue(dec):
    import recavsr.flashdecoder as FD
    global FD_rotate_pairs
    FD_rotate_pairs = FD.rotate_pairs
    for mod in dec.modules():
        if isinstance(mod, FD.GroupedQueryAttention) and getattr(mod, "_qkv", None) is None:
            ws = [mod.query.weight, mod.key.weight, mod.value.weight]
            if all(w.dtype == torch.float16 for w in ws):
                bs = [mod.query.bias, mod.key.bias, mod.value.bias]
                mod._qkv = (torch.cat(ws).contiguous(), None if bs[0] is None else torch.cat(bs).contiguous())
    if not getattr(FD.StreamingBlock.forward, "_fast", False):
        FD.StreamingBlock.forward = _dec_block_forward(FD.StreamingBlock.forward)


# ===================================================================================== model preparation (in place)
def _fuse_qkv(attn):
    """Concatenate to_q/to_k/to_v (int8 ConvRot, per-row scales) into one buffer; the modules keep views of it."""
    mods = (attn.to_q, attn.to_k, attn.to_v)
    ws = [m.weight for m in mods]
    assert all(isinstance(w, QuantizedTensor) for w in ws), "expected an int8 ConvRot transformer"
    p = [w._params for w in ws]
    assert all(getattr(x, "convrot", False) and not x.transposed and not x.tiled for x in p)
    gs = p[0].convrot_groupsize
    qd = torch.cat([w._qdata for w in ws])
    sc = torch.cat([x.scale for x in p])
    bias = torch.cat([m.bias.data for m in mods]) if mods[0].bias is not None else None
    n = ws[0].shape[0]
    for i, m in enumerate(mods):
        prm = dataclasses.replace(p[i], scale=sc[i * n:(i + 1) * n])
        m.weight = torch.nn.Parameter(QuantizedTensor(qd[i * n:(i + 1) * n], ws[i]._layout_cls, prm), requires_grad=False)
        if bias is not None:
            m.bias = torch.nn.Parameter(bias[i * n:(i + 1) * n], requires_grad=False)
    attn._fast_qkv = (qd, sc, bias, gs)


def prepare_model(model):
    """One-time, in-place, VRAM-neutral preparation of a loaded (on-GPU) ReCaVSR model set."""
    tm, dec = model.transformer, model.decoder
    if getattr(tm, "_fast_prepared", False):
        return
    # what the fixed prompt and timestep give every block is made once; the weights that made it (1.25 GB) are never used again
    if getattr(tm, "_cond", None) is None:             # (a try before this one may have run out of memory further down)
        tm._cond = Conditioning(tm, model.prompt.to(device=model.device, dtype=tm.dtype), "fast")
    for blk in tm.blocks:
        blk.attn2.to_k = blk.attn2.to_v = blk.attn2.norm_k = None
    tm.condition_embedder = None
    FastLQProj(tm.lq_proj)              # converts the weights of the input convolutions in place, before offload.py may move them
    for blk in tm.blocks:
        _fuse_qkv(blk.attn1)
    # decoder: linear weights fp32/bf16 -> fp16 once (norm weights stay fp32). layers.Linear is no nn.Linear: it was
    # skipped and cast bf16 -> fp16 on every call (decoder -4%, bit-identical; 2026-12-16)
    for mod in dec.modules():
        if isinstance(mod, torch.nn.Linear) or (isinstance(mod, L.Linear) and not isinstance(mod.weight, QuantizedTensor)
                                                and mod.weight.dtype in (torch.bfloat16, torch.float32)):
            mod.weight.data = mod.weight.data.to(torch.float16)
            if mod.bias is not None:
                mod.bias.data = mod.bias.data.to(torch.float16)
    import recavsr.flashdecoder as FD  # runtime rebinding only, the file is untouched
    if not getattr(FD.local_attention, "_fast", False):
        FD.local_attention = _make_dec_local_attention(FD.local_attention)
    _prepare_dec_glue(dec)
    torch.cuda.empty_cache()
    tm._fast_prepared = True


def place(model):
    """puts the weights where RESIDENT says. -> the offload.Swap, None if everything stays on the card"""
    prepare_model(model); tm = model.transformer
    if getattr(tm, "_swap", None) is None:
        if RESIDENT >= len(tm.blocks): return None
        tm._swap = offload.Swap(tm, model.device)
    tm._swap.plan(RESIDENT); return tm._swap


def prepare_nvfp4_ffn(tm, block_ids):
    """One-time in-place conversion of selected blocks' FFN int8_convrot weights to Blackwell sm_120 NVFP4.
    Frees the original int8 FFN weights immediately (~34 MB saved per converted block)."""
    changed = False
    for i in block_ids:
        blk = tm.blocks[i]
        if hasattr(blk.ffn, "_nvfp4"):
            continue
        l1, l2 = blk.ffn.net[0].proj, blk.ffn.net[2]
        w1 = l1.weight.dequantize().to(torch.bfloat16)
        w2 = l2.weight.dequantize().to(torch.bfloat16)
        b1 = l1.bias.detach().to(torch.bfloat16) if l1.bias is not None else None
        b2 = l2.bias.detach().to(torch.bfloat16) if l2.bias is not None else None
        sw1 = (w1.abs().amax().float() / (6.0 * 448.0)).clamp(min=1e-12)
        sw2 = (w2.abs().amax().float() / (6.0 * 448.0)).clamp(min=1e-12)
        qw1, bsw1 = ck.quantize_nvfp4(w1, sw1, pad_16x=True)
        qw2, bsw2 = ck.quantize_nvfp4(w2, sw2, pad_16x=True)
        blk.ffn._nvfp4 = (qw1, sw1, bsw1, b1, qw2, sw2, bsw2, b2)
        l1.weight = None
        l2.weight = None
        del w1, w2
        changed = True
    if changed:
        torch.cuda.empty_cache()


# ===================================================================================== the engine


class Engine:
    """Per-video state + optimized forward. step(lq) -> latents (== VideoStream.step); decode(latents, lq) -> list of
    RGB chunks (== DecoderStream.step)."""

    def __init__(self, model, height, width, seed, device, window=WINDOW):
        prepare_model(model)
        tm = self.tm = model.transformer
        if NVFP4_FFN_BLOCKS:
            prepare_nvfp4_ffn(tm, NVFP4_FFN_BLOCKS)
        self.height, self.width, self.device, self.dtype = height, width, device, tm.dtype
        self.H, self.W = height // STRIDE, width // STRIDE
        self.heads = tm.heads
        self.wh, self.ww = min(self.H, window[0]), min(self.W, window[1])
        self.cond = tm._cond
        self.rope = RollingRoPE(tm.dim // tm.heads, self.H, self.W, device)
        self.lq = FastLQProj(tm.lq_proj)
        self.generator = torch.Generator(device=device)
        self.swap = place(model)
        self.model, self.caches, self.turns = model, None, None
        self.reset(seed)
        self.tables = {}
        self.span = self.H * self.W
        self.bt = _row_block(self.span)

    def reset(self, seed):
        """fresh per-video state (KV caches, noise, recycled latent, decoder caches); the prompt conditioning, RoPE
        tables and LQ weights stay: same output as a new Engine, without rebuilding them every piece (~110 ms)"""
        self.decoder = None
        if self.caches is not None:            # keep the KV buffers (no ~1.2 GB free/realloc per piece, no fragmentation):
            for c in self.caches:              # an empty slot map means the old planes are never read
                c.frame_to_slot, c.next_frame = {}, 0
        elif NO_ANCHOR:
            self.caches = [KVCache(_ANCHOR_MAP.get(a, a), ROUTER["initial"], ROUTER["stride"], ROUTER["anchors"], storage=None)
                           for a in ROUTER["actions"]]
        else:
            self.caches = self.tm.new_caches(None)
        if self.swap and self.swap.waiting and self.turns is None: self.turns = offload.Turns(self.swap, self.caches)
        self.generator.manual_seed(seed)
        self.offset, self.previous = 0, None
        for c in (self.lq.c1, self.lq.c2): c.history, c.seen = None, 0          # the LQ convs' causal frame history
        self.decoder = DecoderStream(self.model.decoder, self.device, torch.float16, "fast")

    def release(self, keep_kv=True):
        """drop the per-video state between pieces; reset() makes it again. keep_kv: the KV buffers stay allocated
        (reused by reset); False frees them too (before other GPU work, e.g. a SPAN piece)"""
        self.decoder = self.previous = None
        if not keep_kv:
            self.caches = self.turns = None
        for c in (self.lq.c1, self.lq.c2): c.history, c.seen = None, 0

    # ------------------------------------------------------------------ transformer
    def step(self, lq, noise=None):
        frames = PREFIX_LATENTS if self.offset == 0 else BODY_LATENTS
        if noise is None:
            shape = (1, self.tm.in_channels, frames, self.height // 16, self.width // 16)
            noise = torch.randn(shape, generator=self.generator, device=self.device, dtype=torch.float32)
        recycle = torch.zeros_like(noise, dtype=self.dtype) if self.previous is None else self.previous
        latent = self._forward(noise, lq, recycle, self.offset)
        self.previous = latent[:, :, -BODY_LATENTS:].to(self.dtype).clone()
        self.offset += frames
        return latent

    def _forward(self, noise, lq, recycle, start):
        tm = self.tm
        frames, h, w = noise.shape[2:]
        hidden = tm.patch_embedding(noise.to(self.dtype)).flatten(2).transpose(1, 2)
        T = self.turns
        if T: T.start()
        hidden = hidden + self.lq(lq)
        if T: T.lq_done()
        hidden = hidden + tm.sr_proj(tm.patch_embedding(recycle).flatten(2).transpose(1, 2))
        origin = max(0, start + frames - ROPE_WINDOW)
        qpos = tuple(range(start - origin, start - origin + frames))
        for i, (blk, cond) in enumerate(zip(tm.blocks, self.cond.blocks)):
            if T: T.enter(i)
            hidden = self._block(i, blk, cond, hidden, origin, qpos, frames, start)
            if T: T.leave(i)
        shift, scale = self.cond.head
        hidden = tm.proj_out(ck.adaln(hidden, scale, shift, tm.norm_out.eps))
        prediction = hidden.reshape(1, frames, h // PATCH, w // PATCH, 1, PATCH, PATCH, -1)
        prediction = prediction.permute(0, 7, 1, 4, 2, 5, 3, 6).flatten(6, 7).flatten(4, 5).flatten(2, 3)
        return noise - prediction.float()

    def _block(self, i, blk, cond, x, origin, qpos, frames, start):
        shift, scale, gate, cshift, cscale, cgate = cond.modulation
        heads, dim = self.heads, x.shape[-1]
        norm = ck.adaln(x, scale, shift, blk.norm1.eps)
        qd, sc, bias, gs = blk.attn1._fast_qkv
        qkv = ck.int8_linear(norm, qd, sc, bias, x.dtype, convrot=True, convrot_groupsize=gs)
        q = blk.attn1.norm_q(qkv[..., :dim]).unflatten(2, (heads, -1))
        k = blk.attn1.norm_k(qkv[..., dim:2 * dim]).unflatten(2, (heads, -1))
        v = qkv[..., 2 * dim:].unflatten(2, (heads, -1))
        rotation = self.rope.spatial_rotation(frames)
        q = ck.apply_rope1(q, rotation)
        k = ck.apply_rope1(k, rotation)
        cache = self.caches[i]
        if MID_WINDOW is not None and 6 <= i <= 23:
            wh, ww = min(self.H, MID_WINDOW[0]), min(self.W, MID_WINDOW[1])
        else:
            wh, ww = self.wh, self.ww
        out = self._attention(cache, q, k, v, origin, qpos, frames, wh, ww)
        cache.commit(k, v, frames, start)
        out = out.flatten(2)
        x = L.project(blk.attn1.to_out[0], out, onto=x, gain=gate)
        norm = ck.adaln(x, *cond.norm2, blk.norm2.eps)
        out = L.attend_tokens(blk.attn2.norm_q(blk.attn2.to_q(norm)), cond.cross_k, cond.cross_v, heads)
        x = L.project(blk.attn2.to_out[0], out, onto=x, gain=cond.ones)
        norm = ck.adaln(x, cscale, cshift, blk.norm3.eps)
        nv = getattr(blk.ffn, "_nvfp4", None)
        if nv is not None:
            qw1, sw1, bsw1, b1, qw2, sw2, bsw2, b2 = nv
            N = norm.shape[1]
            n2 = norm[0]
            sx1 = (n2.abs().amax().float() / (6.0 * 448.0)).clamp(min=1e-12)
            qx1, bsx1 = ck.quantize_nvfp4(n2, sx1, pad_16x=True)
            h1 = ck.scaled_mm_nvfp4(qx1, qw1, sx1, sw1, bsx1, bsw1, bias=b1, out_dtype=torch.bfloat16)[:N]
            am2 = _gelu_tanh_amax_inplace(h1)
            sx2 = (am2 / (6.0 * 448.0)).clamp(min=1e-12)
            qx2, bsx2 = ck.quantize_nvfp4(h1, sx2, pad_16x=True)
            y2 = ck.scaled_mm_nvfp4(qx2, qw2, sx2, sw2, bsx2, bsw2, bias=b2, out_dtype=torch.bfloat16)[:N]
            return x + y2.unsqueeze(0) * cgate
        return L.project(blk.ffn.net[2], blk.ffn.net[0].proj(norm), gelu=True, onto=x, gain=cgate)

    def _table(self, key):
        t = self.tables.get(key)
        if t is None:
            src, pos = key
            # pinned + async: torch.tensor(..., device=cuda) is a blocking copy that drains the GPU queue every block
            t = self.tables[key] = tuple(torch.tensor(v, dtype=torch.int32).pin_memory().to(self.device, non_blocking=True)
                                         for v in (src, pos))
        return t

    def _attention(self, cache, q, k, v, origin, qpos, frames, wh=None, ww=None):
        if wh is None:
            wh, ww = self.wh, self.ww
        span, heads, D = self.span, self.heads, q.shape[-1]
        ids = sorted(cache.frame_to_slot) if cache.key is not None else []
        slots = tuple(cache.frame_to_slot[f] for f in ids)
        ppos = tuple(f - origin for f in ids)
        if ids and (min(ppos) < 0 or max(ppos) >= ROPE_WINDOW):
            raise ValueError("retained KV frames fall outside the rolling RoPE window")
        cur = tuple(-1 - j for j in range(frames))
        tab, pos = self._table((slots + cur, ppos + qpos))
        qtab, qposd = self._table((cur, qpos))
        P = len(slots) + frames
        dev = q.device
        k8 = torch.empty((P * span, heads, D), device=dev, dtype=torch.int8)
        ksc = torch.empty((P * span, heads), device=dev, dtype=torch.float32)
        v16 = torch.empty((P * span, heads, D), device=dev, dtype=torch.float16)
        q8 = torch.empty((frames * span, heads, D), device=dev, dtype=torch.int8)
        qsc = torch.empty((frames * span, heads), device=dev, dtype=torch.float32)
        hk, hv = (cache.key, cache.value) if cache.key is not None else (k, v)
        cos, sin = self.rope.temporal_cos, self.rope.temporal_sin
        TD = cos.shape[1] * 2
        assert q.stride(-1) == k.stride(-1) == v.stride(-1) == hk.stride(-1) == 1
        bt = self.bt
        _qk_prep_kernel[(P * span // bt, heads)](
            hk, hv, k, v, tab, pos, cos, sin, k8, ksc, v16,
            hk.stride(1), hk.stride(2), hv.stride(1), hv.stride(2), k.stride(1), k.stride(2), v.stride(1), v.stride(2),
            span, heads, D, TD, bt, False, 1.0, num_warps=4)
        _qk_prep_kernel[(frames * span // bt, heads)](
            q, q, q, q, qtab, qposd, cos, sin, q8, qsc, q8,
            q.stride(1), q.stride(2), q.stride(1), q.stride(2), q.stride(1), q.stride(2), q.stride(1), q.stride(2),
            span, heads, D, TD, bt, True, D ** -0.5 * LOG2E, num_warps=4)
        out = torch.empty((1, frames * span, heads, D), device=dev, dtype=q.dtype)
        T = ATTN_TILE
        bh, bw, btq = T["BH"], T["BW"], T["BT"]
        grid = (triton.cdiv(self.H, bh) * triton.cdiv(self.W, bw), triton.cdiv(frames, btq), heads)
        _win_attn_i8_kernel[grid](q8, qsc, k8, ksc, v16, out, P, self.H, self.W, frames, heads, D, wh, ww,
                                  bh, bw, btq, bh * bw * btq, T["BN"], min(self.H, wh + bh - 1),
                                  min(self.W, ww + bw - 1), num_warps=T["warps"], num_stages=T["stages"])
        return out

    # ------------------------------------------------------------------ decoder
    def decode(self, latents, lq):
        prev = torch.backends.cuda.matmul.allow_fp16_accumulation
        torch.backends.cuda.matmul.allow_fp16_accumulation = True
        try:
            return list(self.decoder.step(latents, lq))
        finally:
            torch.backends.cuda.matmul.allow_fp16_accumulation = prev
