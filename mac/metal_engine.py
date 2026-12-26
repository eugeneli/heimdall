"""The ReCaVSR streaming engine for Apple Silicon (PyTorch MPS + our Metal kernels).

Same model and streaming semantics as fast_recavsr_core.Engine (step / decode / reset / release); the execution differs:

  * All matrix products run in fp16. M1/M2 GPUs multiply fp16 at 5.8 TFLOPS and bf16 at 3.2 (M2 Pro); the hidden states and
    every norm, sum and residual stay in fp32, so this is more precise than the bf16 reference.
  * The int8 ConvRot weights are turned back into plain fp16 once at load: no rotation or activation quantization per call
    (they cost 40-70% extra and int8 has no speed advantage on this GPU). 8.7 GB instead of 4.4.
  * Self-attention and the decoder's attention: metal_kernels.window_attention, no masks.
  * KV planes are written once into a pool slot, fully rotated, and stay there: no copies, no re-rotation.
  * The residual add and the next layer's norm + modulation are one kernel, also across blocks.
  * With the models of ane_build.py everything in a block after the self-attention, from its output projection to the next
    block's QKV projection, runs on the Neural Engine; run() keeps both chips busy with two pieces of video at a time.
  * The prompt is 62 real tokens padded with 450 identical ones; those are merged into a few with a log weight.
"""
import collections
import math

import torch
import torch.nn.functional as F

from comfy_kitchen.backends.eager.quantization import dequantize_int8_convrot_weight
from comfy_kitchen.tensor import QuantizedTensor
import metal_ane as A
import metal_kernels as K
from latent_stats import MEAN, STD
from recavsr.cache import ACTIONS, retained_frames
from recavsr import loader
from recavsr.dit import BODY_LATENTS, PATCH, PREFIX_LATENTS, ROUTER, TIMESTEP
from recavsr.flashdecoder import ROPE_DIMS
from recavsr.session import STRIDE, WINDOW

HALF = torch.float16
NO_ANCHOR = {"recent_2_anchor": "recent_2", "recent_4_anchor": "recent_4", "anchor": "none"}


DEV = torch.device("mps")


def _half(t):
    return None if t is None else t.detach().to(DEV).to(HALF)


def _f32(t):
    return t.detach().to(DEV).float().contiguous()


def _weight(linear):
    w = linear.weight
    if isinstance(w, QuantizedTensor):
        w = dequantize_int8_convrot_weight(w._qdata.to(DEV), w._params.scale.to(DEV), w._params.convrot_groupsize)
    return _half(w)


def _fuse(*linears):
    """Several projections of the same input as one (weight, bias)."""
    return torch.cat([_weight(m) for m in linears]).contiguous(), (None if linears[0].bias is None else torch.cat([_half(m.bias) for m in linears]))


def _rope_table(positions, dim, freqs_dim=None):
    """[positions, dim / 2, 2] cos, sin on the GPU, from fp64 angles"""
    f = 1.0 / (10000.0 ** (torch.arange(0, dim, 2, dtype=torch.float64) / dim))
    a = torch.outer(torch.as_tensor(positions, dtype=torch.float64), f)
    return torch.stack((a.cos(), a.sin()), -1).float()


class Rope:
    """Rotations for split_heads: per frame (absolute number) and per token of the H x W grid."""

    def __init__(self, dims, H, W, device):
        self.t, h, w = dims
        gh = _rope_table(range(H), h)[:, None].expand(-1, W, -1, -1)
        gw = _rope_table(range(W), w)[None].expand(H, -1, -1, -1)
        self.spatial = torch.cat((gh, gw), 2).reshape(H * W, -1, 2).contiguous().to(device)
        self.device = device

    def __call__(self, start, frames):
        return _rope_table(range(start, start + frames), self.t).contiguous().to(self.device), self.spatial


class Planes:
    """Memory for KV planes that several layers share: the planes for the newest frames are only needed while a layer runs."""

    def __init__(self, slots, heads, span, dim, device):
        self.k = torch.empty((slots, heads, span, dim), dtype=HALF, device=device)
        self.v = torch.empty_like(self.k)
        self.free = set(range(slots))


class Pool:
    """KV planes of one attention layer: frame number -> slot. Current frames go into free slots, then `keep` decides."""

    def __init__(self, planes):
        self.planes, self.k, self.v, self.slot = planes, planes.k, planes.v, {}

    def place(self, start, frames):
        new = tuple(sorted(self.planes.free)[:frames]); self.planes.free -= set(new)
        assert len(new) == frames
        self.slot.update(zip(range(start, start + frames), new))
        return new

    def visible(self):
        return tuple(self.slot[f] for f in sorted(self.slot))

    def keep(self, frames):
        self.planes.free |= {s for f, s in self.slot.items() if f not in frames}
        self.slot = {f: s for f, s in self.slot.items() if f in frames}


# ===================================================================================== model preparation
class _Block:
    pass


def prepare_block(b, skip=()):
    """fp16 weights of one transformer block; those in `skip` live in the Neural Engine models. Frees the int8 ones."""
    n = _Block()
    mods = dict(qkv=(b.attn1.to_q, b.attn1.to_k, b.attn1.to_v), out=(b.attn1.to_out[0],), xq=(b.attn2.to_q,), xout=(b.attn2.to_out[0],),
                up=(b.ffn.net[0].proj,), down=(b.ffn.net[2],))
    for k, ms in mods.items():
        setattr(n, k, None if k in skip else _fuse(*ms))
        for m in ms: m.weight = None
    n.nq, n.nk, n.nxq = (_f32(m.weight) for m in (b.attn1.norm_q, b.attn1.norm_k, b.attn2.norm_q))
    n.eps = b.attn1.norm_q.eps
    n.norm2 = _f32(b.norm2.weight), _f32(b.norm2.bias)
    return n


def load(transformer, decoder, prompt, ane=None):
    """The model set for this engine. The file is mapped on the CPU side and only what the GPU uses is copied there, one
    block at a time. ane: how many blocks run on the Neural Engine; None = as calibrate.py chose for this Mac (all of them if
    it never ran), as far as the models are there."""
    m = loader.load(transformer, decoder, prompt, device=torch.device("cpu"))
    p = A.profile()
    if p: K.TILES.update({int(k): tuple(v) for k, v in p["tiles"].items()})
    n = p["blocks"] if p else 0 if A.saved().get("failed") else None        # (it failed just now: not with older models either)
    prepare_model(m, A.available(n) if ane is None else range(ane))
    return m


def prepare_model(model, ane=()):
    """One-time: fp16 weights on the GPU, projections of the same input fused, everything that depends only on the prompt
    computed; the original weights are dropped."""
    tm, dec = model.transformer, model.decoder
    if getattr(tm, "_metal", None) is not None:
        return
    tm._ane, tm.patch_embedding = ane, tm.patch_embedding.to(DEV)
    with torch.inference_mode():
        emb = tm.condition_embedder.to(DEV)
        temb, proj, context = emb(torch.tensor([TIMESTEP], device=DEV), model.prompt.to(DEV, tm.dtype))
        flat = lambda t: _f32(t).flatten()
        mod, cross, heads = [], [], tm.heads
        for b in tm.blocks:
            for part in (b.attn2.to_k, b.attn2.to_v, b.attn2.norm_k): part.to(DEV)
            sh, sc, g, csh, cs, cg = (b.scale_shift_table.to(DEV, torch.float32).unsqueeze(0) + proj.float()).chunk(6, dim=2)
            mod.append([flat(1 + sc), flat(sh), flat(g), flat(1 + cs), flat(csh), flat(cg)])
            k, v, bias = _collapse_prompt(b.attn2.norm_k(b.attn2.to_k(context)), b.attn2.to_v(context))
            cross.append(tuple(t.to(HALF).unflatten(2, (heads, -1)).transpose(1, 2).contiguous() for t in (k, v)) + (bias,))
            b.attn2.to_k.weight = b.attn2.to_v.weight = None
            del k, v
        shift, scale = (tm.scale_shift_table.to(DEV).unsqueeze(0) + temb.unsqueeze(2)).chunk(2, dim=2)
        mod.append([flat(1 + scale), flat(shift)])
        tm._mod, tm._cross, tm.condition_embedder = mod, cross, None
        torch.mps.synchronize(); torch.mps.empty_cache()
    blocks = []
    for i, b in enumerate(tm.blocks):
        blocks.append(prepare_block(b, skip=("out", "xq", "xout", "up", "down") * (i in ane) + ("qkv",) * (i - 1 in ane)))
        torch.mps.synchronize()
        torch.mps.empty_cache()
    stacks = []
    for s in (dec.backbone, dec.temporal_refinement):
        layers = []
        for b in s.blocks:
            a, f, n = b.attention, b.feed_forward, _Block()
            n.qkv, n.out, n.gate_up, n.down = _fuse(a.query, a.key, a.value), _fuse(a.output), _fuse(f.gate, f.up), _fuse(f.down)
            n.nk, n.nv, n.eps = _f32(a.key_norm.weight), _f32(a.value_norm.weight), a.key_norm.eps
            n.norm1, n.norm2, n.neps = _f32(b.attention_norm.weight), _f32(b.feed_forward_norm.weight), b.attention_norm.eps
            n.heads, n.groups, n.dim = a.heads, a.groups, a.head_dim
            layers.append(n)
        stacks.append(layers)
    sp = dec.spatial_projection
    tm._metal_dec = stacks, {k: _fuse(m) for k, m in dict(latent=dec.latent_projection, temporal=dec.temporal_projection, sp0=sp[0], sp2=sp[2],
                                                         stem=dec.lr_stem, early=dec.lr_early_projection, late=dec.lr_late_projection).items()}
    tm._metal_lin = {k: _fuse(m) for k, m in dict(proj_out=tm.proj_out, sr=tm.sr_proj, lq_out=tm.lq_proj.out_proj).items()}
    tm._lq = LQProj(tm.lq_proj, tm._metal_lin["lq_out"])
    tm.lq_proj = None
    tm._metal = blocks
    _pack(tm)


def _pack(tm):
    """Everything the model keeps on the GPU, put side by side. PyTorch takes memory in blocks of 1 GB and never moves a tensor, so
    what loading needed for a moment leaves holes in them: 4.4 GB for 1.8 GB of weights."""
    found = {}

    def walk(o):
        if torch.is_tensor(o): found[id(o)] = o
        elif isinstance(o, dict): [walk(v) for v in o.values()]
        elif isinstance(o, (list, tuple)): [walk(v) for v in o]
        elif isinstance(o, (_Block, LQProj, _CausalConv)): walk(vars(o))
    with torch.inference_mode():
        walk([getattr(tm, k) for k in ("_metal", "_metal_dec", "_metal_lin", "_lq", "_mod", "_cross")] + list(tm.patch_embedding.parameters()))
        ts = [t for t in found.values() if t.device.type == "mps"]
        if sum(t.numel() * t.element_size() for t in ts) > 4e9: return        # GPU only, 12 GB: the way through main memory would push it into swap
        for t in ts: t.data = t.cpu()
        torch.mps.synchronize(); torch.mps.empty_cache()
        for t in ts: t.data = t.to(DEV)
        torch.mps.synchronize()


# ===================================================================================== LQ projection
def _multiply(todo):
    """what metal_kernels.conv does its matrix products with: a pause about every 10 ms"""
    size = 0
    for i, (a, b, c) in enumerate(todo):
        torch.mm(a, b, out=c); size += a.numel() * b.shape[1]
        if size >= 2.5e10 or i + 1 == len(todo): yield A.GpuMark(); size = 0


class _CausalConv:
    """Strided causal 4x3x3 convolution over a streamed video, channels last [T, H, W, C], as matrix products over the
    stacked frames (metal_kernels.conv; see recavsr.dit.causal_conv for the frame logic)."""

    def __init__(self, conv):
        w = conv.weight
        self.KT, self.ST, self.SS = w.shape[2], conv.stride[0], conv.stride[1]
        w = w.detach().to(DEV).float().transpose(1, 2).flatten(1, 2).contiguous()     # [out, time * in, 3, 3]
        self.w, self.b = K.conv_weights(w, self.SS), _f32(conv.bias)

    def fresh(self):
        """the same weights with an empty history, for another stream"""
        c = object.__new__(_CausalConv); c.__dict__.update(self.__dict__)
        c.history, c.seen = None, 0
        return c

    def __call__(self, x):
        """generator: yields between GPU pieces, returns the new output frames"""
        next_end = -(-self.seen // self.ST) * self.ST
        last_end = (self.seen + x.shape[0] - 1) // self.ST * self.ST
        combined, start = (x, self.seen) if self.history is None else (torch.cat((self.history, x)), self.seen - self.history.shape[0])
        needed = next_end - (self.KT - 1)
        inp = combined[max(needed, 0) - start:last_end - start + 1]
        if needed < 0:
            inp = torch.cat((combined[:1].expand(-needed, -1, -1, -1), inp))
        self.history = combined[-(self.KT - 1):].clone()
        self.seen += x.shape[0]
        out = []
        for t in range(0, inp.shape[0] - self.KT + 1, self.ST):
            out.append((yield from K.conv(inp[t:t + self.KT].contiguous(), self.w, self.b, self.SS, _multiply)))
        return torch.stack(out)


class LQProj:
    def __init__(self, proj, out):
        self.c1, self.c2, self.out = _CausalConv(proj.conv1), _CausalConv(proj.conv2), out
        self.w1, self.w2, self.eps = _f32(proj.norm1.weight).flatten(), _f32(proj.norm2.weight).flatten(), proj.norm1.eps

    def fresh(self):
        c = object.__new__(LQProj); c.__dict__.update(self.__dict__); c.c1, c.c2 = self.c1.fresh(), self.c2.fresh()
        return c

    def __call__(self, video):
        """generator: [T, 3, H, W] in [-1, 1] -> tokens [T' * H/32 * W/32, dim] half"""
        T, _, H, W = video.shape
        x = video.to(HALF).view(T, 3, H // 16, 16, W // 16, 16).permute(0, 2, 4, 1, 3, 5).reshape(T, H // 16, W // 16, 768)
        x = K.rms_norm((yield from self.c1(x)), self.w1, self.eps, silu=True)
        x = K.rms_norm((yield from self.c2(x)), self.w2, self.eps, silu=True)
        return F.linear(x.flatten(0, -2), *self.out)


# ===================================================================================== the engine
def _collapse_prompt(k, v):
    """The padded prompt rows give identical keys and values: n equal keys weigh as c keys with +ln(n / c) on the logit.
    c is chosen so that the bias is (nearly) exact in fp16. Returns k, v, bias row."""
    L = k.shape[1]
    # equal up to rounding (a row's place in the matrix product can change its last bit)
    k, v = k.float(), v.float()
    same = ((k - k[:, -1:]).abs().amax((0, 2)) <= 1e-2 * k[:, -1].abs().amax()) & ((v - v[:, -1:]).abs().amax((0, 2)) <= 1e-2 * v[:, -1].abs().amax())
    n = L
    for ok in reversed(same.tolist()):
        if not ok: break
        n -= 1
    if L - n < 32:
        return k, v, None
    c = min(range(1, 9), key=lambda c: abs(c * math.exp(torch.tensor(math.log((L - n) / c), dtype=HALF).item()) / (L - n) - 1))
    bias = torch.zeros(n + c, dtype=HALF); bias[n:] = math.log((L - n) / c)
    return k[:, :n + c].contiguous(), v[:, :n + c].contiguous(), bias.to(k.device).view(1, 1, 1, -1)


def prepare_lq(frames, block, size):
    """uint8 frames [n, h, w, 3] (numpy or tensor) -> [block, 3, H, W] in [-1, 1] on the GPU: bilinear to `size`, the last
    frame repeated up to `block`, reflect-padded to multiples of 32 (recavsr.session.prepare_block). A few frames at a time: 21 at once
    in fp32 are 500 MB at 1920x1080"""
    ph, pw = (-size[0]) % STRIDE, (-size[1]) % STRIDE; n = len(frames); out = torch.empty((block, 3, size[0] + ph, size[1] + pw), dtype=HALF, device="mps")
    for a in range(0, n, 3):
        x = torch.as_tensor(frames[a:a + 3]).to("mps").permute(0, 3, 1, 2).float()
        x = F.interpolate(x, size=size, mode="bilinear", align_corners=False).round_().div_(127.5).sub_(1.0).to(HALF)
        if pw: x = F.pad(x, (0, pw, 0, 0), mode="reflect" if pw < size[1] else "replicate")
        if ph: x = F.pad(x, (0, 0, 0, ph), mode="reflect" if ph < size[0] else "replicate")
        out[a:a + len(x)] = x
    if n < block: out[n:] = out[n - 1].clone()
    return out


class Stream:
    """One piece of video going through the model: KV planes, frame history, noise. The work comes as generators that
    yield whenever the GPU or the Neural Engine has to finish something first."""

    def __init__(self, engine):
        e = self.e = engine
        self.lq, self.generator, self.port = e.lq.fresh(), torch.Generator(device=e.device), A.Port() if len(e.ane) else None
        kept = sum(ACTIONS[a][0] + (ROUTER["anchors"] if ACTIONS[a][1] else 0) for a in e.actions)
        planes = Planes(kept + PREFIX_LATENTS, e.heads, e.span, e.hd, e.device)
        self.pools = [Pool(planes) for _ in e.actions]
        self.dpools = [[Pool(Planes(p, l.groups, e.dh * e.dw, l.dim, e.device)) for l in s] for s, p in zip(e.dec, (2, 8))]
        self.reset(0)

    def reset(self, seed):
        self.start_lq(); self.start_step(seed); self.start_decode()

    # a new piece, for each of the three stages by itself: in Engine.run a stage starts on the next piece while the later ones are still busy
    def start_lq(self):
        for c in (self.lq.c1, self.lq.c2): c.history, c.seen = None, 0

    def start_step(self, seed):
        seed, skip = seed if isinstance(seed, tuple) else (seed, 0)
        self.generator.manual_seed(seed); self.offset, self.previous, self.stock, self.skip = 0, None, None, skip
        for p in self.pools: p.keep(())

    def start_decode(self):
        self.dframe = 0
        for p in [*self.dpools[0], *self.dpools[1]]: p.keep(())

    def noise(self, frames, size, device):
        """a piece's noise, drawn block by block. A piece that starts `skip` latent frames late gets what it would have had there"""
        c, h, w = size; have = 0 if self.stock is None else self.stock.shape[2]
        while have < self.skip + frames:
            n = PREFIX_LATENTS if self.stock is None else BODY_LATENTS
            x = torch.randn((1, c, n, h, w), generator=self.generator, device=device)
            self.stock = x if self.stock is None else torch.cat((self.stock, x), 2); have += n
        out, self.stock = self.stock[:, :, self.skip:self.skip + frames], self.stock[:, :, self.skip + frames:]; self.skip = 0
        return out

    # ------------------------------------------------------------------ transformer
    def step(self, tokens, noise=None):
        """generator: LQ tokens of one block (from self.lq) -> latents [1, C, T, H/16, W/16]"""
        e, tm, L = self.e, self.e.tm, self.e.tm._metal_lin
        frames, start = PREFIX_LATENTS if self.offset == 0 else BODY_LATENTS, self.offset
        h, w = e.height // 16, e.width // 16
        if noise is None:
            noise = self.noise(frames, (tm.in_channels, h, w), e.device)
        recycle = torch.zeros_like(noise) if self.previous is None else self.previous
        embed = lambda t: tm.patch_embedding(t).flatten(2).transpose(1, 2)[0]
        x = (embed(noise) + tokens.float() + F.linear(embed(recycle).to(HALF), *L["sr"]).float()).contiguous()
        rope = e.rope(start, frames)
        norm, tail = K.adaln(x, *e.mod[0][:2]), None                          # tail: the last block's result from the Neural Engine
        for i in range(A.BLOCKS):
            norm, tail = yield from self._block(i, x, norm, tail, rope, start, frames)
        if tail is not None: norm = K.adaln(K.add_(x, tail), *e.mod[-1])
        y = F.linear(norm, *L["proj_out"]).float()
        y = y.reshape(1, frames, h // PATCH, w // PATCH, 1, PATCH, PATCH, -1).permute(0, 7, 1, 4, 2, 5, 3, 6).flatten(6, 7).flatten(4, 5).flatten(2, 3)
        latent = noise - y
        self.previous = latent[:, :, -BODY_LATENTS:].clone()
        self.offset += frames
        return latent

    def _block(self, i, x, norm, tail, rope, start, frames):
        """x: hidden states fp32, updated in place. The block's input is either norm, the modulated x, or tail [tokens, 4 * dim]: what the
        block before still has to add to x, and this block's q, k, v. Returns the same two for the next block, one of them None."""
        e = self.e
        b, dim, heads, gate = e.tm._metal[i], e.dim, e.heads, e.mod[i][2]
        action, window = e.actions[i], e.window
        if e.mid_window and 6 <= i <= 23: window = tuple(min(a, b) for a, b in zip((e.H, e.W), e.mid_window))
        qkv, at = (F.linear(norm, *b.qkv), 0) if tail is None else (tail, dim)
        pool = self.pools[i]
        q = torch.empty((frames, heads, e.span, e.hd), dtype=HALF, device=e.device)
        new = pool.place(start, frames)
        K.split_heads(qkv, at, q, tuple(range(frames)), heads, b.nq, b.eps, 1, rope)
        K.split_heads(qkv, at + dim, pool.k, new, heads, b.nk, b.eps, 1, rope)
        K.split_heads(qkv, at + 2 * dim, pool.v, new, heads)
        out = K.window_attention(q, pool.k, pool.v, pool.visible(), e.H, e.W, window, True)
        pool.keep(retained_frames(tuple(sorted(pool.slot)), action, ROUTER["initial"], ROUTER["stride"], ROUTER["anchors"]))
        if i in e.ane:
            job = self.port.submit(e.workers, i, K.handover(x, tail), out)
            yield job
            return None, job.result()
        if tail is not None: K.add_(x, tail)
        return e.after_attention(i, x, F.linear(out, *b.out), gate), None

    # ------------------------------------------------------------------ decoder
    def _stack(self, x, layers, pools, start, frames, max_frames):
        e = self.e
        rope = e.drope(start, frames)
        for b, pool in zip(layers, pools):
            pool.keep(range(start + frames - max_frames, start))
            new = pool.place(start, frames)
            qkv = F.linear(K.rms_norm(x, b.norm1, b.neps), *b.qkv)
            D, dim = b.dim, b.heads * b.dim
            q = torch.empty((frames, b.heads, e.dh * e.dw, D), dtype=HALF, device=e.device)
            K.split_heads(qkv, 0, q, tuple(range(frames)), b.heads, rope=rope)
            K.split_heads(qkv, dim, pool.k, new, b.groups, b.nk, b.eps, 2, rope)
            K.split_heads(qkv, dim + b.groups * D, pool.v, new, b.groups, b.nv, b.eps, 2)
            out = []
            for f in range(0, frames, 2):                                     # short GPU pieces: the transformer waits behind them
                out.append(K.window_attention(q[f:f + 2], pool.k, pool.v, pool.visible(), e.dh, e.dw, (24, 24), False))
                if frames > 1: yield A.GpuMark()
            x = x + F.linear(out[0] if len(out) == 1 else torch.cat(out), *b.out)
            x = x + F.linear(K.swiglu(F.linear(K.rms_norm(x, b.norm2, b.neps), *b.gate_up)), *b.down)
            yield A.GpuMark()
        return x

    def decode_one(self, latent, lr):
        """generator: latent [48, h, w], lr [1 or 4, 3, 16h, 16w] -> RGB [1 or 4, 3, 16h, 16w] in [-1, 1], half"""
        e = self.e
        L, n, first = e.dl, e.dh * e.dw, self.dframe == 0
        f = F.linear(F.pixel_unshuffle(lr, 16).permute(0, 2, 3, 1).reshape(-1, n, 768).to(HALF), *L["stem"])
        if first: f = torch.cat((f[:1].expand(3, -1, -1), f))
        early, late = F.linear(f.transpose(0, 1).reshape(n, -1), *L["early"]), F.linear(f.reshape(4 * n, -1), *L["late"])
        x = F.linear((latent * e.std + e.mean).flatten(1).T.to(HALF), *L["latent"]).float() + early
        x = yield from self._stack(x, e.dec[0], self.dpools[0], self.dframe, 1, 2)
        x = F.linear(x.to(HALF), *L["temporal"]).view(n, 4, -1).transpose(0, 1).reshape(4 * n, -1).float() + late
        x = yield from self._stack(x, e.dec[1], self.dpools[1], 4 * self.dframe, 4, 8)
        if first: x = x[3 * n:]
        x = F.linear(F.silu(F.linear(x.to(HALF), *L["sp0"])), *L["sp2"])
        self.dframe += 1
        return F.pixel_shuffle(x.view(-1, e.dh, e.dw, 768).permute(0, 3, 1, 2), 16).clamp(-1, 1)


class Engine:
    """What all pieces of a video share. step / decode / reset / release as fast_recavsr_core.Engine; run() does whole pieces,
    two at a time."""

    def __init__(self, model, height, width, seed, device=DEV, window=WINDOW, mid_window=None, anchors=True):
        """model: from load() here. mid_window (rows, columns): a smaller attention window for blocks 6-23, anchors=False: no
        old frames kept as anchors. The working pipeline (hybrid_recavsr.py) uses (14, 22) and no anchors."""
        self.actions = [a if anchors else NO_ANCHOR.get(a, a) for a in ROUTER["actions"]]
        tm = self.tm = model.transformer
        self.ane, self.workers = tm._ane, A.workers()
        self.model, self.height, self.width, self.device, self.window, self.mid_window = model, height, width, device, window, mid_window
        self.H, self.W, self.heads, self.dim = height // STRIDE, width // STRIDE, tm.heads, tm.dim
        self.span, self.hd = self.H * self.W, tm.dim // tm.heads
        self.mod, self.cross, self.lq = tm._mod, tm._cross, tm._lq
        self.ones = torch.ones(tm.dim, device=device)
        sp = 2 * (self.hd // 6)
        self.rope = Rope((self.hd - 2 * sp, sp, sp), self.H, self.W, device)
        self.dec, self.dl = tm._metal_dec
        self.dh, self.dw = height // 16, width // 16
        self.drope = Rope(ROPE_DIMS, self.dh, self.dw, device)
        self.mean = MEAN.to(device).view(48, 1, 1)
        self.std = STD.to(device).view(48, 1, 1)
        self.streams, self.check = [], lambda: None                           # check: called all the time in run(); may raise to end it
        self.reset(seed)

    def after_attention(self, i, x, out=None, gate=None):
        """the rest of block i on the GPU: x (fp32) += out * gate, + cross-attention, + feed-forward, in place; returns the next block's
        modulated input"""
        b, (_, _, _, cscale, cshift, cgate), (k, v, bias) = self.tm._metal[i], self.mod[i], self.cross[i]
        norm = K.adaln(x, *b.norm2) if out is None else K.residual_adaln(x, out, gate, *b.norm2)
        q = K.rms_norm(F.linear(norm, *b.xq), b.nxq, b.eps).view(1, -1, self.heads, self.hd).transpose(1, 2)
        out = F.linear(F.scaled_dot_product_attention(q, k, v, attn_mask=bias).transpose(1, 2).reshape(x.shape), *b.xout)
        norm = K.residual_adaln(x, out, self.ones, cscale, cshift)
        out = F.linear(K.gelu_tanh_(F.linear(norm, *b.up)), *b.down)
        return K.residual_adaln(x, out, cgate, *self.mod[i + 1][:2])

    # ------------------------------------------------------------------ one piece, block by block
    def _stream(self, i):
        while len(self.streams) <= i: self.streams.append(Stream(self))
        return self.streams[i]

    def reset(self, seed):
        self._stream(0).reset(seed)

    def release(self, keep_kv=True):
        if not keep_kv:
            self.streams = []
            torch.mps.empty_cache()

    def _finish(self, gen):
        """run one generator to its end"""
        try:
            while True:
                self._wait([next(gen)])
        except StopIteration as e:
            return e.value

    def _wait(self, jobs):
        with self.workers.cv:
            for j in jobs:                                                    # a mark nobody waits for on a thread yet
                if isinstance(j, A.GpuMark) and not getattr(j, "queued", False): j.queued = True; self.workers.put(j)
            self.workers.cv.wait_for(lambda: any(j.done for j in jobs))
        for j in jobs:
            if j.error: raise j.error

    def step(self, lq, noise=None):
        """[1, 3, frames, H, W] -> latents"""
        s = self._stream(0)
        return self._finish(s.step(self._finish(s.lq(lq[0].transpose(0, 1))), noise))

    def decode(self, latents, lq):
        out, at, s = [], 0, self._stream(0)
        for i in range(latents.shape[2]):
            take = 1 if s.dframe == 0 else 4
            out.append(self._finish(s.decode_one(latents[0, :, i], lq[0, :, at:at + take].transpose(0, 1))).transpose(0, 1)[None])
            at += take
        return out

    # ------------------------------------------------------------------ whole pieces, both chips busy
    def run(self, pieces, streams=None, more=None):
        """pieces: iterable of (key, frames uint8 [n, h, w, 3], (out height, out width), seed). Yields (key, first frame,
        RGB [1, 3, H, W] half in [-1, 1], padding cut off) frame by frame; the pieces interleave. What the caller does with a frame
        on the GPU counts as background work. streams: 2 with the Neural Engine, 1 without.
        For metal_between.py: `pieces` may also give something to wait for (a GpuMark or a function), and more(key, frame, RGB) turns a finished frame into
        several: [(key, frame, RGB or a function that makes it)]."""
        streams = streams or (2 if len(self.ane) else 1)
        pieces, done, tasks = iter(pieces), collections.deque(), []           # tasks: [priority now (0 = transformer), generator, waiting for]

        # each stream is a line of three stages; every stage takes the pieces in the same order and goes straight on to the next one
        def prep(s, ready):
            for piece in pieces:
                if isinstance(piece, A.GpuMark) or callable(piece): yield piece; continue
                key, frames, size, seed = piece; s.start_lq(); at, n = 0, len(frames)
                while at < n:
                    block = 8 if at else 21; valid = min(block, n - at)
                    while len(ready) > 1: yield lambda: len(ready) <= 1
                    lq = prepare_lq(frames[at:at + valid], block, size)
                    ready.append((key, seed, size, at, valid, lq, (yield from s.lq(lq)))); at += valid; lq = None
            ready.append(None)

        def transform(s, ready, latents):
            while True:
                while not ready or len(latents) > 1: yield lambda: len(ready) > 0 and len(latents) <= 1
                if ready[0] is None: latents.append(None); return
                key, seed, size, at, valid, lq, tokens = ready.popleft()
                if not at: s.start_step(seed)
                latents.append((key, size, at, valid, lq, (yield from s.step(tokens)))); lq = tokens = None

        def decode(s, latents):
            while True:
                while not latents: yield lambda: len(latents) > 0
                if latents[0] is None: return
                key, size, a, valid, lq, lat = latents[0]; at = 0
                if not a: s.start_decode()
                for i in range(lat.shape[2]):
                    take = 1 if s.dframe == 0 else 4
                    if at >= valid: break                                     # only the repeated last frame is left
                    rgb = yield from s.decode_one(lat[0, :, i], lq[at:at + take])
                    for j in range(min(take, valid - at)):
                        item = key, a + at + j, rgb[j:j + 1, :, :size[0], :size[1]]; done.extend(more(*item) if more else [item])
                    at += take
                latents.popleft(); lq = lat = rgb = None                      # (nothing of a finished block stays while this waits)

        for i in range(streams):
            s, ready, latents = self._stream(i), collections.deque(), collections.deque()
            tasks += [[lambda: 0, transform(s, ready, latents), None], [lambda r=ready: 3 if r else 1, prep(s, ready), None],
                      [lambda: 2, decode(s, latents), None]]
        outside, given = None, 0                                              # GPU work of the caller on the last frame we gave out
        ok = lambda w: w is None or (w() if callable(w) else w.done)
        # one piece of background work (LQ convolutions, decoder, the caller) on the GPU at a time: the transformer comes first
        free = lambda: (outside is None or outside.done) and not any(t[0]() and isinstance(t[2], A.GpuMark) and not t[2].done for t in tasks)
        while tasks:
            self.check(); idle = free()
            if done and idle:
                key, k, x = done.popleft(); yield key, k, x() if callable(x) else x
                given += 1                                                    # a piece's first block needs 1-2 GB more for a moment
                if given % 8 == 0 and torch.mps.driver_allocated_memory() - torch.mps.current_allocated_memory() > 2e9: torch.mps.empty_cache()
                outside = self.workers.put(A.GpuMark()); idle = False
            t = next((t for t in sorted(tasks, key=lambda t: t[0]()) if ok(t[2]) and (idle or not t[0]())), None)
            if t is None:
                ready = lambda: any(ok(t[2]) and not t[0]() for t in tasks) or free() and (done or any(ok(t[2]) for t in tasks))
                with self.workers.cv: self.workers.cv.wait_for(ready, timeout=5)
                continue
            if isinstance(t[2], A.Job) and t[2].error: raise t[2].error
            try:
                t[2] = next(t[1])
                if isinstance(t[2], A.GpuMark): self.workers.put(t[2])
            except StopIteration: tasks.remove(t)
        for key, k, x in done: yield key, k, x() if callable(x) else x
