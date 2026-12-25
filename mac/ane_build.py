"""Builds the Neural Engine models from the transformer weights (once per Mac, 4 GB in models/ane): one per block, from
  x = the hidden states before the block's self-attention is added, o = the self-attention's output before its projection
to
  what the block adds to x (attention, cross-attention with the prompt built in, feed-forward) | the next block's q, k, v.
Input and output are [1, 1, tokens, channels], the order the GPU has them in.

The weights are the file's own 8-bit ones, not rounded again: they are stored rotated (ConvRot: groups of 256 inputs times a Hadamard
matrix), so the input is rotated instead. The Neural Engine runs a block in 56 ms that way and in 72 with the same weights in fp16.
The feed-forward is cut into 7 parallel parts. The prompt has 63 different keys and never changes, so its values are multiplied with
the output projection beforehand: [heads * keys] -> 3072 instead of 3072 -> 3072. calibrate.py runs this."""
import logging, shutil, time, warnings
warnings.filterwarnings("ignore"); logging.disable(50)
import numpy as np, torch
import coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import get_new_symbol
import metal_ane
from comfy_kitchen.tensor.int8_utils import _build_hadamard
from metal_ane import BLOCKS, DIR, SHAPES, path as model_path
F16 = ct.converters.mil.mil.types.fp16


def convert(body, path):
    n = get_new_symbol(); spec = lambda: mb.TensorSpec((1, 1, n, 3072), dtype=F16); turn = lambda t: mb.transpose(x=t, perm=[0, 3, 1, 2])
    @mb.program(input_specs=[spec(), spec()], opset_version=ct.target.macOS15)
    def prog(x, o): return mb.transpose(x=body(turn(x), turn(o)), perm=[0, 2, 3, 1], name="y")
    shapes = lambda: ct.EnumeratedShapes([(1, 1, n, 3072) for n in SHAPES], default=(1, 1, 2400, 3072))
    passes = ct.PassPipeline.DEFAULT; passes.remove_passes({"common::fuse_elementwise_to_batchnorm"})      # fails on fp16 constants
    m = ct.convert(prog, pass_pipeline=passes, inputs=[ct.TensorType(name=k, shape=shapes(), dtype=np.float16) for k in "xo"], compute_units=ct.ComputeUnit.CPU_AND_NE,
                   minimum_deployment_target=ct.target.macOS15, skip_model_load=True)
    tmp = path.with_suffix(".mlpackage"); m.save(str(tmp))
    out = ct.models.utils.compile_model(str(tmp), str(path)); shutil.rmtree(tmp); return out


class Linear:
    """projections of the same input, from the file's 8-bit weights"""
    H = _build_hadamard(256, device="cpu", dtype=torch.float32).numpy().astype(np.float16)

    def __init__(self, *layers):
        w = [m.weight for m in layers]; assert all(t._params.convrot_groupsize == 256 for t in w)
        self.q, self.s = (np.concatenate(t) for t in zip(*[(t._qdata.numpy(), t._params.scale.float().numpy().astype(np.float16)) for t in w]))
        self.b = np.concatenate([m.bias.float().numpy() for m in layers]).astype(np.float16)

    @classmethod
    def rotate(cls, x, c):
        return mb.reshape(x=mb.matmul(x=cls.H.T[None, None], y=mb.reshape(x=x, shape=[1, c // 256, 256, -1])), shape=[1, c, 1, -1])

    def conv(self, x, rows=slice(None), cols=slice(None), bias=True):
        """x: rotated input"""
        w = mb.constexpr_blockwise_shift_scale(data=self.q[rows, cols][:, :, None, None], scale=self.s[rows][:, :, None, None])
        return mb.conv(x=x, weight=w, **(dict(bias=self.b[rows]) if bias else {}))

    def __call__(self, x): return self.conv(self.rotate(x, self.q.shape[1]))


def ffn(up, down, parts=7):
    n = len(up.q) // parts
    def body(x):
        x, y = up.rotate(x, up.q.shape[1]), None
        for i in range(parts):
            cut = slice(i * n, (i + 1) * n); h = mb.gelu(x=up.conv(x, rows=cut), mode="TANH_APPROXIMATION")
            o = down.conv(down.rotate(h, n), cols=cut, bias=i == 0); y = o if y is None else mb.add(x=y, y=o)
        return y
    return body


def cross(to_q, norm, k, v, bias, wo, bo):
    """the whole cross-attention: q projection, RMSNorm, softmax over the (constant) prompt, straight to the output"""
    heads, keys, d = k.shape[1:]
    kc = (k[0] * d ** -0.5).astype(np.float16)[None]                         # [1, heads, keys, d]
    vo = np.concatenate([v[0, h].astype(np.float32) @ wo[:, h * d:h * d + d].astype(np.float32).T for h in range(heads)]).T.astype(np.float16)[:, :, None, None]
    def body(x):
        s = mb.mul(x=to_q(x), y=np.float16(1 / 4))                           # sum of 3072 squares inside fp16, small ones not flushed to 0
        r = mb.rsqrt(x=mb.reduce_mean(x=mb.mul(x=s, y=s), axes=[1], keep_dims=True), epsilon=np.float16(1e-6))
        q = mb.mul(x=mb.mul(x=s, y=r), y=norm[None, :, None, None])
        a = mb.matmul(x=kc, y=mb.reshape(x=q, shape=[1, heads, d, -1]))      # [1, heads, keys, tokens]
        if bias is not None: a = mb.add(x=a, y=bias.reshape(1, 1, keys, 1))
        return mb.conv(x=mb.reshape(x=mb.softmax(x=a, axis=2), shape=[1, heads * keys, 1, -1]), weight=vo, bias=bo)
    return body


def norm(x, scale, shift):
    """LayerNorm(x) * scale + shift; 1/16: hidden states go up to some 800, their squares must fit fp16"""
    c = lambda t: t.cpu().numpy().reshape(1, -1, 1, 1).astype(np.float16)
    s = mb.mul(x=x, y=np.float16(1 / 16)); d = mb.sub(x=s, y=mb.reduce_mean(x=s, axes=[1], keep_dims=True))
    r = mb.rsqrt(x=mb.reduce_mean(x=mb.mul(x=d, y=d), axes=[1], keep_dims=True), epsilon=np.float16(1e-6))
    return mb.add(x=mb.mul(x=mb.mul(x=d, y=r), y=c(scale)), y=c(shift))


def tail(tm, raw, i):
    """tm: prepared for the GPU (norms, modulation, prompt), raw: as in the file"""
    b, r, n = tm._metal[i], raw.blocks[i], raw.blocks[i + 1] if i + 1 < BLOCKS else None
    k, v, bias = (None if t is None else t.cpu().numpy() for t in tm._cross[i])
    c1 = lambda t: t.half().cpu().numpy().reshape(1, -1, 1, 1); _, _, gate0, scale, shift, gate = tm._mod[i]
    qkv = n and Linear(n.attn1.to_q, n.attn1.to_k, n.attn1.to_v)
    project, feed = Linear(r.attn1.to_out[0]), ffn(Linear(r.ffn.net[0].proj), Linear(r.ffn.net[2]))
    attend = cross(Linear(r.attn2.to_q), b.nxq.half().cpu().numpy(), k, v, bias, b.xout[0].cpu().numpy(), b.xout[1].cpu().numpy())
    def body(x, o):
        a = mb.mul(x=project(o), y=c1(gate0)); x = mb.add(x=x, y=a)
        c = attend(norm(x, *b.norm2))
        d = mb.add(x=c, y=mb.mul(x=feed(norm(mb.add(x=x, y=c), scale, shift)), y=c1(gate)))
        y = mb.add(x=a, y=d)
        return y if n is None else mb.concat(values=[y, qkv(norm(mb.add(x=x, y=d), *tm._mod[i + 1][:2]))], axis=1)
    return body


def build(tm, blocks, load, on=lambda done: None):
    """tm: transformer prepared with all weights on the GPU; load(): the model set as in the files, on the CPU. Skips the models that are
    there. on(number of finished ones)"""
    DIR.mkdir(parents=True, exist_ok=True); raw = None
    for k, i in enumerate(blocks):
        to = model_path(i); on(k)
        if to.exists(): continue
        raw = raw or load().transformer; t = time.perf_counter()
        part = DIR / f"part{i:02d}.mlmodelc"; shutil.rmtree(part, ignore_errors=True); convert(tail(tm, raw, i), part); part.rename(to)
        print(f"  Neural Engine model of block {i}: {time.perf_counter() - t:.1f} s", flush=True)


def compile_all(blocks, on=lambda done: None):
    """macOS compiles a model when it is loaded for the first time (about a second per size) and keeps the result"""
    from concurrent.futures import ThreadPoolExecutor, as_completed
    import CoreML, Foundation                                                # noqa: F401  (not first in several threads at once)
    with ThreadPoolExecutor(4) as p:
        for k, f in enumerate(as_completed([p.submit(metal_ane.model, i) for i in blocks])): f.result(); on(k + 1)
