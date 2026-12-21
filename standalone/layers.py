"""The layers the ReCaVSR models are built from. Inference only, weights never train.

The models mix precisions: most of the transformer is int8, its small parts bfloat16, the decoder's norms float32. So every
layer computes in the precision of what it is given and brings its weights along. A layer is created empty and filled from a
weights file by `load_from`; both int8 and plain files work."""
import json

import comfy_kitchen as ck
import torch
import torch.nn.functional as F
from comfy_kitchen.tensor import QuantizedTensor, TensorWiseINT8Layout
from torch import nn
from torch.nn.attention import SDPBackend as Kernel, sdpa_kernel

PLAIN = torch.bfloat16                   # unquantized matrices are kept in this, whatever the file has


def match(weight, like):
    """a weight (or None) in the precision and on the device of `like`"""
    return None if weight is None else weight.to(like)


def frozen(t): return nn.Parameter(t, requires_grad=False)


def int8_weight(values, scale, info):
    """One matrix of an int8 file. `info` is the JSON note the file keeps beside it: {"format": "int8_tensorwise", "convrot":
    bool, "convrot_groupsize": n}, in some files with the last two under "params"."""
    info = {**info, **(info.get("params") or {})}
    if info["format"] != "int8_tensorwise": raise ValueError(f"can't read weights stored as {info['format']}")
    extra = dict(convrot=True, convrot_groupsize=int(info.get("convrot_groupsize", 256))) if info.get("convrot") else {}
    layout = TensorWiseINT8Layout.Params(scale=scale.to(values.device), orig_dtype=PLAIN, orig_shape=tuple(values.shape), **extra)
    return QuantizedTensor(values, TensorWiseINT8Layout.__name__, layout)


class Linear(nn.Module):
    """y = W x + b, W plain or int8. Not an nn.Linear: code that looks for those must not touch the int8 matrices."""

    def __init__(self, inputs, outputs, bias=True, device=None, dtype=None):
        super().__init__()
        self.weight = frozen(torch.empty(outputs, inputs, device=device, dtype=PLAIN))
        self.bias = frozen(torch.empty(outputs, device=device, dtype=PLAIN)) if bias else None

    def load_from(self, file, name):
        w, note = file.pop(name + "weight"), file.pop(name + "comfy_quant", None)
        if w.shape != self.weight.shape: raise ValueError(f"{name}weight is {tuple(w.shape)}, expected {tuple(self.weight.shape)}")
        if note is None: self.weight = frozen(w.to(PLAIN))
        else: self.weight = frozen(int8_weight(w, file.pop(name + "weight_scale"), json.loads(bytes(note.tolist()))))
        if self.bias is not None: self.bias = frozen(file.pop(name + "bias").to(PLAIN))

    def forward(self, x): return project(self, x)


def project(layer, x, gelu=False, onto=None, gain=None):
    """layer(x), or layer(gelu(x)); with `onto`: onto + gain * that. For int8 weights all of it is one GPU kernel."""
    w = layer.weight
    if isinstance(w, QuantizedTensor):
        p = w._params
        return ck.int8_linear(x, w._qdata, p.scale, match(layer.bias, x), x.dtype, convrot=p.convrot, convrot_groupsize=p.convrot_groupsize,
                              weight_tiled=p.tiled, input_act="gelu_tanh" if gelu else None, residual=onto, residual_scale=gain)
    y = F.linear(F.gelu(x, approximate="tanh") if gelu else x, match(w, x), match(layer.bias, x))
    return y if onto is None else torch.addcmul(onto, y, gain)


class Conv3d(nn.Conv3d):
    def forward(self, x): return F.conv3d(x, match(self.weight, x), match(self.bias, x), self.stride, self.padding)


class LayerNorm(nn.LayerNorm):
    def forward(self, x): return F.layer_norm(x, self.normalized_shape, match(self.weight, x), match(self.bias, x), self.eps)


class RMSNorm(nn.RMSNorm):
    def forward(self, x): return F.rms_norm(x, self.normalized_shape, match(self.weight, x), self.eps)


# PyTorch's own choice on Windows rounds differently (1.4e-3 relative). Everything was tuned and judged with cuDNN.
CHOICE = [Kernel.CUDNN_ATTENTION, Kernel.FLASH_ATTENTION, Kernel.EFFICIENT_ATTENTION, Kernel.MATH]


def attend(q, k, v, mask=None):
    """attention over [batch, heads, tokens, size]. Fewer k/v heads than q heads: each serves a group of them."""
    group = q.shape[1] // k.shape[1]
    if group > 1: k, v = (t.repeat_interleave(group, 1) for t in (k, v))
    with sdpa_kernel(CHOICE, set_priority=True): return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)


def attend_tokens(q, k, v, heads, mask=None):
    """the same over [batch, tokens, heads * size]"""
    q, k, v = (t.unflatten(-1, (heads, -1)).movedim(2, 1) for t in (q, k, v))
    return attend(q, k, v, mask).movedim(1, 2).flatten(2)
