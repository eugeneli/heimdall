# Modified for this project: built on ../layers.py (see NOTICE). Apache-2.0.
"""ReCaVSR's one-step streaming transformer (Wan2.2 TI2V-5B with the LQ and recycled-latent adapters).

Module and parameter names are those of the released transformer.safetensors (a merged diffusers
WanTransformer3DModel plus lq_proj and sr_proj), so the file loads without a key map. The forward is one
streaming step of the reference runtime: a fixed timestep and prompt for the whole video, a routed KV history
per block, the LQ frames projected by two causal convolutions, and the previous block's latents fed back
through sr_proj. Norms and residual adds run in float32 like the reference; everything else in the model dtype.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

import layers as L

TIMESTEP = 1000.0
PATCH = 2  # tokens are 2x2 latent pixels: one per 32x32 RGB pixels
PREFIX_LATENTS, BODY_LATENTS = 6, 2  # latent frames per block; the first block is longer
PREFIX_FRAMES, BODY_FRAMES = 21, 8  # the RGB frames those blocks cover (1 + 4 * (T - 1))

# model_config.json of the release
CONFIG = dict(in_channels=48, dim=3072, ffn_dim=14336, heads=24, layers=30, freq_dim=256, text_dim=4096, eps=1e-6,
              lq_hidden=(2048, 3072))
ROUTER = dict(initial=5, stride=6, anchors=2, actions=[
    "none", "none", "recent_1", "none", "recent_2", "none", "recent_2", "recent_4", "none", "recent_2_anchor",
    "recent_4", "recent_4_anchor", "recent_2", "recent_4_anchor", "anchor", "recent_4_anchor", "recent_2",
    "recent_4_anchor", "recent_2_anchor", "recent_4", "recent_2", "none", "recent_2_anchor", "recent_2", "none",
    "recent_2", "none", "recent_1", "none", "none"])


def timestep_embedding(t, dim):
    """diffusers Timesteps(flip_sin_to_cos=True, downscale_freq_shift=0): [cos, sin]."""
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, dtype=torch.float32, device=t.device) / half)
    angles = t[:, None].float() * freqs[None]
    return torch.cat((angles.cos(), angles.sin()), dim=-1)


class Attention(nn.Module):
    def __init__(self, dim, heads, eps, operation_settings):
        super().__init__()
        ops, device, dtype = operation_settings["operations"], operation_settings["device"], operation_settings["dtype"]
        self.heads = heads
        self.to_q = ops.Linear(dim, dim, device=device, dtype=dtype)
        self.to_k = ops.Linear(dim, dim, device=device, dtype=dtype)
        self.to_v = ops.Linear(dim, dim, device=device, dtype=dtype)
        self.to_out = nn.ModuleList([ops.Linear(dim, dim, device=device, dtype=dtype)])
        self.norm_q = ops.RMSNorm(dim, eps=eps, elementwise_affine=True, device=device, dtype=dtype)
        self.norm_k = ops.RMSNorm(dim, eps=eps, elementwise_affine=True, device=device, dtype=dtype)


class GELUProj(nn.Module):
    def __init__(self, dim, inner, operation_settings):
        super().__init__()
        self.proj = operation_settings["operations"].Linear(dim, inner, device=operation_settings["device"], dtype=operation_settings["dtype"])


class FeedForward(nn.Module):
    def __init__(self, dim, inner, operation_settings):
        super().__init__()
        self.net = nn.ModuleList([GELUProj(dim, inner, operation_settings), nn.Identity(),
                                  operation_settings["operations"].Linear(inner, dim, device=operation_settings["device"], dtype=operation_settings["dtype"])])


class Block(nn.Module):
    def __init__(self, dim, ffn_dim, heads, eps, operation_settings):
        super().__init__()
        ops, device, dtype = operation_settings["operations"], operation_settings["device"], operation_settings["dtype"]
        self.norm1 = ops.LayerNorm(dim, eps, elementwise_affine=False)
        self.attn1 = Attention(dim, heads, eps, operation_settings)
        self.attn2 = Attention(dim, heads, eps, operation_settings)
        self.norm2 = ops.LayerNorm(dim, eps, elementwise_affine=True, device=device, dtype=dtype)
        self.ffn = FeedForward(dim, ffn_dim, operation_settings)
        self.norm3 = ops.LayerNorm(dim, eps, elementwise_affine=False)
        self.scale_shift_table = nn.Parameter(torch.empty(1, 6, dim, device=device, dtype=dtype))


class MLP(nn.Module):
    """diffusers TimestepEmbedding (silu) and PixArtAlphaTextProjection (gelu tanh): linear_1, act, linear_2."""

    def __init__(self, in_dim, dim, act, operation_settings):
        super().__init__()
        ops, device, dtype = operation_settings["operations"], operation_settings["device"], operation_settings["dtype"]
        self.linear_1 = ops.Linear(in_dim, dim, device=device, dtype=dtype)
        self.linear_2 = ops.Linear(dim, dim, device=device, dtype=dtype)
        self.act = act

    def forward(self, x):
        if self.act == "silu":
            return self.linear_2(F.silu(self.linear_1(x)))
        return L.project(self.linear_2, self.linear_1(x), gelu=True)


class ConditionEmbedder(nn.Module):
    def __init__(self, dim, freq_dim, text_dim, operation_settings):
        super().__init__()
        self.freq_dim = freq_dim
        self.time_embedder = MLP(freq_dim, dim, "silu", operation_settings)
        self.time_proj = operation_settings["operations"].Linear(dim, dim * 6, device=operation_settings["device"], dtype=operation_settings["dtype"])
        self.text_embedder = MLP(text_dim, dim, "gelu_tanh", operation_settings)

    def forward(self, timestep, context):
        temb = self.time_embedder(timestep_embedding(timestep, self.freq_dim).unsqueeze(1).to(context.dtype))
        return temb, self.time_proj(F.silu(temb)).unflatten(2, (6, -1)), self.text_embedder(context)


class ChannelRMSNorm(nn.Module):
    def __init__(self, dim, eps, device, dtype):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(dim, 1, 1, 1, device=device, dtype=dtype))
        self.eps = eps


class LQProj(nn.Module):
    """RGB frames at the output size to one token per 32x32 pixels and 4 frames: a 16x16 pixel unshuffle, two
    causal 4x3x3 convolutions each halving time (the second also halving space), and a linear projection."""

    def __init__(self, dim, hidden1, hidden2, operation_settings):
        super().__init__()
        ops, device, dtype = operation_settings["operations"], operation_settings["device"], operation_settings["dtype"]
        self.conv1 = ops.Conv3d(3 * 16 * 16, hidden1, kernel_size=(4, 3, 3), stride=(2, 1, 1), padding=(0, 1, 1), device=device, dtype=dtype)
        self.norm1 = ChannelRMSNorm(hidden1, 1e-6, device, dtype)
        self.conv2 = ops.Conv3d(hidden1, hidden2, kernel_size=(4, 3, 3), stride=(2, 2, 2), padding=(0, 1, 1), device=device, dtype=dtype)
        self.norm2 = ChannelRMSNorm(hidden2, 1e-6, device, dtype)
        self.out_proj = ops.Linear(hidden2, dim, device=device, dtype=dtype)


class BlockConditioning:
    """What the fixed timestep and prompt give one block every step: modulation, cross-attention K/V,
    the affine norm as a modulation and a unit residual scale, all in the model dtype."""

    def __init__(self, block, timestep_proj, context):
        device, dtype = context.device, context.dtype
        table = block.scale_shift_table.to(device, torch.float32)
        self.modulation = tuple(part.squeeze(2).to(dtype) for part in (table.unsqueeze(0) + timestep_proj.float()).chunk(6, dim=2))
        self.cross_k = block.attn2.norm_k(block.attn2.to_k(context))
        self.cross_v = block.attn2.to_v(context)
        weight = block.norm2.weight.to(device, torch.float32)
        self.norm2 = ((weight - 1).to(dtype), block.norm2.bias.to(device, dtype))
        self.ones = torch.ones_like(self.norm2[1])


class Conditioning:
    def __init__(self, model, context):
        temb, timestep_proj, context = model.condition_embedder(torch.tensor([TIMESTEP], device=context.device), context)
        self.blocks = [BlockConditioning(block, timestep_proj, context) for block in model.blocks]
        table = model.scale_shift_table.to(context.device)
        self.head = tuple(part.squeeze(2) for part in (table.unsqueeze(0) + temb.unsqueeze(2)).chunk(2, dim=2))


class ReCaVSRTransformer(nn.Module):
    def __init__(self, in_channels, dim, ffn_dim, heads, layers, freq_dim, text_dim, eps, lq_hidden, device=None, dtype=None, operations=None):
        super().__init__()
        self.dtype = dtype
        self.in_channels, self.dim, self.heads = in_channels, dim, heads
        operation_settings = {"operations": operations, "device": device, "dtype": dtype}
        self.patch_embedding = operations.Conv3d(in_channels, dim, kernel_size=(1, PATCH, PATCH), stride=(1, PATCH, PATCH), device=device, dtype=dtype)
        self.condition_embedder = ConditionEmbedder(dim, freq_dim, text_dim, operation_settings)
        self.blocks = nn.ModuleList([Block(dim, ffn_dim, heads, eps, operation_settings) for _ in range(layers)])
        self.norm_out = operations.LayerNorm(dim, eps, elementwise_affine=False)
        self.proj_out = operations.Linear(dim, in_channels * PATCH * PATCH, device=device, dtype=dtype)
        self.scale_shift_table = nn.Parameter(torch.empty(1, 2, dim, device=device, dtype=dtype))
        self.lq_proj = LQProj(dim, *lq_hidden, operation_settings)
        self.sr_proj = operations.Linear(dim, dim, device=device, dtype=dtype)
