# Modified for this project: built on ../layers.py (see NOTICE). Apache-2.0.
"""ReCaVSR's LR-conditioned FlashDecoder-S: a small streaming transformer that decodes one Wan2.2 latent frame
at a time, conditioned on the LQ frames at the output size. Ported from models/flashdecoder/ (Apache-2.0),
forward only. The release stores float32 weights and runs them under bfloat16 autocast: linears take the
compute dtype, RMSNorms run in float32, and that is written out here explicitly.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

ROPE_DIMS = (16, 24, 24)  # temporal, height, width parts of the 64-wide head


def rotate_pairs(x, cos, sin):
    """RoPE on interleaved (even, odd) pairs; cos/sin hold one value per pair and broadcast over x."""
    even, odd = x[..., 0::2].float(), x[..., 1::2].float()
    return torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2).to(x.dtype)


def rope_tables(frames, height, width, first_frame, device):
    """cos/sin per rotary pair for every token of `frames` planes starting at `first_frame`, [tokens, 32], and the
    same as rotation matrices."""
    t = torch.arange(first_frame, first_frame + frames, device=device)
    rows = torch.arange(height, device=device)
    cols = torch.arange(width, device=device)
    t, rows, cols = torch.meshgrid(t, rows, cols, indexing="ij")
    cos, sin = [], []
    for positions, dim in zip((t, rows, cols), ROPE_DIMS):
        # on the CPU like the reference's buffers: CUDA's pow rounds two of the three tables differently
        inv_freq = (1.0 / (10000.0 ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))).to(device)
        angles = positions.flatten().float().unsqueeze(-1) * inv_freq
        cos.append(angles.cos())
        sin.append(angles.sin())
    cos, sin = torch.cat(cos, -1), torch.cat(sin, -1)
    # the third entry is the same rotation as [1, tokens, 1, pairs, 2, 2] matrices for comfy-kitchen's apply_rope1
    return cos, sin, torch.stack((cos, -sin, sin, cos), -1).view(1, cos.shape[0], 1, cos.shape[1], 2, 2)


class GroupedQueryAttention(nn.Module):
    def __init__(self, dim, heads, groups, eps, operation_settings):
        super().__init__()
        ops, device, dtype = operation_settings["operations"], operation_settings["device"], operation_settings["dtype"]
        self.heads, self.groups, self.head_dim = heads, groups, dim // heads
        self.query = ops.Linear(dim, dim, device=device, dtype=dtype)
        self.key = ops.Linear(dim, groups * self.head_dim, device=device, dtype=dtype)
        self.value = ops.Linear(dim, groups * self.head_dim, device=device, dtype=dtype)
        self.key_norm = ops.RMSNorm(self.head_dim, eps=eps, device=device, dtype=dtype)
        self.value_norm = ops.RMSNorm(self.head_dim, eps=eps, device=device, dtype=dtype)
        self.output = ops.Linear(dim, dim, device=device, dtype=dtype)


class SwiGLU(nn.Module):
    def __init__(self, dim, hidden, operation_settings):
        super().__init__()
        ops, device, dtype = operation_settings["operations"], operation_settings["device"], operation_settings["dtype"]
        self.gate = ops.Linear(dim, hidden, device=device, dtype=dtype)
        self.up = ops.Linear(dim, hidden, device=device, dtype=dtype)
        self.down = ops.Linear(hidden, dim, device=device, dtype=dtype)


class StreamingBlock(nn.Module):
    def __init__(self, dim, heads, groups, hidden, eps, operation_settings):
        super().__init__()
        ops, device, dtype = operation_settings["operations"], operation_settings["device"], operation_settings["dtype"]
        self.attention_norm = ops.RMSNorm(dim, eps=eps, device=device, dtype=dtype)
        self.attention = GroupedQueryAttention(dim, heads, groups, eps, operation_settings)
        self.feed_forward_norm = ops.RMSNorm(dim, eps=eps, device=device, dtype=dtype)
        self.feed_forward = SwiGLU(dim, hidden, operation_settings)


class StreamingTransformer(nn.Module):
    """A block stack whose KV caches hold at most `max_frames` planes."""

    def __init__(self, depth, dim, heads, groups, hidden, max_frames, eps, operation_settings):
        super().__init__()
        self.max_frames = max_frames
        self.blocks = nn.ModuleList([StreamingBlock(dim, heads, groups, hidden, eps, operation_settings) for _ in range(depth)])

    def forward(self, x, caches, rope, frames, height, width, window):
        keep = (self.max_frames - frames) * height * width
        caches = [None if cache is None or keep == 0 else (cache[0][:, :, -keep:], cache[1][:, :, -keep:]) for cache in caches]
        previous = 0 if caches[0] is None else caches[0][0].shape[2] // (height * width)
        for key in ((previous + frames, 0), (frames, previous)):
            if key not in rope:
                rope[key] = rope_tables(key[0], height, width, key[1], x.device)
        key_rope, query_rope = rope[(previous + frames, 0)], rope[(frames, previous)]
        spec = dict(height=height, width=width, window=window, group_size=frames, temporal_window=self.max_frames // frames)
        new = []
        for block, cache in zip(self.blocks, caches):
            x, cache = block(x, cache, query_rope, key_rope, spec)
            new.append(cache)
        return x, new


class DecoderState:
    """Per-video caches of the two block stacks, their RoPE tables, and the count of latent frames decoded."""

    def __init__(self, decoder):
        self.backbone = [None] * len(decoder.backbone.blocks)
        self.refinement = [None] * len(decoder.temporal_refinement.blocks)
        self.rope = {}
        self.frame_index = 0


class FlashDecoder(nn.Module):
    def __init__(self, dim=512, depth=12, heads=8, groups=2, refinement_depth=2, latent_channels=48, window=(24, 24),
                 eps=1e-5, device=None, dtype=None, operations=None):
        super().__init__()
        operation_settings = {"operations": operations, "device": device, "dtype": dtype}
        hidden = dim * 4
        self.dim, self.window = dim, tuple(window)
        self.latent_projection = operations.Linear(latent_channels, dim, device=device, dtype=dtype)
        self.backbone = StreamingTransformer(depth, dim, heads, groups, hidden, 2, eps, operation_settings)
        self.temporal_projection = operations.Linear(dim, 4 * dim, device=device, dtype=dtype)
        self.temporal_refinement = StreamingTransformer(refinement_depth, dim, heads, groups, hidden, 8, eps, operation_settings)
        self.spatial_projection = nn.Sequential(operations.Linear(dim, hidden, device=device, dtype=dtype), nn.SiLU(),
                                                operations.Linear(hidden, 3 * 16 * 16, device=device, dtype=dtype))
        self.lr_stem = operations.Linear(3 * 16 * 16, latent_channels, device=device, dtype=dtype)
        self.lr_early_projection = operations.Linear(4 * latent_channels, dim, bias=False, device=device, dtype=dtype)
        self.lr_late_projection = operations.Linear(latent_channels, dim, bias=False, device=device, dtype=dtype)

    def encode_lr(self, lr, first, dtype):
        """Per-frame LQ features: one token per 4 frames for the backbone, one per frame for the refinement."""
        b, _, frames, height, width = lr.shape
        pixels = lr.transpose(1, 2).reshape(b * frames, 3, height, width)
        packed = F.pixel_unshuffle(pixels, 16).permute(0, 2, 3, 1)
        features = self.lr_stem(packed.to(dtype))
        height, width = height // 16, width // 16
        features = features.reshape(b, frames, height, width, -1)
        if first:
            features = torch.cat((features[:, :1].expand(-1, 3, -1, -1, -1), features), dim=1)
        channels = features.shape[-1]
        grouped = features.reshape(b, -1, 4, height, width, channels).permute(0, 1, 3, 4, 2, 5).reshape(b, -1, 4 * channels)
        return self.lr_early_projection(grouped), self.lr_late_projection(features.reshape(b, -1, channels))

    def forward(self, latent, state, lr, dtype):
        """Decode one raw latent frame [B, 48, h, w] with its LQ frames [B, 3, 1 or 4, 16h, 16w] in [-1, 1].
        The first latent frame gives one RGB frame, every later one gives four."""
        b, _, height, width = latent.shape
        first = state.frame_index == 0
        early, late = self.encode_lr(lr, first, dtype)
        x = self.latent_projection(latent.permute(0, 2, 3, 1).to(dtype)).reshape(b, height * width, self.dim) + early
        x, state.backbone = self.backbone(x, state.backbone, state.rope, 1, height, width, self.window)
        x = self.temporal_projection(x).view(b, height, width, 4, self.dim).permute(0, 3, 1, 2, 4).reshape(b, 4 * height * width, self.dim) + late
        x, state.refinement = self.temporal_refinement(x, state.refinement, state.rope, 4, height, width, self.window)
        pixels = self.spatial_projection(x).view(b, 4, height, width, -1).permute(0, 1, 4, 2, 3).reshape(b * 4, -1, height, width)
        pixels = F.pixel_shuffle(pixels, 16).view(b, 4, 3, height * 16, width * 16).permute(0, 2, 1, 3, 4)
        state.frame_index += 1
        return pixels[:, :, 3:] if first else pixels
