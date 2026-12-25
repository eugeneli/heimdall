"""Per-video attention state of the streaming transformer: the routed KV history of each block and the
rolling temporal RoPE. Ported from ReCaVSR's runtime/cache.py and runtime/rope.py (Apache-2.0)."""
import torch

ROPE_WINDOW = 22  # latent frames the checkpoint was trained to see; positions roll inside it

# recent frames kept, periodic anchors kept
ACTIONS = {
    "none": (0, False),
    "recent_1": (1, False),
    "recent_2": (2, False),
    "recent_4": (4, False),
    "anchor": (0, True),
    "recent_2_anchor": (2, True),
    "recent_4_anchor": (4, True),
}


def retained_frames(indices, action, initial, stride, anchors):
    """The chronological union of the newest `recent` frames and the last `anchors` periodic anchors."""
    recent, use_anchor = ACTIONS[action]
    keep = set(indices[-recent:]) if recent else set()
    if use_anchor:
        keep.update([i for i in indices if i >= initial and (i - initial) % stride == 0][-anchors:])
    return tuple(i for i in indices if i in keep)


class KVCache:
    """Bounded KV storage of one block, indexed by absolute latent frame. Retention picks logical frames;
    a frame keeps its physical slot until evicted, so nothing is recomputed when the RoPE origin moves."""

    def __init__(self, action, initial, stride, anchors):
        self.action, self.initial, self.stride, self.anchors = action, initial, stride, anchors
        recent, use_anchor = ACTIONS[action]
        self.capacity = recent + (anchors if use_anchor else 0)
        self.key = self.value = None
        self.frame_to_slot = {}
        self.next_frame = 0

    def commit(self, key, value, frames, start):
        """Copy the newly retained planes of this block's spatially rotated keys and values."""
        if start != self.next_frame:
            raise ValueError("KV commits must be consecutive blocks")
        span = key.shape[1] // frames
        candidates = tuple(sorted(self.frame_to_slot)) + tuple(range(start, start + frames))
        selected = retained_frames(candidates, self.action, self.initial, self.stride, self.anchors)
        self.next_frame += frames
        if not self.capacity:
            return
        if self.key is None:
            shape = (key.shape[0], self.capacity * span, *key.shape[2:])
            self.key, self.value = key.new_empty(shape), value.new_empty(shape)
        self.frame_to_slot = {i: s for i, s in self.frame_to_slot.items() if i in selected}
        free = iter(sorted(set(range(self.capacity)) - set(self.frame_to_slot.values())))
        for i in selected:
            if i in self.frame_to_slot:
                continue
            slot = next(free)
            offset = i - start
            self.key[:, slot * span:(slot + 1) * span].copy_(key[:, offset * span:(offset + 1) * span])
            self.value[:, slot * span:(slot + 1) * span].copy_(value[:, offset * span:(offset + 1) * span])
            self.frame_to_slot[i] = slot


def rotary_table(dim, size, device):
    """cos/sin per rotary pair, [size, dim // 2], from float64 angles like diffusers' get_1d_rotary_pos_embed."""
    freqs = 1.0 / (10000.0 ** (torch.arange(0, dim, 2, dtype=torch.float64, device=device) / dim))
    angles = torch.outer(torch.arange(size, dtype=torch.float64, device=device), freqs)
    return angles.cos().float(), angles.sin().float()


class RollingRoPE:
    """Spatial RoPE tables for the token grid, and temporal tables over the bounded rolling window."""

    def __init__(self, head_dim, height, width, device):
        self.height, self.width = height, width
        spatial = 2 * (head_dim // 6)
        temporal = head_dim - 2 * spatial
        self.temporal_cos, self.temporal_sin = rotary_table(temporal, ROPE_WINDOW, device)
        ch, sh = rotary_table(spatial, height, device)
        cw, sw = rotary_table(spatial, width, device)
        ones = torch.ones((height, width, temporal // 2), device=device)
        self.spatial_cos = torch.cat((ones, ch[:, None].expand(-1, width, -1), cw[None].expand(height, -1, -1)), -1).reshape(1, 1, height * width, 1, head_dim // 2)
        self.spatial_sin = torch.cat((torch.zeros_like(ones), sh[:, None].expand(-1, width, -1), sw[None].expand(height, -1, -1)),
                                     -1).reshape(1, 1, height * width, 1, head_dim // 2)
        self.rotations = {}

    def spatial_rotation(self, frames):
        """The spatial RoPE as [1, frames * H * W, 1, pairs, 2, 2] rotation matrices for comfy-kitchen's apply_rope1."""
        if frames not in self.rotations:
            cos, sin = self.spatial_cos.flatten(0, 3), self.spatial_sin.flatten(0, 3)
            self.rotations[frames] = torch.stack((cos, -sin, sin, cos), -1).view(1, 1, -1, cos.shape[-1], 2, 2).expand(1, frames, -1, -1, -1, -1).reshape(1, -1, 1, cos.shape[-1], 2, 2)
        return self.rotations[frames]
