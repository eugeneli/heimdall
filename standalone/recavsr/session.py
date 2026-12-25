# Modified for this project (see NOTICE). Apache-2.0.
"""Driving one video through the streaming model: block schedule and the per-video state of the FlashDecoder."""
import torch

from latent_stats import MEAN, STD

from .dit import BODY_FRAMES, PREFIX_FRAMES
from .flashdecoder import DecoderState

STRIDE = 32  # pixels per token: the VAE's 16 and the 2x2 patch
WINDOW = (22, 40)  # self-attention window in tokens (height, width), the release's default


def padded_size(height, width):
    return height + (-height) % STRIDE, width + (-width) % STRIDE


def block_schedule(total):
    """(first frame, valid frames, block length): 21 frames, then 8 at a time; the last block is padded."""
    start = 0
    while start < total:
        block = PREFIX_FRAMES if start == 0 else BODY_FRAMES
        valid = min(block, total - start)
        yield start, valid, block
        start += valid


class DecoderStream:
    """The FlashDecoder's state for one video; decodes a block of latents frame by frame."""

    def __init__(self, decoder, device, dtype):
        self.decoder, self.dtype = decoder, dtype
        self.state = DecoderState(decoder)
        self.mean = MEAN.to(device=device, dtype=dtype)
        self.std = STD.to(device=device, dtype=dtype)

    def step(self, latents, lq):
        """Yield [1, 3, 1 or 4, H, W] RGB in [-1, 1] per latent frame, given the block's LQ frames."""
        offset = 0
        for i in range(latents.shape[2]):
            take = 1 if self.state.frame_index == 0 else 4
            raw = latents[:, :, i].to(self.dtype) * self.std[:, :, 0] + self.mean[:, :, 0]
            x = lq[:, :, offset:offset + take]
            if x.dtype == torch.uint8: x = x.float().div_(127.5).sub_(1.0)
            yield self.decoder(raw, self.state, x, self.dtype).clamp(-1, 1)
            offset += take
