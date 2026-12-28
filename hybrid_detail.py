"""Keep original detail: the source picture mixed back into the model's, mostly where the two disagree.

The model sharpens outlines well but redraws what is thin or small (wires, logos, print, stitching). Both pictures are compared
at the source's own resolution, so only what the source can really show counts. Where they agree, a small fixed share of the
source takes the plastic look off; where they differ, the share rises. Noise and compression blocks also make them differ, and
those must not come back: the noise of each frame is measured on its calmest areas, raises the limit and lowers the fixed share;
steps on the 8-pixel grid of old codecs fade the whole mix out.
"""
MODES = {"light": dict(floor=.12, top=.60, start=2.0, width=4.0), "auto": dict(floor=.25, top=.90, start=1.5, width=4.0),
         "strong": dict(floor=.45, top=.95, start=1.0, width=3.0)}
NOISE_FREE, NOISE_FULL, PER_NOISE = 1.2, 3.0, 2.5     # brightness codes (of 255): no effect below, no fixed share above, limit raised per code
BLOCKS_FREE, BLOCKS_FULL = .4, .8                     # blocks_of(): normal videos stay <= .39, the bad frames of a starved MPEG-4 file are at .9-1.5


def blocks_of(f):
    """how unevenly the brightness steps between neighbours are spread over the 8-pixel grid of a decoded frame (CPU, about 1 ms).
    Taken before the deblocking: that hides the grid from a measure, not from the eye"""
    import numpy as np
    if f.format.name[:4] in ("yuyv", "uyvy", "yvyu"): f = f.reformat(format="yuv422p")      # brightness and color in one plane
    p = f.planes[0]
    y = f.to_ndarray(format="gray") if f.format.components[0].bits != 8 or f.format.name[:3] in ("rgb", "bgr") else np.frombuffer(p, np.uint8).reshape(-1, p.line_size)[:f.height, :f.width]
    r = 0.
    for z in (y, y.T):
        z = z[::2].astype(np.int16); d = np.minimum(np.abs(z[:, 1:] - z[:, :-1]), 6); ok = (z[:, 1:] > 24) & (z[:, 1:] < 235); n = d.shape[1] // 8 * 8
        if ok.mean() < .05: return 0.                            # (nearly) black or white: nothing to measure
        s = (d * ok)[:, :n].sum(0).reshape(-1, 8).sum(0) / np.maximum(1, ok[:, :n].sum(0).reshape(-1, 8).sum(0))
        r += (s.max() - s.min()) / max(.05, s.mean()) / 2
    return float(r)


def calm_noise(torch, F, blur, y):
    """typical fine noise (brightness codes of 255) of the calmest fifth of y (1,1,h,w); black bars and clipped areas don't count"""
    n = F.avg_pool2d((y - blur(y, 1.0)).abs(), 8).flatten(); m = F.avg_pool2d(y, 8).flatten(); ok = (m > 24) & (m < 235)
    return torch.nan_to_num(torch.nanquantile(torch.where(ok, n, torch.full_like(n, float("nan"))), .2), nan=0.)


# part of the resume key; first: version of the code below
def rules(mode):
    return [3, MODES[mode], NOISE_FREE, NOISE_FULL, PER_NOISE, BLOCKS_FREE, BLOCKS_FULL]


class Detail:
    """Frames of one piece in order, x: the model's, s: the source at output size, both (3,H,W) float [-1,1];
    blocks: blocks_of() the source frame. reset() at a cut."""

    def __init__(self, torch, F, blur, mode, src_hw, lw):
        self.torch, self.F, self.blur, self.p, self.hw, self.lw = torch, F, blur, MODES[mode], tuple(src_hw), (lw * 127.5).view(1, 3, 1, 1)
        self.reset()

    def reset(self): self.w = self.y = self.noise = self.blocks = None; self.i = 0

    def noise_of(self, y): return calm_noise(self.torch, self.F, self.blur, y)

    def weight(self, x, s, blocks):
        """share of the source, (1,1,h,w) at source resolution"""
        torch, F, p = self.torch, self.F, self.p
        a, b = (F.interpolate(v[None], size=self.hw, mode="area") for v in (x, s)); d = (self.blur(a - b, .6).abs() * self.lw).sum(1, keepdim=True)
        y = ((b + 1) * self.lw).sum(1, keepdim=True)
        if self.i % 8 == 0: n = self.noise_of(y); self.noise = n if self.noise is None else torch.lerp(self.noise, n, .5)
        self.i += 1
        over = (self.noise - NOISE_FREE).clamp(min=0); floor = p["floor"] * (1 - over / (NOISE_FULL - NOISE_FREE)).clamp(min=0)
        w = floor + (p["top"] - floor) * ((self.blur(d, 1.4) - p["start"] - PER_NOISE * over) / p["width"]).clamp(0, 1)
        self.blocks = blocks if self.blocks is None else max(blocks, self.blocks + .05 * (blocks - self.blocks))      # up at once, down slowly
        w = w * min(1., max(0., (BLOCKS_FULL - self.blocks) / (BLOCKS_FULL - BLOCKS_FREE)))
        if self.w is not None:                                   # no pumping: follow slowly, at once where the picture itself changes
            w = torch.lerp(self.w, w, .25 + .75 * (self.blur((y - self.y).abs(), 1.0) / 6).clamp(0, 1))
        self.w, self.y = w, y; return w

    def __call__(self, x, s, blocks):
        return self.torch.lerp(x, s, self.F.interpolate(self.weight(x, s, blocks), size=x.shape[-2:], mode="bilinear")[0])
