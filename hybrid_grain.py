"""Grain matched to the source: the model cleans the source's own grain and noise away, which is part of its look on grainy
footage. Per frame, the fine noise of the source and of the finished picture are measured the same way, at source resolution, on
the calmest areas; only what the source has more of is put back, as luma grain of the source's own pixel size, new every frame
(from the frame's number: the same again after a pause). Every shot is measured anew.
A clean source gets next to nothing. It runs last, on the encoder's 10-bit planes, so faces swapped in get it too."""
EVERY, FOLLOW, SEED = 4, .3, 4321      # measured every 4th frame, followed by 30% per measurement
VERSION = 1                            # part of the resume key (raise it only if grain of both kinds in one video would show)


class Grain:
    def __init__(self, torch, F, blur, src_hw, out_hw, lw):
        self.torch, self.F, self.blur, self.hw, self.ohw = torch, F, blur, tuple(src_hw), tuple(out_hw)
        self.lw = lw.view(1, 3, 1, 1) * 255; self.amp = None; self.n = 0; self._added = 0.
        self.gen = torch.Generator(device=lw.device).manual_seed(SEED)
        self.unit = float(self.noise_of(128 + self._down(self._field(1.))))        # what the measure says of grain 1

    def _field(self, a):                                                  # grain of the source's pixel size, at output size
        t, F = self.torch, self.F
        z = t.randn((1, 1, *self.hw), device=self.lw.device, generator=self.gen)
        return F.interpolate(z, size=self.ohw, mode="bicubic", align_corners=False) * a

    def _down(self, y): return self.F.interpolate(y, size=self.hw, mode="area")

    def noise_of(self, y):
        """typical fine noise (brightness codes of 255) of the calmest fifth of y (1,1,h,w); black bars and clipped areas don't count"""
        torch, F = self.torch, self.F
        n = F.avg_pool2d((y - self.blur(y, 1.0)).abs(), 8).flatten(); m = F.avg_pool2d(y, 8).flatten(); ok = (m > 24) & (m < 235)
        return torch.nan_to_num(torch.nanquantile(torch.where(ok, n, torch.full_like(n, float("nan"))), .2), nan=0.)

    @property
    def added(self):
        return float(self._added)

    def __call__(self, lr, plane, H, hi, frame, cut=False):
        """lr: the source frame (h,w,3) uint8 on the GPU; plane: the frame's (1.5H, W) I420 plane (10-bit codes up to hi), changed in place;
        frame: its number; cut: a shot starts here"""
        torch = self.torch; Y = plane[:H]; self.gen.manual_seed(SEED + frame)
        if cut: self.amp, self.n = None, 0
        if self.n % EVERY == 0:
            s = (lr.permute(2, 0, 1)[None].float() * (self.lw / 255)).sum(1, keepdim=True)
            o = self._down((Y.float()[None, None] - 64) * (255 / 876))
            miss = (self.noise_of(s).square() - self.noise_of(o).square()).clamp(min=0).sqrt() / self.unit
            self.amp = miss if self.amp is None else torch.lerp(self.amp, miss, FOLLOW)
        self.n += 1
        if frame % 50 == 0: self._added = self._added + self.amp            # stays on the GPU: no wait
        y = Y.float(); v = ((y - 64) / 876).clamp(0, 1)
        g = self._field(1.)[0, 0] * self.amp * (876 / 255) * (v * 20).clamp(max=1) * ((1 - v) * 20).clamp(max=1)      # none in black or white
        Y.copy_((y + g).round_().clamp_(0, hi).to(Y.dtype))
