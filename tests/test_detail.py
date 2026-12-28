"""Keep original detail: redrawn detail comes back, noise and blocks don't. CPU only, seconds:  python -I -X utf8 tests/test_detail.py"""
import sys
from pathlib import Path
sys.dont_write_bytecode = True; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import av, numpy as np, torch, torch.nn.functional as F
import hybrid_detail as KD

H, W = 240, 320; rng = np.random.default_rng(0); lw = torch.tensor([.299, .587, .114])


def blur(x, s):
    r = int(3 * s + .5); g = torch.exp(-torch.arange(-r, r + 1).float() ** 2 / (2 * s * s)); g /= g.sum(); c = x.shape[1]
    x = F.pad(x, (r,) * 4, mode="replicate")
    return F.conv2d(F.conv2d(x, g.view(1, 1, 1, -1).expand(c, 1, 1, -1), groups=c), g.view(1, 1, -1, 1).expand(c, 1, -1, 1), groups=c)


def frame(y): return av.VideoFrame.from_ndarray(np.repeat(y.clip(0, 255).astype(np.uint8)[..., None], 3, 2), format="rgb24").reformat(format="yuv420p")


def share(src, model, mode="auto", blocks=0.):
    t = lambda a: F.interpolate(torch.from_numpy(np.repeat(a[None], 3, 0)).float()[None] / 127.5 - 1, scale_factor=2, mode="bicubic")[0]
    D = KD.Detail(torch, F, blur, mode, (H, W), lw)
    for _ in range(9): x = D(t(model), t(src), blocks)
    assert bool(torch.isfinite(x).all()); return D.w[0, 0].numpy()


yy, xx = np.mgrid[0:H, 0:W]; base = 120 + 40 * np.sin(xx / 60) * np.cos(yy / 50); wire = base.copy(); wire[:, 160:162] = 220
w = share(wire, base); assert w[:, 159:163].min() > .7 and abs(w[:, :120].mean() - .25) < .02, "the wire comes back, the rest stays the model's"
assert share(wire, base, "strong")[:, :120].mean() > .4
l = share(wire, base, "light"); assert abs(l[:, :120].mean() - .12) < .02 and .45 < l[:, 159:163].min() <= .6, "light: less of the source everywhere"
noisy = share(wire + rng.normal(size=base.shape) * 8, base)
assert noisy[:, :120].mean() < .08 and noisy[:, 159:163].mean() > .4, "noise stays out, the wire still comes back"
assert share(wire, base, blocks=.9).max() == 0
mosaic = base.reshape(H // 8, 8, W // 8, 8).mean((1, 3)).repeat(8, 0).repeat(8, 1)
assert KD.blocks_of(frame(wire)) < KD.BLOCKS_FREE and KD.blocks_of(frame(base + rng.normal(size=base.shape) * 8)) < KD.BLOCKS_FREE
assert KD.blocks_of(frame(mosaic)) > KD.BLOCKS_FULL and KD.blocks_of(frame(base * 0)) == 0
f = frame(wire).reformat(format="yuv422p"); assert all(abs(KD.blocks_of(f.reformat(format=n)) - KD.blocks_of(f)) < .01 for n in ("yuyv422", "uyvy422")), "packed brightness and color"
print("detail: 9 checks passed")

# grain like the source: a grainy source gets about its own grain back, a clean one next to nothing
import hybrid_grain as GR
def grain(src_noise, out_noise):
    g = GR.Grain(torch, F, blur, (H, W), (2 * H, 2 * W), lw); q = np.random.default_rng(1)
    s = np.clip(base + q.normal(size=base.shape) * src_noise, 0, 255)
    o = F.interpolate(torch.from_numpy(base).float()[None, None], scale_factor=2, mode="bicubic")[0, 0]
    o = o + torch.from_numpy(q.normal(size=o.shape)).float() * out_noise
    plane = torch.cat([(64 + o * 876 / 255).round().clamp(0, 1023), torch.full((H, 2 * W), 512.)]).to(torch.int32)
    lr = torch.from_numpy(np.repeat(s.astype(np.uint8)[..., None], 3, 2)); before = plane.clone(); g(lr, plane, 2 * H, 1023, 0)
    m = lambda p: float(g.noise_of(g._down((p[:2 * H].float()[None, None] - 64) * 255 / 876)))
    return m(before), m(plane), float(g.noise_of(torch.from_numpy(s).float()[None, None]))
b, a, s = grain(6, 0); assert abs(a - s) < .25 * s and a > 3 * b, (b, a, s)
b, a, s = grain(0, 0); assert a - b < .2, (b, a, s)
g = GR.Grain(torch, F, blur, (H, W), (2 * H, 2 * W), lw); q = np.random.default_rng(2)
flat = torch.cat([torch.full((2 * H, 2 * W), 480), torch.full((H, 2 * W), 512)]).to(torch.int32); L = []
def shown(i, noise, cut=False):
    p = flat.clone()
    g(torch.from_numpy(np.clip(base + np.random.default_rng(i).normal(size=base.shape) * noise, 0, 255).astype(np.uint8)[..., None].repeat(3, 2)), p, 2 * H, 1023, i, cut)
    return p
for i in range(7): one = shown(i, 8, not i); L.append(float(g.amp))
c = shown(7, 0, True); assert float(g.amp) < .1 * L[-1], "a clean shot after a grainy one has none of its grain"
for i in range(8, 11): shown(i, 0)
shown(11, 8, True); assert abs(float(g.amp) / L[0] - 1) < .1, "and a grainy one after a clean one all of its own"
g.amp = None; g.n = 0; assert torch.equal(shown(0, 8, True), shown(0, 8, True)), "a frame's grain doesn't depend on what came before it"
print("grain: 5 checks passed")
