"""Makes the app's pictures in gui/icons: the icon (heimdall.png, heimdall.ico) and the start screen's bridge and H (bridge.jpg, h.png).
python -I gui/art.py   (needs Pillow and NumPy; the files are in the repo, so this only runs when they change)

The H is drawn from rectangles, not from a font; the bridge is the Bifrost, the rainbow bridge Heimdall watches."""
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageChops

OUT = Path(__file__).resolve().parent / "icons"
RAINBOW = [(232, 72, 60), (240, 138, 44), (245, 195, 59), (95, 179, 106), (63, 134, 198), (122, 85, 176)]
BG = (23, 22, 28)
BACK = (11, 11, 13)                                # Theme.bg


def letter(N, Z):
    """the gold H, Z times its size in an N x N picture: its shape and its picture"""
    m = Image.new("L", (N, N), 0); d = ImageDraw.Draw(m); z = lambda v: (512 + (v - 512) * Z) * N / 1024
    def R(x0, y0, x1, y1): d.rectangle([z(x0), z(y0), z(x1), z(y1)], fill=255)
    for x in (300, 604): R(x, 250, x + 120, 774); R(x - 46, 230, x + 166, 280); R(x - 46, 744, x + 166, 794)      # stems, slab serifs
    R(410, 470, 614, 548)
    y = np.linspace(0, 1, N)[:, None] * np.ones((1, N)); t = np.sin(y * 7.5 + .6) * .5 + .5; lo, hi = np.array([150, 100, 30]), np.array([255, 226, 140])
    gold = Image.fromarray((lo + (hi - lo) * t[..., None]).astype(np.uint8), "RGB").convert("RGBA")
    gold.paste((255, 240, 190, 255), (0, 0), ImageChops.subtract(m, m.filter(ImageFilter.GaussianBlur(N * .006)).point(lambda v: 255 if v > 250 else 0)))
    gold.putalpha(m); return m, gold


def big_h(S=600, N=1200):
    """the H on the start screen, with a soft shadow"""
    m, gold = letter(N, 1.5); s = Image.new("RGBA", (N, N), (8, 6, 4, 0)); s.putalpha(m.filter(ImageFilter.GaussianBlur(N * .025)).point(lambda v: min(255, int(v * 1.25))))
    s.alpha_composite(gold); return s.resize((S, S), Image.LANCZOS)


def icon(S=1024, K=2, Z=1.22):
    """a gold H in front of the Bifrost, on a dark rounded square"""
    N = S * K
    im = Image.new("RGBA", (N, N), (0, 0, 0, 0)); ImageDraw.Draw(im).rounded_rectangle([0, 0, N - 1, N - 1], radius=int(N * .22), fill=BG)
    corner = Image.new("L", (N, N), 0); ImageDraw.Draw(corner).rounded_rectangle([0, 0, N - 1, N - 1], radius=int(N * .22), fill=255)
    band = Image.new("RGBA", (N, N), (0, 0, 0, 0)); g = ImageDraw.Draw(band); w = N * .055
    for i, c in enumerate(RAINBOW):
        o = (i - 3) * w; g.polygon([(-N * .1, N * .95 + o), (N * 1.1, N * .05 + o), (N * 1.1, N * .05 + o + w), (-N * .1, N * .95 + o + w)], fill=c)
    im.alpha_composite(Image.composite(band, Image.new("RGBA", (N, N), (0, 0, 0, 0)), corner))
    m, gold = letter(N, Z)
    sh = Image.new("RGBA", (N, N), (0, 0, 0, 0)); sh.putalpha(m.filter(ImageFilter.GaussianBlur(N * .012)).point(lambda v: v * .8))
    im.alpha_composite(sh, (int(N * .008), int(N * .016)))
    rim = Image.new("RGBA", (N, N), (40, 26, 8, 255))
    rim.putalpha(m.filter(ImageFilter.GaussianBlur(N * .01)).point(lambda v: 255 if v > 8 else 0)); im.alpha_composite(rim)
    im.alpha_composite(gold); return im.resize((S, S), Image.LANCZOS)


def bridge(W=2220, H=1350, K=2):
    """the start screen's background: the Bifrost as an arc of six stripes, brightest in the middle where the H stands"""
    s = W / 1480; yy, xx = np.mgrid[0:H * K, 0:W * K].astype(np.float32) / K / s
    u = (1165 - np.hypot(xx - 740, yy - 1395)) / 27; i = np.floor(u).astype(int)                    # which stripe; 0 is the outer one
    a = np.where((i >= 0) & (i < 6), np.exp(-((xx - 740) / 560) ** 2), 0)[..., None]
    c = np.array(RAINBOW, np.float32)[np.clip(i, 0, 5)] * a * (np.clip(1 - np.abs(u - i - .5) * 2, 0, 1)[..., None] * .1 + .93)
    small = lambda x: Image.fromarray(np.clip(x, 0, 255).astype(np.uint8)).resize((W, H), Image.LANCZOS)
    c = small(c); a = np.asarray(small(a[..., 0] * 255), np.float32)[..., None] / 255; glow = np.asarray(c.filter(ImageFilter.GaussianBlur(W / 26)), np.float32)
    out = np.asarray(c, np.float32) + (np.array(BACK, np.float32) + glow * .55) * (1 - a) + np.random.default_rng(4).normal(0, 1.3, (H, W, 1))      # (the noise hides steps)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


if __name__ == "__main__":
    i = icon(); i.resize((256, 256), Image.LANCZOS).save(OUT / "heimdall.png", optimize=True)
    i.save(OUT / "heimdall.ico", sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    bridge().save(OUT / "bridge.jpg", quality=90, subsampling=0, optimize=True); big_h().save(OUT / "h.png", optimize=True)
    print("made", *(f"{p.name} {p.stat().st_size // 1024} KB" for p in [*OUT.glob("heimdall.*"), OUT / "bridge.jpg", OUT / "h.png"]))
