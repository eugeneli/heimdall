"""Makes the app's pictures in gui/icons: the icon (heimdall.png, heimdall.ico) and the start screen's bridge (bridge.png).
python -I gui/art.py   (needs Pillow and NumPy; the files are in the repo, so this only runs when they change)

The H is drawn from rectangles, not from a font; the bridge is the Bifrost, the rainbow bridge Heimdall watches."""
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageChops

OUT = Path(__file__).resolve().parent / "icons"
RAINBOW = [(232, 72, 60), (240, 138, 44), (245, 195, 59), (95, 179, 106), (63, 134, 198), (122, 85, 176)]
BG = (23, 22, 28)


def icon(S=1024, K=2, Z=1.22):
    """a gold H in front of the Bifrost, on a dark rounded square"""
    N = S * K; u = N / 1024
    im = Image.new("RGBA", (N, N), (0, 0, 0, 0)); ImageDraw.Draw(im).rounded_rectangle([0, 0, N - 1, N - 1], radius=int(N * .22), fill=BG)
    corner = Image.new("L", (N, N), 0); ImageDraw.Draw(corner).rounded_rectangle([0, 0, N - 1, N - 1], radius=int(N * .22), fill=255)
    band = Image.new("RGBA", (N, N), (0, 0, 0, 0)); g = ImageDraw.Draw(band); w = N * .055
    for i, c in enumerate(RAINBOW):
        o = (i - 3) * w; g.polygon([(-N * .1, N * .95 + o), (N * 1.1, N * .05 + o), (N * 1.1, N * .05 + o + w), (-N * .1, N * .95 + o + w)], fill=c)
    im.alpha_composite(Image.composite(band, Image.new("RGBA", (N, N), (0, 0, 0, 0)), corner))
    m = Image.new("L", (N, N), 0); d = ImageDraw.Draw(m); z = lambda v: (512 + (v - 512) * Z) * u
    def R(x0, y0, x1, y1): d.rectangle([z(x0), z(y0), z(x1), z(y1)], fill=255)
    for x in (300, 604): R(x, 250, x + 120, 774); R(x - 46, 230, x + 166, 280); R(x - 46, 744, x + 166, 794)      # stems, slab serifs
    R(410, 470, 614, 548)
    sh = Image.new("RGBA", (N, N), (0, 0, 0, 0)); sh.putalpha(m.filter(ImageFilter.GaussianBlur(N * .012)).point(lambda v: v * .8))
    im.alpha_composite(sh, (int(N * .008), int(N * .016)))
    rim = Image.new("RGBA", (N, N), (40, 26, 8, 255))
    rim.putalpha(m.filter(ImageFilter.GaussianBlur(N * .01)).point(lambda v: 255 if v > 8 else 0)); im.alpha_composite(rim)
    y = np.linspace(0, 1, N)[:, None] * np.ones((1, N)); t = np.sin(y * 7.5 + .6) * .5 + .5; lo, hi = np.array([150, 100, 30]), np.array([255, 226, 140])
    gold = Image.fromarray((lo + (hi - lo) * t[..., None]).astype(np.uint8), "RGB").convert("RGBA")
    gold.paste((255, 240, 190, 255), (0, 0), ImageChops.subtract(m, m.filter(ImageFilter.GaussianBlur(N * .006)).point(lambda v: 255 if v > 250 else 0)))
    gold.putalpha(m); im.alpha_composite(gold); return im.resize((S, S), Image.LANCZOS)


def bridge(W=1600, H=900, strength=.22, sat=.95):
    """the start screen's background: a soft band of the rainbow's colors that bends a little as it rises, fading at both ends"""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32); t = xx / W; cy = H * 1.0 - t * H * .85 - H / 700 * 60 * np.sin(np.pi * t)
    n = len(RAINBOW); u = (yy - cy) / (H / 700 * 26 * n) + .5; k = np.clip(u, 0, 1) * (n - 1); i = np.clip(k.astype(int), 0, n - 2); f = k - i
    A = np.array(RAINBOW, np.float32); c = A[i] * (1 - f[..., None]) + A[i + 1] * f[..., None]; g = c.mean(2, keepdims=True); c = g + (c - g) * sat
    a = np.clip(1 - np.abs(u - .5) * 2, 0, 1) ** 1.5 * np.sin(np.pi * t) ** .8 * strength
    bg = np.array([21, 21, 22], np.float32)                                    # Theme.bg
    return Image.fromarray(np.clip(bg + (c - bg) * a[..., None], 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(4 * H / 700))


if __name__ == "__main__":
    i = icon(); i.resize((256, 256), Image.LANCZOS).save(OUT / "heimdall.png", optimize=True)
    i.save(OUT / "heimdall.ico", sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    bridge().save(OUT / "bridge.png", optimize=True)
    print("made", *(f"{p.name} {p.stat().st_size // 1024} KB" for p in OUT.glob("heimdall.*")), f"bridge.png {(OUT / 'bridge.png').stat().st_size // 1024} KB")
