"""Fixes that overlap, put in and taken out in every order: what is left must be the video as if the others had never been there.
CPU only, about half a minute:  python -I -X utf8 tests/test_fixes.py"""
import json, sys, tempfile
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]; sys.dont_write_bytecode = True; sys.path[:0] = [str(ROOT), str(ROOT / "gui")]
import numpy as np
import fixes as X

W, H, N, FPS = 320, 240, 60, Fraction(30000, 1001); checks = 0


def picture(i, k=0):
    y, x = np.mgrid[0:H, 0:W].astype(np.float32); Y = 400 + 200 * np.sin((x + 2 * i) / 25 + k) * np.cos(y / 19 + k)
    return np.concatenate([Y, np.full((H // 2, W), 512 + 30 * k)]).astype(np.uint16)


def make_fix(d, lo, hi, box, level):
    d.mkdir(); P = np.array([[box[0] + i * .5, box[1], *box[2:]] for i in range(hi - lo)], np.float32); f = X.feather_of(P, False)
    r = X.region_of(P, f, (W, H))
    (d / "fix.json").write_text(json.dumps(dict(lo=lo, hi=hi, out=[W, H], region=r, feather=f, whole=False, fade=[True, True], path=P.tolist())))
    for v, g in (("span", lambda i: np.full((r[3] * 3 // 2, r[2]), level, np.uint16)), ("current", lambda i: X.cut_out(picture(i), *r))):
        o = X.Out(d / f"raw_{v}.mp4", r[2], r[3], FPS, 4); [o.add(g(i)) for i in range(lo, hi)]; o.close()


def video(f):
    """as the full render's writer makes it, with a keyframe at frame 20 and 40"""
    import av, fast_recavsr as R
    w = SimpleNamespace(av=av, w=W, h=H, fps=FPS, preset="fast", crf=10); R.Writer.open(w, f)
    for i in range(N):
        g = av.VideoFrame.from_ndarray(picture(i), format="yuv420p10le"); g.color_range = g.colorspace = 1; g.pts = i; g.pict_type = 1 if i % 20 == 0 else 0
        for p in w.s.encode(g): w.c.mux(p)
    for p in w.s.encode(None): w.c.mux(p)
    w.c.close()


def frames(f): c = X.Clip(f); L = [c.get(i).astype(int) for i in range(N)]; c.close(); return L


def same(a, b, what):
    global checks
    checks += 1; w = max(np.abs(p - q).mean(axis=1).max() for p, q in zip(a, b)); assert w < 14, (what, w)       # encoded twice, so never exactly equal


def put(src, out, ops):
    for d, _, _ in ops: X.accept(d, False)
    n = X.splice(src, out, [X.Patch(d, v, u, d.name) for d, v, u in ops], 0, 10, "fast"); assert 0 < n <= N


with tempfile.TemporaryDirectory() as t:
    t = Path(t); base = t / "base.mp4"; video(base)
    make_fix(t / "A", 10, 35, (120, 110, 90, 80), 250); make_fix(t / "B", 22, 50, (160, 130, 100, 70), 800); A, B = t / "A", t / "B"
    F = [dict(id="A", lo=10, hi=35), dict(id="B", lo=22, hi=50)]
    def ops(undo):
        out, again = X.unwind(F, [f for f in F if f["id"] in undo])
        return [(t / f["id"], "span", True) for f in out] + [(t / f["id"], "span", False) for f in again]
    put(base, t / "onlyB.mp4", [(B, "span", False)]); put(base, t / "onlyA.mp4", [(A, "span", False)])
    put(base, t / "AB.mp4", [(A, "span", False), (B, "span", False)]); X.accept(A); X.accept(B)
    orig, oa, ob, ab = (frames(t / f"{n}.mp4") for n in ("base", "onlyA", "onlyB", "AB")); assert max(np.abs(p - q).mean() for p, q in zip(orig, ab)) > 20
    put(t / "AB.mp4", t / "1.mp4", ops("B")); same(frames(t / "1.mp4"), oa, "B taken out")
    put(t / "AB.mp4", t / "2.mp4", ops("AB")); same(frames(t / "2.mp4"), orig, "both taken out")
    put(t / "AB.mp4", t / "3.mp4", ops("A")); same(frames(t / "3.mp4"), ob, "A taken out from under B"); X.accept(B)
    put(t / "3.mp4", t / "4.mp4", [(B, "span", True)]); same(frames(t / "4.mp4"), orig, "then B as well")
    # a preview: the whole picture, from a file that starts 5 frames earlier, also into a video of another size
    d = t / "P"; d.mkdir(); o = X.Out(d / "raw_preview.mp4", W, H, FPS, 4); [o.add(picture(i, 2)) for i in range(5, 40)]; o.close()
    (d / "fix.json").write_text(json.dumps(dict(lo=10, hi=40, first=5, out=[W, H], region=[0, 0, W, H], feather=0, whole=True, fade=[False, True], path=[[W / 2, H / 2, W, H]] * 30)))
    put(base, t / "p.mp4", [(d, "preview", False)]); got = frames(t / "p.mp4")
    same(got[10:32], [picture(i, 2).astype(int) for i in range(10, 32)], "a preview"); same(got[:10] + got[40:], orig[:10] + orig[40:], "around it")
    fade = lambda f, v, *x: (lambda p: (p.within(*x).fade, p.close())[0])(X.Patch(f, v)); checks += 1
    assert [list(map(bool, L)) for L in (fade(d, "preview", 0, N), fade(d, "preview", 0, 40), fade(A, "span", 10, 35))] == [[False, True], [False, False], [True, True]], "no fade where the video ends"
    big = (W * 3 // 2, H * 3 // 2); y = np.full((big[1] * 3 // 2, big[0]), 300, np.uint16); p = X.Patch(d, "preview", out=big); p.blend(12, y, FPS); p.close(); checks += 1
    assert abs(y[:big[1]].mean() - picture(12, 2)[:H].mean()) < 4 and abs(y[big[1]:].mean() - 572) < 4, "another size"
    p = X.Patch(A, "span", out=big); m = p.mask(12); checks += 1
    assert all(abs(q - 1.5 * r) <= 3 for q, r in zip(p.region, X.Patch(A, "span").region)) and m.shape == (p.region[3], p.region[2]) and m.max() > .3 and p.picture(12).shape == (p.region[3] * 3 // 2, p.region[2]), "a fix in another size"; p.close()
    # the same with 8 bits: the video stays 8-bit with its own encoder headers, and what a fix doesn't touch stays as it was
    import av, os; os.environ["RENDER_CODEC"] = "x264-8"; b8 = t / "base8.mp4"; video(b8); put(b8, t / "B8.mp4", [(B, "span", False)])
    for f in (b8, t / "B8.mp4"):
        with av.open(str(f)) as c: v = c.streams.video[0]; assert (v.pix_fmt, v.codec_context.profile) == ("yuv420p", "High"), (v.pix_fmt, v.codec_context.profile); checks += 1
    same(frames(b8), frames(base), "8 bits, no fix"); same(frames(t / "B8.mp4"), frames(t / "onlyB.mp4"), "8 bits, one fix"); del os.environ["RENDER_CODEC"]
print(f"fixes: {checks} checks passed")
