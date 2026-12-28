"""Interlaced test pictures made from 60 moving ones a second: what comes back must be near them, and the same wherever reading starts.
CPU only, a few seconds:  python -I -X utf8 tests/test_deinterlace.py"""
import sys, tempfile
from fractions import Fraction
from pathlib import Path

sys.dont_write_bytecode = True; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, av
import deinterlace as D, recavsr_util as U

W, H, N = 320, 240, 90; checks = 0


def ok(x, what):
    global checks
    checks += 1; assert x, what


def field(i): y, x = np.mgrid[0:H, 0:W]; return (128 + 80 * np.sin((x + 3 * i) / 14) * np.cos(y / 21)).astype(np.uint8)


def film(f, order, codec, tb=None):
    with av.open(str(f), "w") as c:
        s = c.add_stream(codec, rate=Fraction(30000, 1001)); s.width, s.height, s.pix_fmt = W, H, "yuv420p"; s.bit_rate = 8_000_000
        for i in range(N):
            a, b = field(2 * i), field(2 * i + 1); y = a.copy(); k = 1 if order == "tff" else 0; y[k::2] = b[k::2]
            g = av.VideoFrame.from_ndarray(np.concatenate([y, np.full((H // 2, W), 128, np.uint8)]), format="yuv420p"); g.pts = i
            for p in s.encode(g): c.mux(p)
        for p in s.encode(None): c.mux(p)


luma = lambda f: f.to_ndarray(format="yuv420p")[:H].astype(float)
with tempfile.TemporaryDirectory() as t:
    for order, name in (("tff", "a.avi"), ("bff", "b.mkv"), ("tff", "c.mp4")):
        f = Path(t) / name; film(f, order, "libx264" if name != "a.avi" else "mpeg4")
        for mode, k in (("double", 2), ("same", 1)):
            d = D.make(f.with_suffix("." + mode + ".dei"), f, mode, order); i = U.probe(d); ok(abs(float(i["fps"]) - 29.97 * k) < .01, (name, mode, i["fps"]))
            with av.open(d) as c: pts = sorted(p.pts for p in c.demux(c.streams.video[0]) if p.pts is not None)
            with av.open(d) as c: L = [(x.pts, luma(x)) for x in c.decode(c.streams.video[0])]
            ok(len(pts) == len(L) == N * k and [p for p, _ in L] == pts, (name, mode, "times", len(pts), len(L))); fps = float(i["fps"])
            with av.open(d) as c: tb = c.streams.video[0].time_base
            ok([round(float((p - pts[0]) * tb) * fps) for p in pts] == list(range(N * k)), (name, mode, "frame numbers"))
            e = np.mean([np.abs(x - field(j * 2 // k))[8:-8, 8:-8].mean() for j, (_, x) in enumerate(L)][2:-2]); ok(e < 3, (name, mode, "picture", e))
            for at in (7, 61, N * k - 5):
                with av.open(d) as c:
                    v = c.streams.video[0]; c.seek(pts[max(0, at - 30)], stream=v, backward=True)
                    x = next(x for x in c.decode(v) if x.pts >= pts[at])
                    ok(x.pts == pts[at] and np.array_equal(luma(x), L[at][1]), (name, mode, "seek", at))


def hurt(b, drop=(), junk=()):
    """an AVI with empty entries (what capture programs write for a dropped frame) and with damaged frames"""
    u = lambda o: int.from_bytes(c[o:o + 4], "little"); c = bytearray(b); i = c.rindex(b"idx1") + 8; movi = c.index(b"movi")
    base = 0 if c[u(i + 8):u(i + 8) + 4] == c[i:i + 4] else movi
    for k in (*drop, *junk):
        o, z = base + u(i + 16 * k + 8), u(i + 16 * k + 12)
        if k in junk: c[o + 8:o + 8 + z] = bytes((x * 37 + 11) & 255 for x in range(z))
        else: c[i + 16 * k + 12:i + 16 * k + 16] = c[o + 4:o + 8] = bytes(4)
    return c


with tempfile.TemporaryDirectory() as t:
    a = Path(t) / "a.avi"; film(a, "tff", "mpeg4"); raw = a.read_bytes(); F = Fraction(30000, 1001)
    for name, drop, junk in (("drop", (20, 21, 50), ()), ("junk", (), (48,)), ("both", (13, 70), (24, 25)), ("key", (), (60,)), ("end", (88,), tuple(range(72, 88)))):
        f = Path(t) / (name + ".avi"); f.write_bytes(hurt(raw, drop, junk))
        with av.open(str(f)) as c: v = c.streams.video[0]; P = sorted(p.pts for p in c.demux(v) if p.pts is not None); tb = v.time_base
        g, holes = D.grid(P, tb, F); ok(g and holes == len(drop) and g["n"] == N, (name, "grid", g, holes))
        for mode, k in (("off", 1), ("double", 2)):
            d = D.make(f.with_suffix("." + mode + ".dei"), f, mode, "tff", g)
            with av.open(d) as c: pts = [p.pts for p in c.demux(c.streams.video[0])]
            with av.open(d) as c: L = [(x.pts, luma(x)) for x in c.decode(c.streams.video[0])]
            ok(len(L) == N * k and sorted(pts) == [p for p, _ in L], (name, mode, "times", len(pts), len(L)))
            if mode == "off" and drop: ok(np.array_equal(L[drop[0]][1], L[drop[0] - 1][1]), (name, "repeats"))
            for at in (15, 22, 52, 64, 75, N - 1):
                with av.open(d) as c:
                    v = c.streams.video[0]; c.seek(L[max(0, at * k - 30)][0], stream=v, backward=True)
                    x = next(x for x in c.decode(v) if x.pts >= L[at * k][0]); ok(x.pts == L[at * k][0], (name, mode, "seek", at))
                    ok(np.abs(luma(x) - L[at * k][1]).mean() < 6, (name, mode, "seek picture", at, np.abs(luma(x) - L[at * k][1]).mean()))
    f = Path(t) / "cut.mkv"                                              # cut without encoding again: no keyframe before frame 25, so nothing to see until then
    with av.open(str(Path(t) / "whole.mkv"), "w") as c:
        s = c.add_stream("libx264", rate=F, options={"g": "30", "keyint_min": "30", "sc_threshold": "0", "bf": "0"})
        s.width, s.height, s.pix_fmt = W, H, "yuv420p"
        for i in range(N):
            for p in s.encode(av.VideoFrame.from_ndarray(np.concatenate([field(i), np.full((H // 2, W), 128, np.uint8)]), format="yuv420p")): c.mux(p)
        for p in s.encode(None): c.mux(p)
    with av.open(str(Path(t) / "whole.mkv")) as a, av.open(str(f), "w") as c:
        v = a.streams.video[0]; s = c.add_stream_from_template(v); L = [p for p in a.demux(v) if p.pts is not None][5:]; t0 = L[0].pts
        for p in L: p.pts -= t0; p.dts = p.pts; p.stream = s; c.mux(p)
    with av.open(str(f)) as c: v = c.streams.video[0]; P = sorted(p.pts for p in c.demux(v) if p.pts is not None); g = D.grid(P, v.time_base, F)[0]
    d = D.make(Path(t) / "cut.dei", f, "off", "tff", g)
    for seek in (False, True):
        with av.open(d) as c:
            v = c.streams.video[0]
            if seek: c.seek(0, stream=v, backward=True)
            L = [luma(x) for x in c.decode(v)]
        ok(len(L) == N - 5 and np.array_equal(L[0], L[25]) and not np.array_equal(L[25], L[26]), ("cut", seek, len(L)))
    ok(U.scan(d, Path(t), nproc=2)["frames"] == N - 5, "cut scan")
    # 30, 10, then 60 fps
    f = Path(t) / "vfr.mkv"
    T = [round(i * 1000 / 29.97) for i in range(40)] + [2000 + 100 * i for i in range(10)] + [3000 + 17 * i for i in range(40)]
    with av.open(str(f), "w") as c:
        s = c.add_stream("libx264", rate=30); s.width, s.height, s.pix_fmt = W, H, "yuv420p"; s.codec_context.time_base = Fraction(1, 1000)
        for i, x in enumerate(T):
            g = av.VideoFrame.from_ndarray(np.concatenate([field(i), np.full((H // 2, W), 128, np.uint8)]), format="yuv420p")
            g.pts, g.time_base = x, Fraction(1, 1000)
            for p in s.encode(g): c.mux(p)
        for p in s.encode(None): c.mux(p)
    with av.open(str(f)) as c: v = c.streams.video[0]; P = sorted(p.pts for p in c.demux(v) if p.pts is not None); tb = v.time_base
    ok(D.grid(P, tb, F)[0] is None, "vfr is no grid"); g = D.even(P, tb)
    ok(g["n"] == round((P[-1] - P[0]) * tb * Fraction(g["fps"])) + 1, ("vfr length", g))
    d = D.make(Path(t) / "vfr.dei", f, "off", "tff", g); r = float(Fraction(g["fps"]))
    with av.open(d) as c: L = [(x.pts, luma(x)) for x in c.decode(c.streams.video[0])]
    ok(len(L) == g["n"], ("vfr frames", len(L), g))
    for k in (10, 70, g["n"] - 10):                                  # the picture of that moment, at most a frame off
        at = max(i for i, x in enumerate(T) if x <= k / r * 1000 + 20)
        ok(min(np.abs(L[k][1] - field(j)).mean() for j in range(max(0, at - 2), min(len(T), at + 2))) < 6, ("vfr picture", k))
        with av.open(d) as c:
            v = c.streams.video[0]; c.seek(L[max(0, k - 30)][0], stream=v, backward=True)
            x = next(x for x in c.decode(v) if x.pts >= L[k][0]); ok(x.pts == L[k][0] and np.array_equal(luma(x), L[k][1]), ("vfr seek", k))
    ok(D.grid([0, 1, 2, 2.6, 4], 1 / F, F)[0] is None and D.grid([0, 1, 5, 9, 11], 1 / F, F)[0] is None, "uneven times are no grid")
    f = Path(t) / "start.avi"; film(f, "tff", "mpeg4"); d = D.make(Path(t) / "start.dei", f, "double", "tff")      # .avi: reading from just after the start
    with av.open(d) as c: L = [(x.pts, luma(x)) for x in c.decode(c.streams.video[0])]
    for k in range(1, 9):
        for goal in (L[k][0], L[max(0, k - 2)][0]):
            with av.open(d) as c: v = c.streams.video[0]; x = next(x for x in D.frames_at(c, v, goal, L[k][0]) if x.pts >= L[k][0]); ok(x.pts == L[k][0] and np.array_equal(luma(x), L[k][1]), ("near the start", k))
    P = np.concatenate([[0], np.cumsum([20, 60] * 50)]); g = D.even(P, Fraction(1, 1000)); ok((g["fps"], g["n"]) == ("50", 201), ("half short, half long", g))
print(f"deinterlace: {checks} checks passed")
