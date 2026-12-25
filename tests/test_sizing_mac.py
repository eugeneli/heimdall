"""python -I -X utf8 tests/test_sizing_mac.py    the Mac's size rules with invented Macs and videos; runs anywhere, no GPU"""
import sys
from pathlib import Path
sys.dont_write_bytecode = True; sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gui"))
real, sys.platform = sys.platform, "darwin"; import sizing as S; sys.platform = real
C = "Apple M2 Pro"; T24, T32, T64 = (S.default_limit(C, g) for g in (24, 32, 64)); n = 0


def ok(x, what):
    global n; n += 1; assert x, what


# measured in full renders on the M2 Pro (source, model size, two pieces at a time?, GB): estimates are not below them
for src, e, two, gb in (((640, 360), (1408, 792), True, 13.39), ((640, 360), (1920, 1080), True, 19.36), ((1920, 1080), (1920, 1080), True, 23.21), ((736, 416), (1472, 832), True, 10.4), ((736, 416), (1920, 1088), True, 13.06),
                        ((640, 360), (1408, 792), False, 11.39), ((640, 360), (1920, 1080), False, 15.02), ((1920, 1080), (1920, 1080), False, 17.61)):
    x = S.formula_gb(*e, src, S.FULL if two else S.LEAN); ok(gb - .1 <= x, (src, e, two, gb, x))
for g, t in ((24, T24), (32, T32), (64, T64)):
    lo, hi = S.limit_range(g); ok(lo <= t <= hi < g and S.hard_cap(C, g, hi) < g, (g, lo, t, hi)); ok(g - t >= 8, "room for macOS and other programs")
    for src in ((640, 480), (720, 404), (720, 576), (480, 352), (1280, 720)):
        w, h = S.suggest(*src, t); ok(w / src[0] >= 1.25 and (S.resident(w, h, t, (), src) == 30 or (g, src[0]) == (24, 1280)), (g, src, w, h))      # at full speed (720p on 24 GB: one piece at a time)
        for o in S.size_options(*src, t): ok(not o["fits"] or o["peak_gb"] <= t + .01, o)
ok(S.resident(1920, 1080, T32, (), (1920, 1080)) == -1 and S.suggest(1920, 1080, T32) == (1920, 1080), "1080p on 32 GB: one piece at a time")
x = S.too_large(1920, 1080, T24, False, S.limit_range(24)[1]); ok("memory limit of at least" in x, x)
x = S.too_large(3840, 2160, T32, False, S.limit_range(32)[1]); ok("on this Mac" in x and "a Mac with about" in x and "GPU" not in x, x)
ok([S.card_status(c, g)[0] for c, g in ((C, 32), ("Apple M4", 32), (C, 16), ("Apple M1", 8), ("", 0))] == ["ok", "untested", "too_small", "too_small", "none"], "which Macs")
ok(S.ms_per_frame(1408, 792, blocks=-1)[0] > 1.2 * S.ms_per_frame(1408, 792)[0], "one piece at a time takes longer")
print(f"sizing on a Mac: {n} checks passed")
