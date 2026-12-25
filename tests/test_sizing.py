"""python -I -X utf8 tests/test_sizing.py    invented cards and videos, no GPU"""
import sys
from pathlib import Path
sys.dont_write_bytecode = True; sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gui"))
real, sys.platform = sys.platform, "win32"; import sizing as S; sys.platform = real      # NVIDIA's rules, wherever this runs

C, TOTAL = "NVIDIA GeForce RTX 5070", 11.94; T = S.default_limit(C, TOTAL)
n = 0
def eq(a, b, what):
    global n; n += 1
    assert a == b, f"{what}: got {a}, expected {b}"

# the 12 GB card that was measured
eq(S.suggest(640, 480, T), (1408, 1056), "640x480 on 12 GB")
eq(S.suggest(480, 352, T), (1440, 1056), "480x352 on 12 GB")
assert S.suggest(576, 320, T)[0] <= 576 * 3.02
for sw, sh in ((640, 480), (480, 352), (576, 320), (736, 414), (720, 404), (1280, 720), (960, 540), (320, 240), (404, 720), (852, 480)):
    O = S.size_options(sw, sh, T); assert O and O[0]["suggested"] and O[0]["fits"], (sw, sh)
    for o in O:
        assert o["w"] % 32 == 0 and o["h"] % 2 == 0 and abs(o["w"] / o["h"] / (sw / sh) - 1) < .005, o
        assert o["fits"] or o["needs"], o
    assert O[0]["w"] / sw <= 3.02 and all(o["w"] >= sw for o in O); assert all(o["peak_gb"] <= T + .01 for o in O if o["fits"])
    P = S.output_options(sw, sh, (O[0]["w"], O[0]["h"])); assert P and all(w % 2 == 0 and h % 2 == 0 for w, h in P); n += 1
eq(S.output_options(640, 480, (1408, 1056))[0], (1440, 1080), "output 4:3")
eq(S.output_options(736, 414, (1472, 828))[0], (1760, 990), "output 16:9")
assert [o for o in S.size_options(480, 352, T) if o["low_scale"]], "a 2x size of 480x352 carries a warning"
# measured in full renders with every feature on (source, model size, output, blocks on the card, GB): estimates are not below them
MEASURED = (((640, 480), (1408, 1056), 30, 8.39), ((640, 480), (1408, 1056), 0, 3.97), ((640, 480), (1408, 1056), -1, 3.84), ((640, 480), (960, 720), 30, 6.85), ((640, 480), (960, 720), -1, 2.42),
            ((480, 352), (1440, 1056), 30, 7.56), ((640, 480), (1920, 1440), 30, 10.98), ((640, 480), (1920, 1440), 0, 5.92), ((1280, 720), (1280, 720), 30, 8.75), ((1280, 720), (1280, 720), -1, 3.72),
            ((1280, 720), (1632, 918), 30, 9.23), ((1280, 720), (1632, 918), 0, 5.04), ((1280, 720), (1632, 918), -1, 4.11), ((1920, 1080), (1920, 1080), 0, 8.23), ((1920, 1080), (1920, 1080), -1, 5.16))
for src, e, r, g in MEASURED:
    k = {30: S.FULL, 0: S.LEAN, -1: S.LEAST}[r]; n += 1; assert g - .05 <= S.formula_gb(*e, src, k) <= g + 1.2, (src, e, r, g, S.formula_gb(*e, src, k))
eq(S.resident(1408, 1056, T), 30, "the usual size stays on the card"); r = S.resident(1920, 1080, T, (), (1920, 1080)); assert 0 <= r < 15, r
eq(S.suggest(1920, 1080, T), (1920, 1080), "1080p on 12 GB"); assert S.too_large(1920, 1080, T) is None and "3840x2160" in S.too_large(3840, 2160, T)
for lim in (5.9, 7.0, 8.5, 10.2, 13.0):              # less memory never means more blocks on the card, and what is promised fits
    for src in ((640, 480), (1280, 720), (1920, 1080)):
        R = [S.resident(*s, lim, (), src) for s in S.shapes(*src, 1, 3)]; n += 1; assert R == sorted(R, reverse=True), (lim, src, R)
        assert all(S.peak_gb(*s, lim, (), src) <= lim + .01 for s in S.shapes(*src, 1, 3) if S.fits(*s, lim, src))
# cards
eq(S.card_status(C, TOTAL)[0], "ok", "5070")
[eq(S.card_status("NVIDIA GeForce RTX " + c, g)[0], k, c) for c, g,
 k in (("5070 Ti", 15.9, "ok"), ("5090", 31.8, "ok"), ("5060 Ti", 15.9, "untested"))]
eq(S.card_status("NVIDIA GeForce RTX 4080", 15.9)[0], "untested", "4080")
eq(S.card_status("NVIDIA GeForce RTX 5060", 7.96)[0], "untested", "8 GB")
eq(S.card_status("NVIDIA GeForce RTX 5050", 6.0)[0], "too_small", "6 GB")
eq(S.card_status("", 0)[0], "none", "no card")
w16, w12 = S.suggest(640, 480, S.default_limit("NVIDIA GeForce RTX 5080", 15.9)), S.suggest(640, 480, T); assert w16[0] > w12[0], (w16, w12)
eq(S.suggest(640, 480, S.default_limit("x", 7.96)), (1408, 1056), "8 GB card")
# the limit: a start that fits each card, and the sizes follow the slider
eq(T, 10.2, "start on 12 GB"); starts = [S.default_limit("x", g) for g in (8, 12, 16, 24, 32)]; assert starts == sorted(starts) and starts[-1] > 28, starts
for g in (4, 6, 8, 11.94, 15.9, 23.9, 31.8): a, b = S.limit_range(g); assert a <= b < g and S.hard_cap(C, g, b) < g
assert S.suggest(640, 480, 5.0) is None; assert S.suggest(640, 480, 14.5)[0] > w12[0], "sizes follow the limit"
# learning: a higher measured peak keeps fewer blocks on the card, old measurements don't count, and speeds replace the rough guess
L = [dict(w=1408, h=1056, peak_gb=10.6, ms_per_frame=50.0, resident=30)]; assert S.resident(1408, 1056, T, L) < 30
eq(S.resident(1408, 1056, T, [dict(L[0], resident=None)]), 30, "old measurement")
assert "Skip frames" in S.too_large(2560, 1440, T, True, 11.5) and S.too_large(2560, 1440, T, False, 11.5) is None
x = S.too_large(2560, 1440, 7.0, False, 11.5)
assert "memory limit of at least" in x and S.too_large(2560, 1440, float(x.split("at least ")[1].split(" GB")[0]), False, 11.5) is None, x
assert "with Skip frames on. Turn it off" in S.too_large(1920, 1080, 6.0, True, 11.5) and S.too_large(1920, 1080, 6.0, False, 11.5) is None
assert "GPU with about" in S.too_large(3840, 2160, T, False, 11.5)
for src in ((2560, 1440), (3840, 2160), (1440, 2560)): assert max(S.mp(*s) for s in S.shapes(*src, 1, 4)) <= 19 and S.suggest(*src, 90.0), src
assert "too large for the model" in S.too_large(7680, 4320, 90.0, False, 95.0)
slow = dict(w=1408, h=1056, ms_per_frame=89.0, resident=-1); fast = dict(w=1408, h=1056, ms_per_frame=50.0, resident=30)
eq(S.ms_per_frame(1408, 1056, C, [slow, slow, fast]), (50.0, True), "speeds with and without waiting blocks don't mix")
eq(S.ms_per_frame(1408, 1056, C, [slow, fast], blocks=-1)[1], True, "nor the other way")
x = S.ms_per_frame(1408, 1056, C, [slow]); assert 45 < x[0] < 65 and not x[1], x
eq(S.suggest(640, 480, T, L), (1408, 1056), "the size stays"); eq(S.ms_per_frame(1408, 1056, C, L), (50.0, True), "speed")
assert not S.ms_per_frame(1408, 1056)[1]
eq(S.step_down(1408, 1056, 640, 480), (1312, 984), "step down")
eq(S.time_text(4500), "about 1 h 15 min", "time"); eq(S.time_text(36000), "about 10 h", "time"); eq(S.time_text(20), "under 1 min", "time")
print(f"sizing: {n}+ checks passed")
