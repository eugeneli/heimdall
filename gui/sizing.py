"""Which sizes to offer, how much GPU memory and time they need, and what this card can do. No Qt, no torch, no GPU calls:
everything comes in as numbers, so tests/test_sizing.py can check it with invented cards.

THE RULE (all numbers are the constants below; change them here)
  1. AI sizes keep the picture's shape: the width is a multiple of 32, the height the nearest even number, and the shape may be
     off by at most MAX_SHAPE_ERROR. (The engine pads heights to 32 itself.)
  2. If the whole model doesn't fit within the memory limit, some or all of its 30 blocks wait in normal memory until their turn
     (standalone/offload.py): the same picture, up to about 20% slower (the last step, without command lists, more).
  3. A size fits if what it needs at least is within the limit. The limit starts at the card's total - the share Windows and other
     programs need - some spare (default_limit), and the user can move it with a slider, up to total - KEEP_GB.
  4. Suggested = the largest size that fits, at most MAX_SUGGESTED_SCALE x the original, and at most MAX_SUGGESTED_MP unless the card
     has plenty of room. Larger sizes are listed too, up to MAX_LISTED_SCALE: pickable if they fit, else greyed out with the memory they need.
  5. Small sources need more scale: 480x352 was garbled at 2x and clean at 3x, while 576x320 and 736x414 were fine at 2x and
     640x480 at 2.2x. Too few cases for a formula, so MIN_SCALE is a table by source pixels; sizes below it carry a warning.
  6. No size above MAX_MP: one layer of the model would hold more than 2^31 numbers. Only cards with 48 GB and more get that far.
  7. The source's own size costs memory too. The model size is never below the source's: if not even that fits, the video is too
     large for the card.
"""
import math, sys

GB = 2 ** 30
# peak GPU memory, GB: base + per megapixel of model size (with a 640x480 source) + per megapixel the source has more. FULL: the whole
# model on the card; LEAN: all its blocks wait in normal memory until their turn; LEAST: no recorded command lists either (slower)
FULL, LEAN, LEAST = (5.6, 2.0, 1.6), (1.8, 1.6, 1.8), (1.5, 1.8, 0.3)
REF_SOURCE = (640, 480)
BLOCKS, PARTLY_GB = 30, 0.7              # blocks of the model; what a mix of both costs on top of the straight line between them
LOAD_GB = 5.8                            # loading the model takes this much for a moment, whatever the size
SKIP_GB, SKIP_PER_MP = 0.2, 0.3          # what skipping frames needs on top: at least, and per megapixel of the source
GB_PER_OUTPUT_MP = 0.4                   # + 0.4 GB per megapixel a 1080 line output has more than 1.2 x the model size
WINDOWS_SHARE, WINDOWS_MIN, WINDOWS_MAX = 0.104, 1.0, 2.5   # of the card, GB: what Windows and other programs keep (12 GB card: 1.24)
KEEP_GB = 0.4                            # never offered, however far the slider goes
SPARE_GB, SPARE_UNTESTED_GB = 0.5, 1.0   # left free on a tested card / on any other
MS_PER_MP = 43.0                         # render time per frame and megapixel of AI size, scans included (RTX 5070)
MAX_SUGGESTED_SCALE, MAX_LISTED_SCALE = 3.02, 4.0
MAX_SUGGESTED_MP, ROOMY_GB = 1.54, 1.9    # larger takes longer: suggested only where the whole model fits with this much to spare
MAX_SHAPE_ERROR = 0.004
MAX_MP = 19.0
MIN_SCALE = [(175_000, 2.9), (10 ** 12, 1.95)]   # (up to this many source pixels, scale below which pictures may be garbled)
TESTED = ("RTX 5070",)                   # cards someone has really run it on, exact model
CARD_SIZES = (8, 10, 12, 16, 20, 24, 32, 48, 96)


def model_name(card):
    """'NVIDIA GeForce RTX 5070' -> 'RTX 5070' ('... Ti' and 'Laptop GPU' stay: other chips, other memory)"""
    return card.replace("NVIDIA", "").replace("GeForce", "").strip()


def mp(w, h):
    return w * (h + -h % 32) / 1e6       # the engine works on the padded height


def is_series_50(card):
    m = model_name(card); return m.startswith("RTX 50") and m[6:8].isdigit()


def spare(card):
    return SPARE_GB if model_name(card) in TESTED else SPARE_UNTESTED_GB


def formula_gb(w, h, src=None, k=FULL, skip=False):
    sw, sh = src or REF_SOURCE; big = 1080 * 1080 * w / h / 1e6
    return (k[0] + k[1] * mp(w, h) + k[2] * max(0.0, (sw * sh - REF_SOURCE[0] * REF_SOURCE[1]) / 1e6)
            + GB_PER_OUTPUT_MP * max(0.0, big - 1.44 * w * h / 1e6) + (SKIP_GB + SKIP_PER_MP * sw * sh / 1e6 if skip else 0.0))


def full_gb(w, h, learned=(), src=None, skip=False):
    """estimated peak with the whole model on the card; measurements of similar sizes (within 12%) can raise it. learned: dicts w, h, src,
    peak_gb, resident (missing: made before blocks could wait, when more memory was needed), skip (missing: no frames were skipped)"""
    L = [m for m in learned if m.get("peak_gb") and m.get("resident") == BLOCKS and abs(mp(m["w"], m["h"]) / mp(w, h) - 1) < 0.12]
    return formula_gb(w, h, src, FULL, skip) + max([0.0] + [m["peak_gb"] - formula_gb(m["w"], m["h"], m.get("src"), FULL, m.get("skip")) for m in L])


def least_gb(w, h, src=None, skip=False):
    """the least this size can do with"""
    return max(LOAD_GB, min(formula_gb(w, h, src, LEAST, skip), formula_gb(w, h, src, LEAN, skip)))


def record(m, **kw):
    """what is kept of a run (m: what the engine measured), for `learned`"""
    return dict(w=m["size"][0], h=m["size"][1], peak_gb=m["peak_gb"], resident=m.get("resident"), skip=m.get("skip", False), **kw)


def resident(w, h, limit, learned=(), src=None, skip=False):
    """how much of the model stays on the card: all 30 blocks if that fits, else as many as fit; -1 = none, and no command lists"""
    full, lean = full_gb(w, h, learned, src, skip), formula_gb(w, h, src, LEAN, skip)
    if full <= limit: return BLOCKS
    if lean > limit: return -1
    return max(0, min(BLOCKS - 1, int(BLOCKS * (limit - PARTLY_GB - lean) / (full - lean))))


def peak_gb(w, h, limit, learned=(), src=None, skip=False):
    """estimated peak under this limit"""
    full = full_gb(w, h, learned, src, skip); return full if full <= limit else max(least_gb(w, h, src, skip), min(limit, full))


def default_limit(card, total_gb):
    """where the slider starts: the most GPU memory the model may use on this card"""
    return round(total_gb - min(WINDOWS_MAX, max(WINDOWS_MIN, WINDOWS_SHARE * total_gb)) - spare(card), 1)


def limit_range(total_gb):
    """(lowest, highest) position of the slider"""
    top = max(0.0, math.floor((total_gb - KEEP_GB) * 10) / 10); return min(round(LOAD_GB + 0.1, 1), top), top


def hard_cap(card, total_gb, limit):
    """what the engine may really take before it fails and a smaller size is tried: a little above the limit, since estimates
    are a bit off, but never all of the card (Windows would move the rest to normal memory, ~50x slower)"""
    return max(1.0, min(total_gb - 0.3, limit + spare(card)))


def fits(w, h, limit, src=None, skip=False):
    return least_gb(w, h, src, skip) <= limit + 1e-6


def card_needed(w, h, src=None, skip=False):
    return next((c for c in CARD_SIZES if default_limit("", c * 0.995) >= least_gb(w, h, src, skip)), None)


def card_status(card, total_gb):
    """(kind, sentence): ok | untested | too_small | none"""
    if not card: return "none", "No NVIDIA GPU was found."
    if default_limit(card, total_gb) < LOAD_GB:
        return "too_small", f"This GPU has {total_gb:.0f} GB of memory, which is not enough to fit the model."
    if not is_series_50(card): return "untested", f"{model_name(card)} is untested. It may be slow or not work."
    if int(model_name(card)[4:8]) < 5070: return "untested", f"{model_name(card)} should work, but nobody has tested it yet."
    return "ok", ""


def shapes(sw, sh, lo, hi):
    """AI sizes of the source's shape between lo x and hi x, small to large"""
    out = []
    for w in range(math.ceil(sw * lo / 32) * 32, int(sw * hi) + 1, 32):
        h = round(w * sh / sw / 2) * 2
        if h and abs(w / h / (sw / sh) - 1) <= MAX_SHAPE_ERROR and mp(w, h) <= MAX_MP: out.append((w, h))
    return out


def min_scale(sw, sh):
    return next(s for n, s in MIN_SCALE if sw * sh <= n)


def suggest(sw, sh, limit, learned=(), skip=False):
    S = [s for s in shapes(sw, sh, 1, MAX_LISTED_SCALE) if fits(*s, limit, (sw, sh), skip)]
    L = [s for s in S if s[0] <= sw * MAX_SUGGESTED_SCALE and (mp(*s) <= MAX_SUGGESTED_MP or full_gb(*s, learned, (sw, sh), skip) <= limit - ROOMY_GB)]
    return (L or S[:1] or [None])[-1]


def too_large(sw, sh, limit, skip=False, top=0.0):
    """None, or the sentence for a video of which not even the original size fits. top: how far the limit can be raised"""
    if suggest(sw, sh, limit, (), skip): return None
    if skip and suggest(sw, sh, limit): return "This video needs too much GPU memory with Skip frames on. Turn it off in Settings."
    S = shapes(sw, sh, 1, MAX_LISTED_SCALE)
    if not S: return f"This video is too large for the model: {sw}x{sh}."
    if fits(*S[0], top, (sw, sh)):
        off = skip and not fits(*S[0], top, (sw, sh), True); gb = math.ceil(least_gb(*S[0], (sw, sh), skip and not off) * 10 - 1e-6) / 10
        return f"This video needs a memory limit of at least {gb:.1f} GB. Raise it in Settings" + (" and turn off Skip frames." if off else ".")
    need = card_needed(*S[0], (sw, sh), skip)
    return f"This video is too large for the model on this GPU: {sw}x{sh} needs " + (f"a GPU with about {need} GB." if need
                                                                                     else "more memory than any GPU has.")


def _thin(L, step):
    """every entry at least `step` x away from the one before"""
    out = []
    for s in L:
        if not out or max(s[0] / out[-1][0], out[-1][0] / s[0]) >= step: out.append(s)
    return out


def size_options(sw, sh, limit, learned=(), skip=False):
    """dropdown entries, suggested first, then smaller ones, then larger: dicts w, h, peak_gb, fits, suggested, low_scale, needs"""
    best = suggest(sw, sh, limit, learned, skip)
    if best is None: return []
    S = shapes(sw, sh, 1, MAX_LISTED_SCALE)
    down = _thin([best] + [s for s in reversed(S) if s[0] < best[0]], 1.09)[1:6]
    up = [s for s in S if s[0] > best[0]]
    ok = [s for s in up if fits(*s, limit, (sw, sh), skip)]; no = [s for s in up if s not in ok]
    up = _thin([best] + ok, 1.09)[1:4] + _thin(no, 1.12)[:2]
    def entry(s):
        f = fits(*s, limit, (sw, sh), skip)
        return dict(w=s[0], h=s[1], peak_gb=round(peak_gb(*s, limit, learned, (sw, sh), skip), 2), fits=f, suggested=s == best,
                    low_scale=s[0] / sw < min_scale(sw, sh) and s[0] < best[0], needs=None if f else card_needed(*s, (sw, sh), skip))
    return [entry(s) for s in [best] + down + up]


def step_down(w, h, sw, sh):
    """the next smaller size to try when one ran out of memory (about 15% less picture)"""
    L = [s for s in shapes(sw, sh, 1, MAX_LISTED_SCALE) if s[0] * s[1] <= 0.87 * w * h]
    return L[-1] if L else None


def output_options(sw, sh, engine):
    """finished sizes: first the default. 1080 lines if the AI size is close to it, else 1.2 x the AI size (the tested pairs:
    1408x1056 -> 1440x1080, 1472x828 -> 1760x990)"""
    ew, eh = engine; even = lambda h: (round(h * sw / sh / 2) * 2, round(h / 2) * 2)
    first = eh if eh > 1080 else 1080 if 1.2 * eh >= 1040 else round(1.2 * eh / 10) * 10
    L = [even(first), even(1080), (ew, eh), even(960), even(720)]
    out = []
    for s in L:
        if s not in out and s[1] >= min(sh, 720) and not any(abs(s[1] - t[1]) < 12 for t in out): out.append(s)
    return out


def slower(blocks):
    """about how much longer a frame takes with only this many blocks on the card (None: measured before blocks could wait)"""
    return 1.0 if blocks is None or blocks >= BLOCKS else 1.6 if blocks < 0 else 1.2 - 0.2 * blocks / BLOCKS


def ms_per_frame(w, h, card="", learned=(), skip=False, blocks=BLOCKS):
    """(milliseconds, measured?) with this many blocks on the card, see resident(). Times with and without skipped frames never mix: without
    one with them, the time of a render of every frame is the guess. Times with and without waiting blocks only do as a guess, too."""
    L = [m for m in learned if m.get("ms_per_frame") and bool(m.get("skip")) == bool(skip)]
    if not L: return (ms_per_frame(w, h, card, learned, False, blocks)[0] if skip else MS_PER_MP * mp(w, h) * slower(blocks)), False
    kind = lambda b: 2 if b is None or b >= BLOCKS else b >= 0; same = [m for m in L if kind(m.get("resident")) == kind(blocks)]; L = same or L
    L = sorted(L, key=lambda m: abs(math.log(mp(m["w"], m["h"]) / mp(w, h))))[:5]
    L = sorted(m["ms_per_frame"] / slower(m.get("resident")) / mp(m["w"], m["h"]) for m in L)
    return L[len(L) // 2] * mp(w, h) * slower(blocks), bool(same)


def time_text(sec, rough=True):
    """'about 1 h 15 min'; rounded more coarsely the longer it is"""
    m = sec / 60
    if m < 1: t = "under 1 min"; return t
    if m < 10: m = round(m)
    elif m < 180: m = round(m / 5) * 5
    else: m = round(m / 30) * 30
    h, m = divmod(int(m), 60)
    return ("about " if rough else "") + (f"{h} h" if h else "") + (" " if h and m else "") + (f"{m} min" if m or not h else "")


if sys.platform == "darwin":                         # Apple Silicon: other numbers and limits
    from sizing_mac import *                         # noqa: F403
    import sizing_mac
    too_large = lambda *a, f=too_large: sizing_mac.words(f(*a))
