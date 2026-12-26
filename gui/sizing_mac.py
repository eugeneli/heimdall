"""sizing.py's rules for Apple Silicon, taken over by it on a Mac. What differs: the memory belongs to everything in the Mac, the model is always in it
as a whole (no blocks that wait elsewhere), and its part for the Neural Engine counts too."""
import math

# GB: base (5.5 of it for the Neural Engine) + per megapixel of model size + per megapixel the source has more. FULL: two pieces at a time, LEAN: one.
# Clips with many cuts need the most; one long shot at 1920x1080 needs 13 instead of 19
FULL, LEAN = (6.6, 5.9, 0.3), (8.2, 2.8, 0.6); LEAST = LEAN
SKIP_GB, SKIP_PER_MP = 0.2, 0.3
LOAD_GB = 10.5
MS_PER_MP = 330.0                         # M2 Pro with 19 GPU cores
ROOMY_GB = math.inf                       # suggested is never more than MAX_SUGGESTED_MP: larger sizes take hours longer
KEEP_SHARE, KEEP_MIN = 0.3, 8.0           # of the memory, GB: left to macOS and other programs
TOP_SHARE = 0.8                           # the slider's end: macOS gives the GPU about this much
MIN_GB, SPARE = 23.5, 1.0
CARD_SIZES = (24, 32, 36, 48, 64, 96, 128, 192, 256, 512)
TESTED = ("Apple M2 Pro",)
MOST_KEPT = 4.5                           # GB of the model's frames kept from the last previews: 5 seconds of 60 at 1920x1080


def spare(card): return SPARE
def resident(w, h, limit, learned=(), src=None, skip=False):
    """30: two pieces at a time; -1: one, which needs less and is slower. Same pictures"""
    import sizing as S; return S.BLOCKS if S.full_gb(w, h, learned, src, skip) <= limit else -1


def room_to_keep(w, h, limit, learned=(), src=None, skip=False, lean=False):
    """GB for the frames kept from the last previews: what this size leaves of the limit"""
    import sizing as S; return min(MOST_KEPT, max(0., limit - (S.formula_gb(w, h, src, LEAN, skip) if lean else S.full_gb(w, h, learned, src, skip))))


def slower(blocks): return 1.27 if blocks is not None and blocks < 0 else 1.0


def default_limit(card, total_gb): return round(total_gb - max(KEEP_MIN, KEEP_SHARE * total_gb), 1)


def limit_range(total_gb):
    top = max(0.0, math.floor(TOP_SHARE * total_gb * 10) / 10); return min(round(LOAD_GB + 0.1, 1), top), top


def hard_cap(card, total_gb, limit): return max(1.0, min(TOP_SHARE * total_gb + SPARE, limit + SPARE))


def card_status(card, total_gb):
    if not card: return "none", "Heimdall needs a Mac with an Apple chip."
    if total_gb < MIN_GB: return "too_small", f"This Mac has {total_gb:.0f} GB of memory. Heimdall needs at least 24 GB."
    return ("ok", "") if card in TESTED else ("untested", f"{card} should work, but nobody has tested it yet.")


WORDS = (("too much GPU memory", "too much memory"), ("on this GPU", "on this Mac"), ("a GPU with", "a Mac with"), ("than any GPU has", "than any Mac has"))


def words(t):
    for a, b in WORDS: t = t and t.replace(a, b)
    return t
