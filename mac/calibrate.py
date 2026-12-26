"""Fits the engine to this Mac, once (about a minute, plus 7 to prepare the Neural Engine models the first time):
  1. attention kernels: the fastest tile shape
  2. what follows the self-attention in a block: seconds on the GPU and on the Neural Engine
  3. for how many blocks the Neural Engine does that, so that both chips finish together
  4. builds the models that takes and has macOS compile them
Result: models/ane/profile.json, read by metal_engine.load(). Needed again on another chip, macOS or PyTorch version (metal_ane.profile()
is None then)."""
import json, os, sys, time
if __name__ == "__main__":                         # started by setup_mac.py
    ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [ROOT, os.path.join(ROOT, "mac")]; sys.dont_write_bytecode = True
    import fast_recavsr as R                       # (sets up the import path)
import torch, torch.nn.functional as F
from recavsr import loader
import metal_ane as A, metal_kernels as K, metal_engine as C
W, H = 1472, 832
sync = torch.mps.synchronize


def best(f, n=4):
    t = []
    for _ in range(n): sync(); a = time.perf_counter(); f(); sync(); t.append(time.perf_counter() - a)
    return min(t)


def tiles():
    """D -> (query frames, key runs, lazy rescale)"""
    out = {}
    for D, frames, heads, kv, h, w, wins, clamped, shapes in (
            (128, 2, 24, 24, 26, 46, ((22, 40), (14, 22)), True, [(q, k, l) for q in (1, 2) for k in (1, 2) for l in (0, 1)]),
            (64, 2, 8, 2, 52, 92, ((24, 24),), False, [(q, k, l) for q in (1, 2) for k in (1, 2) for l in (0, 1)])):
        mk = lambda a, b: torch.randn(a, b, h * w, D, device="mps", dtype=torch.float16)
        q, k, v = mk(frames, heads), mk(4, kv), mk(4, kv); t = {}
        for s in shapes:
            K.TILES[D] = s; t[s] = sum(best(lambda: K.window_attention(q, k, v, (0, 1, 2, 3), h, w, win, clamped)) for win in wins)
        default = {128: (1, 1, 0), 64: (2, 1, 1)}[D]; s = min(t, key=t.get)
        out[D] = K.TILES[D] = s if t[s] < .97 * t[default] else default          # a difference below 3% is noise
        print(f"  attention, head size {D}: {out[D]}, {t[out[D]] * 1e3:.1f} ms (others {min(t.values()) * 1e3:.1f}-{max(t.values()) * 1e3:.1f})", flush=True)
    return out


class Unsupported(RuntimeError):
    """the kernels don't work on this chip"""


def check():
    """the attention kernel relies on how the chip lays out a small matrix: is its result right here?"""
    for D, heads, kv, win, clamped in ((128, 4, 4, (6, 11), True), (64, 4, 2, (24, 24), False)):
        q, k, v = (torch.randn(n, m, 9 * 17, D, device="mps").half() for n, m in ((2, heads), (3, kv), (3, kv))); a = (q, k, v, (2, 0), 9, 17, win, clamped)
        x, y = K.window_attention(*a).float().cpu(), K.plain_attention(*a).float().cpu(); err = float((x - y).norm() / y.norm())
        if not err < .02: raise Unsupported(f"attention, head size {D}: off by {err:.1e}")


def gpu_tail(e, i, x, o):
    """the GPU's version of a Neural Engine model: hidden states, attention output -> what the block adds, the next block's q, k, v (None after the last)"""
    y = x.clone(); norm = e.after_attention(i, y, F.linear(o, *e.tm._metal[i].out), e.mod[i][2])
    return (y - x).half(), None if i + 1 == A.BLOCKS else F.linear(norm, *e.tm._metal[i + 1].qkv)


def split(gpu, ane, rest, blocks):
    """how many of the blocks go to the Neural Engine, so that the slower of the two chips finishes first. In a run the GPU's work takes
    a tenth longer than alone (gaps between two streams), and a block there counts double: it holds up everything else on the GPU while it runs."""
    return min(range(blocks + 1), key=lambda n: max(gpu_time(blocks - n, gpu, rest), n * ane))


gpu_time = lambda there, gpu, rest: 1.1 * rest + 2 * there * gpu


def run(files, on=lambda share, text: None):
    """files: transformer, decoder, prompt. on(0..1, what happens now). Returns the profile, which is also saved."""
    files = [str(f) for f in files]; raw = lambda: loader.load(*files, device="cpu"); print(A.chip(), flush=True); say = on; tries = int(A.saved().get("failed") or 0)

    def on(*q):
        try: say(*q)
        except BaseException as x: x.ended = True; raise                      # the user stopped it: that is no failure
    on(0, "Measuring this Mac")
    with torch.inference_mode():
        tl = tiles(); check(); on(.03, "Measuring this Mac"); m = C.load(*files, ane=0); tm = m.transformer; blocks = A.BLOCKS; K.TILES.update(tl)
        e = C.Engine(m, H, W, 42, mid_window=(14, 22), anchors=False); s = e._stream(0)
        lq = torch.rand(21, 3, H, W, device="mps") * 2 - 1; lr = lq.transpose(0, 1)[None]
        e.decode(e.step(lr), lr)
        for _ in range(3): t = best(lambda: e.decode(e.step(lr[:, :, :8]), lr[:, :, :8]), 1)
        x = torch.randn(2 * e.span, tm.dim, device="mps"); o = x.flip(0).half() * .3; gpu = best(lambda: gpu_tail(e, 0, x, o))
        rest = max(t - blocks * gpu, .1 * t); ane, n, failed = None, 0, 0
        print(f"  GPU only: {t:.2f} s per 8 frames at {W}x{H}; per block, after the self-attention: {gpu * 1e3:.1f} ms; everything else {rest:.2f} s", flush=True)
        try:
            import CoreML, coremltools                                       # noqa: F401
            from ane_build import build, compile_all
            e.release(False)                                                  # the GPU-only engine fills 14 GB, Core ML needs some too
            on(.1, "Preparing the Neural Engine"); build(tm, [0], raw); w = A.Workers(); port = A.Port()
            def call():
                j = port.submit(w, 0, K.handover(x), o)
                with w.cv: w.cv.wait_for(lambda: j.done)
                if j.error: raise j.error
                return j.result()
            y, ref = call(), torch.cat(gpu_tail(e, 0, x, o), 1); err = float((y.float() - ref.float()).norm() / ref.float().norm())
            for _ in range(5): call()
            c = -(-2 * e.span // A.TOKENS); g = list(A.log)[-5 * c:]; ane = min(sum(b - a for a, b in g[i:i + c]) for i in range(0, 5 * c, c))      # without the hand-off: two jobs overlap there
            if not err < .02: print(f"  the Neural Engine's result is off by {err:.1e}, not used")
            else:
                n = split(gpu, ane, rest, blocks); g, a = gpu_time(blocks - n, gpu, rest), n * ane
                print(f"  Neural Engine: {ane * 1e3:.1f} ms per block; it gets {n} of {blocks}; expected GPU {g:.2f} s, Neural Engine {a:.2f} s per 8 frames", flush=True)
                if max(g, a) > .9 * t: n = 0; print("  not worth it here: GPU only")
            if n:
                build(tm, range(n), raw, lambda k: on(.1 + .4 * k / n, "Preparing the Neural Engine")); a = time.perf_counter()
                on(.5, "Preparing the Neural Engine"); compile_all(range(n), lambda k: on(.5 + .5 * k / n, "Preparing the Neural Engine"))
                print(f"  compiled in {time.perf_counter() - a:.0f} s", flush=True)
        except Exception as x:
            if getattr(x, "ended", False): raise
            n, failed = 0, 0 if isinstance(x, ImportError) else tries + 1
            print(f"  NO NEURAL ENGINE, about a third of the speed: {type(x).__name__}: {x}" + "\n  This may pass (too little memory?): it is measured again later." * bool(failed), flush=True)
    p = dict(chip=A.chip(), tokens=A.TOKENS, tiles=tl, blocks=n, gpu_only_s=t, rest_s=rest, gpu_ms=gpu * 1e3, ane_ms=ane and ane * 1e3, failed=failed)
    A.DIR.mkdir(parents=True, exist_ok=True); part = A.PROFILE.with_suffix(".part"); part.write_text(json.dumps(p, indent=1)); part.replace(A.PROFILE)
    on(1, "Ready"); return p


if __name__ == "__main__":
    try: run([R.MODELS / f"{n}.safetensors" for n in ("transformer_int8_convrot", "flashdecoder", "prompt")], lambda x, _: print(json.dumps(dict(share=round(x, 3))), flush=True))
    except Unsupported as x: print(x, flush=True); sys.exit(3)
