"""Skip frames: the setting, videos from before it existed, and which frames go through the model. No GPU, seconds:
  python -I -X utf8 tests/test_skip.py"""
import os, sys, tempfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; TMP = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
os.environ["UPSCALER_DATA_DIR"], os.environ["QT_QPA_PLATFORM"] = TMP.name, "offscreen"
sys.dont_write_bytecode = True; sys.path[:0] = [str(ROOT / "gui"), str(ROOT), str(ROOT / ".gui_deps")]
import torch
MAC = sys.platform == "darwin"
if MAC: sys.path.insert(1, str(ROOT / "mac"))
import hybrid_recavsr as H, sizing as S
if MAC: import metal_between as SK
else: import hybrid_skip as SK
sys.argv, args, out = [sys.argv[0], TMP.name], sys.argv, os.dup(1)
import engine as EN
sys.stdout = open(out, "w", encoding="utf8", closefd=False)             # (engine.py keeps stdout for its messages)
n = 0
def ok(x, what):
    global n; n += 1; assert x, what

# ---- the setting on its way to the pipeline
# saved before "skip" existed
OLD = dict(output=[1440, 1080], small_faces="bicubic", steady="auto", match=.85, tilted="on", deblock=True, detail="light", grain="auto")
get = lambda S_: EN.pipeline_args(H, "in.mp4", "out.mp4", (1408, 1056), S_, "w.json", 14)
ok(not get(OLD).skip_frames, "an old project renders every frame"); ok(not get(dict(OLD, skip="off")).skip_frames, "off")
ok(get(dict(OLD, skip="on")).skip_frames, "on")

def work(a):                                                             # the folder (resume key) of a render, without reading a video
    keep = H.U.scan, H.HF.scan_faces, H.U.source_key
    H.U.scan, H.HF.scan_faces, H.U.source_key = lambda *q: dict(frames=600, cuts=[250], t0=0.), lambda *q: dict(idx=[0], faces=[[]], thumb=[[0] * 576]), lambda p: "key"
    try: return H.prepare(a, {}, Path(TMP.name), None)[-1].name
    finally: H.U.scan, H.HF.scan_faces, H.U.source_key = keep
ok(work(get(OLD)) == work(get(dict(OLD, skip="off"))), "a paused old render goes on where it was")
ok(work(get(OLD)) != work(get(dict(OLD, skip="on"))), "on and off never share a folder")

if not MAC:
    x = torch.zeros((4, 6, 3)).permute(2, 0, 1)[None]                         # as a frame comes out of the store; the kernels need whole planes
    ok(not x.is_contiguous() and SK.Graphs(False)(lambda y: y.is_contiguous(), x), "low memory: the kernels get planes")

    # ---- which frames: every one comes out once and in order, never two in a row are made
    class Picked(SK.Skipper):
        """the choice with invented answers instead of the check on the GPU"""
        def __init__(s, n, calm): s.n, s.calm, s.keys, s.U, s.ok, s.wait, s.asked = n, calm, [0], {}, {}, [], 1
        def ahead(s, k):
            class Ev: synchronize = staticmethod(lambda: None)
            while s.asked < min(k, s.n - 1): s.wait.append((s.asked, torch.tensor([0. if s.calm(s.asked) else 99.] * 3), Ev)); s.asked += 1
    def blocks(s):
        k, out = 0, []
        while q := s.block(k, 21 if k == 0 else 8): out.append(q); k += len(q)
        return out
    rules = dict(calm=lambda t: True, busy=lambda t: False, mixed=lambda t: t * 7919 % 5 < 3)
    for name, f in rules.items():
        for size in (1, 2, 3, 4, 20, 21, 22, 41, 42, 43, 44, 100, 253):
            B = blocks(Picked(size, f)); K = sum(B, []); gaps = {y - x for x, y in zip(K, K[1:])}
            ok(K[0] == 0 and K[-1] == size - 1 and gaps <= {1, 2}, (name, size))
            ok(all(len(b) == (8 if i else 21) for i, b in enumerate(B[:-1])), "only the last block may be short")
            if name == "busy": ok(K == list(range(size)), "nothing to skip")
        # a preview ends earlier than the piece in the full render: the frames it shows come from the same blocks
        whole = blocks(Picked(253, f)); keys = sum(whole, [])
        for end in range(SK.FIRST, 253, 3):
            cut = blocks(Picked(end, f)); shown = end - SK.TAIL
            for i, b in enumerate(whole):
                if min(b) <= shown and (i or shown >= 0): ok(cut[i] == b, (name, end, b))
            last = next(k for k, x in enumerate(keys) if x >= shown); ok(sum(cut, [])[:last + 3] == keys[:last + 3], "and their detail is lifted the same")

    # ---- memory and time
    A = (1408, 1056, 10.2); src = (640, 480)
    ok(0 < S.peak_gb(*A, (), src, True) - S.peak_gb(*A, (), src) <= .5, "a bit more memory")
    ok(S.formula_gb(1280, 960, (1280, 960), S.FULL, True) - S.formula_gb(1280, 960, (1280, 960)) > S.formula_gb(*A[:2], src, S.FULL, True) - S.formula_gb(*A[:2], src), "more for a larger source")
    for lim in (5.9, 7., 8.5): ok(S.resident(*A[:2], lim, (), src, True) < S.resident(*A[:2], lim, (), src), "the same limit holds")
    off, on = dict(w=1408, h=1056, peak_gb=8.7, ms_per_frame=50., resident=30), dict(w=1408, h=1056, peak_gb=9.1, ms_per_frame=35., resident=30, skip=True)
    ok(S.ms_per_frame(1408, 1056, "", [off, on]) == (50., True), "times don't mix")
    ok(S.ms_per_frame(1408, 1056, "", [off, on], True) == (35., True), "times don't mix")
    ok(S.ms_per_frame(1408, 1056, "", [off], True) == (50., False), "nothing measured yet: a guess")
    ok(S.ms_per_frame(1408, 1056, "", [on]) == (S.ms_per_frame(1408, 1056)[0], False), "nor the other way")
else:
    # ---- the Mac's choice, with invented answers instead of the comparison of the pictures
    def picked(size, f):
        SK.Frame, SK.change = (lambda x: x), (lambda a, b, c, simple: (0, b, c)); SK.unexplained = lambda b, c: torch.tensor([0. if f((b + c) // 2) else 99.] * 3); g = SK.choose(list(range(size)), lambda: None)
        try:
            while True: next(g)
        except StopIteration as e: return e.value
    for name, f in dict(calm=lambda t: True, busy=lambda t: False, mixed=lambda t: t * 7919 % 5 < 3).items():
        for size in (1, 2, 3, 4, 20, 21, 22, 43, 44, 100, 253):
            K = picked(size, f); ok(K[0] == 0 and K[-1] == size - 1 and all(1 <= y - x <= SK.GAP for x, y in zip(K, K[1:])), (name, size)); ok(name != "busy" or K == list(range(size)), "nothing to skip")
        whole = picked(253, f)
        for end in range(SK.FIRST, 253, 7):                                  # a preview ends earlier than the piece in the full render
            shown = end - SK.TAIL; ok([x for x in picked(end, f) if x <= shown + SK.GAP] == [x for x in whole if x <= shown + SK.GAP], (name, end))

# ---- the window: previews and projects from before the setting
from PySide6.QtGui import QGuiApplication
ui = QGuiApplication([]); import app as A_
a = A_.App(); a.gpu = dict(name="Apple M2 Pro", total=32., free=20.) if MAC else dict(name="NVIDIA GeForce RTX 5070", total=11.94, free=11.)
a.info = dict(w=640, h=480, frames=1000, fps=25, audio=False); a.project = dict(settings={}, previews=[])
ok(a.value("skip") == "off" and "skip" in a.basicKeys + a.advancedKeys and "skip" in A_.PREVIEW_KEYS, "off unless asked for")
ok("skip" not in a._signature(), "old previews still count as made with today's settings"); k = a._build_key(); a.project["settings"] = dict(skip="on")
ok(a._signature()["skip"] == "on" and a._label([1408, 1056]) == "1408x1056, Skip frames (beta): On" and a._build_key()[:3] == k and a._build_key() != k, "on")
ok(a.setting("skip")["text"] == "On" and [o["text"] for o in a.setting("skip")["options"]] == ["Off", "On"], "the menu"); a.info = None
print(f"skip: {n} checks passed", flush=True); os._exit(0)
