"""python -I -X utf8 tests/test_mac.py    what only the Mac has: the window's title bar, videos from the Dock, the Save panel, file names, the picture memory,
frames kept from a preview, narrow pictures, tries of the Neural Engine. Only on a Mac; no GPU, no window is shown, seconds"""
import json, os, sys, tempfile, time, unicodedata
from pathlib import Path
from types import SimpleNamespace as NS
if sys.platform != "darwin": print("mac: only on a Mac"); sys.exit(0)
ROOT = Path(__file__).resolve().parents[1]; sys.dont_write_bytecode = True; T = Path(tempfile.mkdtemp()); checks = 0
os.environ.update(QT_QPA_PLATFORM="offscreen", UPSCALER_DATA_DIR=str(T / "data")); sys.path[:0] = [str(ROOT), str(ROOT / "gui"), str(ROOT / "standalone"), str(ROOT / "mac")]


def ok(x, what):
    global checks
    checks += 1; assert x, what


# ---- the window
import upscaler_gui as G, app as A, platform_mac as PM, AppKit
from PySide6.QtCore import Qt
ui, a, e, w = G.build(["x"]); a.build_timer.stop(); ok(not w.flags() & Qt.WindowType.FramelessWindowHint, "a title bar")
got = []; a.open = got.append; ui.open("b.mp4"); ok(got == ["b.mp4"], "a video from the Dock opens")
q = [o for o in w.contentItem().childItems() if o.property("title") == "Save your work?"][0]; q.setProperty("visible", True)
ui.open("c.mp4"); ok(got == ["b.mp4"], "not under a question about the open one"); q.setProperty("visible", False); ui.open("d.mp4"); ok(got[1:] == ["d.mp4"], "after it again")

# ---- files
f = T / unicodedata.normalize("NFC", "Café.mp4"); f.write_bytes(b"1"); g = unicodedata.normalize("NFD", str(f))
ok(str(f) != g and a.project_dir(str(f)) == a.project_dir(g), "one project for both spellings of a name"); names = []


class Panel:
    savePanel = staticmethod(lambda: Panel()); setNameFieldStringValue_ = lambda s, n: names.append(n); runModal = lambda s: 0
    def __getattr__(s, k): return lambda *a: None


real, AppKit.NSSavePanel = AppKit.NSSavePanel, Panel
for k in ("X.mp4", "X (2).mp4", "Y.mp4"): PM.dialog("", T / "X.mp4", []); (T / k).write_bytes(b"1")
AppKit.NSSavePanel = real; ok(names == ["X.mp4", "X (2).mp4", "X (3).mp4"], names); ok(PM.free_gb(T) > 0, "free space")

# ---- the live pictures' memory is given back, also when the window closes its copy before the render ends
import _posixshmem, render as R
def there(n):
    try: os.close(_posixshmem.shm_open(PM._memory_name(n), os.O_RDWR, 0o600)); return True
    except OSError: return False
d = T / "p"; d.mkdir(); n = "Local\\upscaler_live_" + R.lock_name(d)[-16:]; r = NS(dir=d, ring=None); PM.shared_memory(n, 4096); L = PM.lock(PM.render_lock(d))
R.Render._forget(r); ok(there(n), "the render still needs it"); L.close(); R.Render._forget(r); ok(not there(n), "gone")
PM.shared_memory(n, 4096); L = PM.lock(PM.render_lock(d)); R.Render._forget(r, True); ok(not there(n), "gone after the render was ended"); L.close()

# ---- the model's frames of the last previews
import hybrid_recavsr, torch, mac_render as M, metal_kernels as K, metal_ane as N
rt = NS(kept=M.Kept(3000), FC=NS(options={})); runs = []


def run(pieces, streams):
    for i, x, size, seed in pieces:
        runs.append((i, streams))
        for j in range(len(x)): yield i, j, x[j:j + 1].half()
vid = lambda s, n=5: torch.full((n, 4, 4, 3), s, dtype=torch.uint8); go = lambda P, **k: [(i, j, float(y.mean())) for i, j, y in M.through(rt, run, iter(P), None, **k)]
P = [(0, vid(1), (4, 4), 42), (1, vid(2), (4, 4), 42)]; x = go(P); ok(runs == [(0, None), (1, None)] and len(x) == 10, "both run"); y = go(P); ok(len(runs) == 2 and x == y, "neither again")
go([P[0], (1, vid(3), (4, 4), 42)]); ok(runs[2:] == [(1, 1)], "only the new one, alone"); ok(rt.kept.bytes <= 3000 and len(rt.kept.d) == 3, "all fit")
go([(0, vid(1), (4, 4), 43)]); go([(0, vid(1), (4, 4), 42)], how=True); ok(len(runs) == 5, "another start or way of running it is something else"); ok(rt.kept.bytes <= 3000, "the oldest went")
k = M.through(rt, run, iter([(0, vid(9), (4, 4), 42)]), None); next(k); k.close(); n = len(runs); go([(0, vid(9), (4, 4), 42)]); ok(len(runs) == n + 1, "nothing is kept of a run that was stopped")
rt.kept = None; go(P); go(P); ok(len(runs) == n + 5, "full renders keep nothing")

# ---- pictures narrower than 8 tokens: each token sees its window, in every frame
q, k, v = (torch.randn(a_, b_, 15, 64) for a_, b_ in ((1, 2), (3, 1), (3, 1))); out = K.window_attention(q, k, v, (2, 0), 3, 5, (3, 3), True)
s = [f_ * 15 + r_ * 5 + c for f_ in (0, 1) for r_ in range(3) for c in (0, 1, 2)]; k2, v2 = (x[[2, 0], 0].reshape(-1, 64)[s] for x in (k, v))      # what the token at the left edge sees
z = torch.softmax(q[0, 1, 0] @ k2.T / 8, -1) @ v2; ok(torch.allclose(out[0, 64:], z, atol=1e-4), "narrow attention")

# ---- a Neural Engine that fails: three tries, then once a day; and older models aren't used meanwhile
N.PROFILE = T / "profile.json"
def was(k, age=0): N.PROFILE.write_text(json.dumps(dict(chip=N.chip(), tokens=N.TOKENS, blocks=0, failed=k))); os.utime(N.PROFILE, (time.time() - age,) * 2); return N.profile() is not None
ok([was(0), was(1), was(True), was(2), was(3), was(3, 90000)] == [True, False, False, False, True, False], "tries"); ok(N.saved()["failed"] == 3, "known")
print(f"mac: {checks} checks passed", flush=True); os._exit(0)
