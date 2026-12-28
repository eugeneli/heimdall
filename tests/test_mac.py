"""python -I -X utf8 tests/test_mac.py    what only the Mac has: the window's title bar, videos from the Dock, the Save panel, file names, room on the disk, the
picture memory, frames kept from a preview, narrow pictures, a failing Neural Engine, setup. Only on a Mac; no model, no window is shown, seconds"""
import atexit, json, os, shutil, subprocess, sys, tempfile, time, unicodedata
from pathlib import Path
from types import SimpleNamespace as NS
if sys.platform != "darwin": print("mac: only on a Mac"); sys.exit(0)
ROOT = Path(__file__).resolve().parents[1]; sys.dont_write_bytecode = True; T = Path(tempfile.mkdtemp()); atexit.register(shutil.rmtree, T, True); checks = 0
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
def wait(until, s=3):
    end = time.time() + s
    while not until() and time.time() < end: ui.processEvents(); time.sleep(.01)
    return until()
for x in "cd": ui.open(x + ".mp4")
ok(not wait(lambda: len(got) > 1, .6), "not under a question about the open one"); q.setProperty("visible", False); ok(wait(lambda: got[1:] == ["d.mp4"]) and not wait(lambda: len(got) > 2, .5), "but after it, the last one")
a.engine = 1
for k in range(2): a._engine(1, dict(event="note", id=None, kind="no_neural")); ok(("no_neural" in a.notices) == (not k), "told once that the Neural Engine isn't working"); a.notices.clear()
def items(o): return [o] + [x for k in o.childItems() for x in items(k)]
hints = [str(o.property(k)) for o in items(w.contentItem()) for k in ("text", "hint", "help", "title") if o.property(k)]
ok(any("the Mac awake" in h or "The Mac may sleep" in h for h in hints) and not [h for h in hints if "QMLTYPE" in h or "undefined" in h or "PC" in h.split()], [h for h in hints if "QMLTYPE" in h or "PC" in h.split()])
a.engine = None; r = a.render; keep = r.state, r.st, r.spec, r.stretch, a.info; r.state, a.info = "running", True; r.spec, r.stretch = lambda: {}, lambda: (0, 1000)
left = [(setattr(r, "st", dict(total=1000, done=400, stage="upscaling", fps=.1, fresh=600, waiting=w)), r._info()["left"])[1] for w in (0, 300)]; r.state, r.st, r.spec, r.stretch, a.info = keep
ok(left == [A.S.time_text(6000, False) + " left", A.S.time_text(3000, False) + " left"], left)

# ---- files
f = T / unicodedata.normalize("NFC", "Café.mp4"); f.write_bytes(b"1"); g = unicodedata.normalize("NFD", str(f))
ok(str(f) != g and a.project_dir(str(f)) == a.project_dir(g), "one project for both spellings of a name"); names = []


class Panel:
    savePanel = staticmethod(lambda: Panel()); setNameFieldStringValue_ = lambda s, n: names.append(n); runModal = lambda s: 0
    def __getattr__(s, k): return lambda *a: None


real, AppKit.NSSavePanel = AppKit.NSSavePanel, Panel; told = []
AppKit.NSAlert = NS(alloc=lambda: NS(init=lambda: NS(setMessageText_=told.append, beginSheetModalForWindow_completionHandler_=lambda *a: None)))
for k in ("X.mp4", "X (2).mp4", "Y.mp4"): PM.dialog("", T / "X.mp4", []); (T / k).write_bytes(b"1")
AppKit.NSSavePanel = real; ok(names == ["X.mp4", "X (2).mp4", "X (3).mp4"], names); 
v = PM._no_replacing(); from Foundation import NSURL; tell = lambda n: v.panel_validateURL_error_(None, NSURL.fileURLWithPath_(str(T / n)), None)
first = lambda n: v.panel_userEnteredFilename_confirmed_(NS(directoryURL=lambda: NSURL.fileURLWithPath_(str(T))), n, False)
ok(first("new") == "new" and not told and first("X") is first("X.mp4") is None and len(told) == 2 and "Choose another name" in told[0], "a name that is taken is refused, with or without its ending")
ok(tell("new.mp4")[0] and not tell("X.mp4")[0] and "Choose another name" in tell("X.mp4")[1].localizedDescription(), "and once more at the end")

# ---- room on the disk: with what macOS clears away, before a render and during one
sys.argv = ["x", str(T / "data")]; import full, setup_mac as Q; GB = 2 ** 30; room = lambda gb: setattr(shutil, "disk_usage", lambda p: NS(free=gb * GB, total=1, used=1)); real = shutil.disk_usage; room(0)
ok(PM.free_gb(T) > .1, "free space as the Finder shows it"); f = object.__new__(full.Full); f.__dict__.update(U=NS(packets=lambda p: 5), work=T, fixes=[], fixed={}, bad=None); part = T / "part.mp4"
part.write_bytes(b"1"); f.store(part, 0, 5); ok(not f.bad, "a render goes on while macOS can make room"); part.write_bytes(b"1"); free, PM.free_gb = PM.free_gb, lambda p: .5; f.store(part, 0, 5); ok(f.bad, "and stops when it can't")
PM.free_gb = free; shutil.disk_usage = real; Q.F.missing_files = lambda: [("x", "nothing/x", "", 3 * 10 ** 9, "")] * there[1]


def enough(gb, packages, files, neural):
    global there
    there = packages, files; Q.F.missing_packages = lambda: [1] * packages; Q.F.free_gb = lambda: gb; Q.PROFILE = T / ("x" if neural else "")
    try: Q.check_mac(); return True
    except Q.Stop as x: assert "about" in str(x), x; return False
ok([enough(g, 1, 1, 1) for g in (11, 12)] == [False, True], "room for everything"); ok([enough(g, 0, 1, 1) for g in (9, 11)] == [False, True], "for the last step too when the packages are there already")
ok(enough(1, 0, 0, 0) and not enough(3, 0, 1, 0) and enough(5, 0, 1, 0), "and not for steps that are done")
c = Q.awake(); time.sleep(.3); ok(f"pid {c.pid}(caffeinate)" in subprocess.run(["pmset", "-g", "assertions"], capture_output=True, text=True).stdout, "no sleep during setup"); c.kill(); c.wait()

# ---- a render's speed: with what was made again after a pause and what waits for its turn
f.__dict__.update(clock=[100. + k for k in range(400)], began=99., made=350, a=NS(resident=30, skip_frames=False), fresh=380, status={}, spec=dict(id=1, size=[4, 4], source=[4, 4]),
                  E=NS(rt=NS(waiting=50), torch=NS(cuda=NS(get_device_name=lambda: "x", max_memory_reserved=lambda: 0)))); f.put = lambda now=False, **k: f.status.update(k)
f.measured(); ok(f.status["measured"]["ms_per_frame"] == 1000, f.status)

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
rt = NS(kept=M.Kept(4 * 30720), FC=NS(options={})); runs = []; aside = lambda: M.cuda.aside == rt.kept.held == rt.kept.bytes and not rt.kept.open      # 30720: 5 frames, counted in whole blocks of 32


def run(pieces, streams):
    for i, x, size, seed in pieces:
        runs.append((i, streams))
        for j in range(len(x)): yield i, j, torch.full((1, 3, *size), float(x[j].float().mean()), dtype=torch.half)
vid = lambda s, n=5: torch.full((n, 4, 4, 3), s, dtype=torch.uint8); go = lambda P, **k: [(i, j, float(y.mean())) for i, j, y in M.through(rt, run, iter(P), None, **k)]
P = [(0, vid(1), (4, 4), 42), (1, vid(2), (4, 4), 42)]; x = go(P); ok(runs == [(0, None), (1, None)] and len(x) == 10, "both run"); y = go(P); ok(len(runs) == 2 and x == y, "neither again")
go([P[0], (1, vid(3), (4, 4), 42)]); ok(runs[2:] == [(1, 1)], "only the new one, alone"); ok(aside() and len(rt.kept.d) == 3, "all fit")
go([P[0]]); ok(len(runs) == 3, "kept"); go([(0, vid(1), (4, 4), 43)]); go([P[0]], how=True); rt.FC.options = dict(a=1); go([P[0]]); rt.FC.options = {}; go([P[0]]); go([(0, vid(1), (8, 4), 42)])
ok(len(runs) == 7, "another start, way of running it, size or option is something else"); ok(aside() and len(rt.kept.d) == 4 and rt.kept.top == rt.kept.most, "the oldest went first, never more than the limit")
k = M.through(rt, run, iter([(0, vid(9), (4, 4), 42)]), None); next(k); ok(rt.kept.open == 30720, "room for all of it at the first frame"); k.close(); ok(aside(), "given back when it is stopped")
n = len(runs); go([(0, vid(9), (4, 4), 42)]); ok(len(runs) == n + 1, "nothing is kept of a run that was stopped"); n = len(rt.kept.d); go([(0, vid(5, 40), (4, 4), 42)]); ok(len(rt.kept.d) == n and aside(), "a piece that is too large pushes nothing out")
go([(0, vid(7), (4, 4), 42), (1, vid(7), (4, 4), 42)]); ok(aside(), "the same pictures twice count once"); rt.kept.limit(30720); ok(len(rt.kept.d) == 1 and aside(), "a lower limit"); rt.kept.clear(); ok(aside() and not rt.kept.held, "cleared")
rt.kept = None; n = len(runs); go(P); go(P); ok(len(runs) == n + 4, "full renders keep nothing")

# ---- the engine: previews keep, within the limit; out of memory -> once more without, then with one piece at a time. Region fixes too
import engine as EN, sizing as S, metal_post as MP; from mac_torch import TORCH; sent = []; EN.send = lambda e, **k: sent.append((e, k))
E = EN.Engine(); E.rt, E.torch, E.load, E.clean, E.settle, E.kernels = NS(), TORCH, lambda: None, lambda: None, lambda: None, lambda: 0; E.H = None; saw = []; import recavsr_util as U; U.probe = lambda f: dict(width=736, height=416)
TORCH.cuda.set_per_process_memory_fraction = type(TORCH.cuda).set_per_process_memory_fraction = lambda *q: None


def fake(fail):
    def render(m, st, size):
        K = E.rt.kept; saw.append((size[0], E.lean, round(K.most / 2 ** 30, 1))); K.reserve(1000) and K.drop(1000, 0)
        if len(saw) <= fail: raise torch.OutOfMemoryError
        return dict(size=size)
    saw.clear(); E.render = render; E.preview(dict(cmd="preview", settings=dict(skip="off"), sizes=[[1920, 1080], [1024, 578]], memory_gb=23.4, file="x")); ok(E.rt.kept is None, "only for previews"); return list(saw)
big = round(S.room_to_keep(1920, 1080, 22.4, (), (736, 416)), 1); ok(213 * 1920 * 1088 * 6 / 2 ** 30 < big < 4.5, "5 seconds at 1920x1080 fit on a Mac with 32 GB")
ok(fake(0) == [(1920, False, big)], saw); ok([x[:2] for x in fake(2)] == [(1920, False), (1920, False), (1920, True)] and saw[1][2] == 0 < saw[2][2], saw)
ok(S.room_to_keep(1920, 1080, 16.0, (), (1920, 1080)) == 0 < S.room_to_keep(1920, 1080, 16.0, (), (1920, 1080), lean=True) < 1.5, "never past the limit")
tries = []


def versions(m):
    tries.append(E.lean)
    if len(tries) < 2: raise RuntimeError("MPS backend out of memory (MPS allocated: 20 GB)")
    return "made"
E.versions = versions; ok(E.fix({}) == "made" and tries == [False, True], "a region fix tries again with less memory")

# ---- faces found with another size limit aren't taken for this one
import hybrid_facefix as FX; seen, W = [], T / "work" / "run"; W.mkdir(parents=True); E.say = E.heads = lambda *q: None; low = FX.LO


def scan(src, n, skip, lo, hi, d): seen.append(d.name); (d / "dense_1.json").write_text("[]"); (d / f"tilted_{lo}_{hi}.json").write_text("[]")
E.FX = NS(LO=70, _scan_dense=scan, segment_weights=lambda *q: {})
for E.FX.LO in (70, 70, 52): E.shot_faces("x", 240, 100, 180, 0, [], [], 320, True, W.parent, W)
ok(seen == ["shot_0_240_70"] * 2 + ["shot_0_240_52"], seen)

# ---- two filters of the same length are two filters
MP._taps.clear(); MP.StaticLock(None, None, 20, (.1, .2), 1.); x = torch.rand(3, 64, 64, device="mps").half(); s = (torch.rand(3, 64, 64, device="mps") * 255).byte(); y = MP.tone(x, s, 1., 5.); MP._taps.clear()
z = MP.tone(x, s, 1., 5.); ok(not torch.equal(y, x) and torch.equal(y, z), "tone after the static lock")

# ---- the counters of pixels go past 32 bits, as in a long still shot
x = torch.full((20, 32, 32, 3), 90, dtype=torch.uint8, device="mps"); got = []; L = MP.StaticLock(got.append, NS(gpu=lambda a, b: x[a:b]), 20, (1., 2.), 1.); L.cover.fill_(2 ** 32 - 5); L(x)
ok(len(got) == 20 and round(L.close() * 32 * 32) == 2 ** 32 - 5 + 20 * 32 * 32, "pixels held still"); E_ = MP.Finish((32, 32), .1, .3, 0.); E_.clip.fill_(2 ** 32 - 5); P = torch.empty((48, 32), dtype=torch.uint16, device="mps")
E_(torch.full_like(x[0], 255), x[0], x[0].permute(2, 0, 1).contiguous(), torch.zeros((32, 32), device="mps"), P); ok(int(E_.clip) == 2 ** 32 - 5 + 3 * 32 * 32, "clamped values")

# ---- pictures narrower than 8 tokens: each token sees its window, in every frame
q, k, v = (torch.randn(a_, b_, 15, 64) for a_, b_ in ((1, 2), (3, 1), (3, 1))); out = K.window_attention(q, k, v, (2, 0), 3, 5, (3, 3), True)
s = [f_ * 15 + r_ * 5 + c for f_ in (0, 1) for r_ in range(3) for c in (0, 1, 2)]; k2, v2 = (x[[2, 0], 0].reshape(-1, 64)[s] for x in (k, v))      # what the token at the left edge sees
z = torch.softmax(q[0, 1, 0] @ k2.T / 8, -1) @ v2; ok(torch.allclose(out[0, 64:], z, atol=1e-4), "narrow attention")

# ---- a Neural Engine that fails: three tries, then once a day; and older models aren't used meanwhile
N.PROFILE = T / "profile.json"
def was(k, age=0): N.PROFILE.write_text(json.dumps(dict(chip=N.chip(), tokens=N.TOKENS, blocks=0, failed=k))); os.utime(N.PROFILE, (time.time() - age,) * 2); return N.profile() is not None
ok([was(0), was(1), was(True), was(2), was(3), was(3, 90000)] == [True, False, False, False, True, False], "tries"); ok(N.saved()["failed"] == 3, "known")
# ---- its models: one that is missing or damaged is made again, at the next start; without the package it isn't tried again and again
import contextlib, io; real, N.path, N.model = (N.path, N.model), lambda i: T / f"m{i}", lambda i: N_real(i); N_real = real[1].__wrapped__; N.model.cache_clear = lambda: None
def blocks(n): N.PROFILE.write_text(json.dumps(dict(chip=N.chip(), tokens=N.TOKENS, blocks=n, failed=0)))
def ready():
    with contextlib.redirect_stdout(io.StringIO()): return N.ready()
blocks(2); (T / "m0").mkdir(); (T / "m0" / "x").write_bytes(b"1"); ok(not ready() and not (T / "m0").exists(), "Core ML can't load it: deleted, measured again")
N.model = lambda i: i; N.model.cache_clear = lambda: None; ok(ready(), "all there"); hidden, sys.modules["CoreML"] = sys.modules.get("CoreML"), None
blocks(0); ok(ready() and N.available() == [], "GPU only, without Core ML's package: nothing to do again"); blocks(2); ok(not ready(), "gone since: measured again"); sys.modules["CoreML"] = hidden; N.path, N.model = real

# ---- measuring the Mac: what the GPU-only engine filled is free when Core ML gets its turn, and the threads are the ones there are
import calibrate as Q_, weakref; N.PROFILE = T / "measured.json"; N.workers(); made, held = [], []


class Small:
    streams, span = [], 1
    def __init__(s, *q, **k): s._stream(0)
    def _stream(s, i): s.streams = s.streams or [torch.nn.Module()]; held.append(weakref.ref(s.streams[0])); return s.streams[0]
    def step(s, x): held.append(weakref.ref(x)); return x
    def decode(s, *q): pass
    def release(s, keep): s.streams = []; held.append([r for r in held if r() is not None])


class Port_:
    def submit(s, w, *q): made.append(w); raise RuntimeError("enough")
old = Q_.C, Q_.tiles, Q_.check, Q_.gpu_tail, N.Port, N.DIR, sys.modules.get("ane_build"); Q_.C = NS(load=lambda *q, **k: NS(transformer=NS(dim=N.DIM)), Engine=Small); Q_.W = Q_.H = 32; N.Port, N.DIR = Port_, T
Q_.tiles, Q_.check, Q_.gpu_tail, sys.modules["ane_build"] = dict, lambda: None, lambda *q: None, NS(build=lambda *q: None)
with contextlib.redirect_stdout(io.StringIO()): p = Q_.run(["x"])
ok(p["failed"] == 1 and held[-1] == [] and len(held) > 4, "memory given back"); ok(made == [N.workers()], "no threads of its own")
Q_.C, Q_.tiles, Q_.check, Q_.gpu_tail, N.Port, N.DIR, sys.modules["ane_build"] = old

# ---- Apple's face detector fails: three tries, then the window hears that it was the detector; the search path doesn't grow
import hybrid_faces as HF, macface; n, real = [], macface.detect
def broken(*q): n.append(1); raise RuntimeError("Vision face detector: no")
def said():
    with contextlib.redirect_stderr(io.StringIO()):
        try: HF._detect([]); return "nothing"
        except HF.NoDetector: return len(n)
macface.detect = broken; p = len(sys.path); ok(said() == 3, n); macface.detect = lambda *q: "faces"; ok(HF._detect([]) == "faces" and len(sys.path) == p, "path"); macface.detect = real

# ---- small faces: a broken picture is noticed
from mac_faces import Mixer
def small(v):
    m = object.__new__(Mixer); m.dev = "mps"; m.sp = NS(size=(192, 256), m=lambda x: torch.full((1, 3, x.shape[2] * 2, x.shape[3] * 2), v, device="mps"))
    y = m.span(torch.zeros(96, 128, 3, dtype=torch.uint8), [(40, 40, 8, 1)], margin=8); return tuple(y.shape), int(m.nan) > 0
ok(small(.5) == ((3, 192, 256), False) and small(float("nan"))[1], "counted")

# ---- the command line starts
p = subprocess.run([sys.executable, "-I", "-B", "-X", "utf8", str(ROOT / "hybrid_recavsr.py"), "--help"], capture_output=True, text=True); ok(not p.returncode and "--engine-wh" in p.stdout, p.stderr[-300:])

import metal_engine as C; blocks = []; C.loader = NS(load=lambda *q, **k: None); C.prepare_model = lambda m, ane: blocks.append(list(ane)); N.available = lambda n=None: list(range(30 if n is None else n))
was(2); C.load(1, 2, 3); N.PROFILE.unlink(); C.load(1, 2, 3); ok(blocks == [[], list(range(30))], "older models aren't used after a failure")
print(f"mac: {checks} checks passed", flush=True); shutil.rmtree(T, True); os._exit(0)
