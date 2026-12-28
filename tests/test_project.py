"""The work on a video must survive accidents: a failed file check, a damaged project file, another video opened too soon, a pause.
A hidden window, no GPU work, a few seconds:  python -I -X utf8 tests/test_project.py"""
import json, os, sys, tempfile, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]; sys.dont_write_bytecode = True; t = tempfile.mkdtemp()
os.environ.update(UPSCALER_DATA_DIR=t + "/data", QT_QPA_PLATFORM="offscreen", QT_QPA_FONTDIR="C:/Windows/Fonts")
sys.path[:0] = [str(ROOT), str(ROOT / "gui")]; sys.path.append(str(ROOT / ".gui_deps"))
import upscaler_gui as G, av, numpy as np
from PySide6.QtCore import QEventLoop, QTimer
import app as A

checks = 0


def ok(x, what):
    global checks
    checks += 1; assert x, what


def wait(until, s=30):
    e = time.time() + s
    while not until() and time.time() < e: L = QEventLoop(); QTimer.singleShot(30, L.quit); L.exec()
    return until()


def film(f, level):
    with av.open(str(f), "w") as c:
        s = c.add_stream("libx264", rate=30); s.width, s.height, s.pix_fmt = 320, 240, "yuv420p"
        for i in range(120):
            for p in s.encode(av.VideoFrame.from_ndarray(np.full((360, 320), level + i % 9, np.uint8), format="yuv420p")): c.mux(p)
        for p in s.encode(None): c.mux(p)


T = Path(t).resolve() if A.MAC else Path(t); one, two = T / "one.mp4", T / "two.mp4"; film(one, 80); film(two, 140)

# which card: the one the model runs on, not the driver's first one
two_cards = [dict(name="GTX 1650", total=4., free=4., uuid="GPU-aa", cc=(7, 5)),
             dict(name="RTX 5070", total=12., free=11., uuid="GPU-bb", cc=(12, 0))]
real, E = A.cards, os.environ
for have, var, want, then in ((two_cards, "", "RTX 5070", "GPU-bb"), (two_cards, "GPU-aa", "GTX 1650", "GPU-aa"), (two_cards, "GPU-gone", "RTX 5070", "GPU-bb"), (two_cards, "0", "GTX 1650", "0"), (two_cards[1:], "GPU-gone", "RTX 5070", "GPU-bb"), (two_cards[1:], "", "RTX 5070", ""), ([], "", "", "")):
    if A.MAC: break                                                          # (one GPU, no choice)
    E["CUDA_VISIBLE_DEVICES"] = var; A.cards = lambda: have
    ok(A.read_gpu()["name"] == want and E.get("CUDA_VISIBLE_DEVICES", "") == then, ("card", var, E.get("CUDA_VISIBLE_DEVICES")))
A.cards = real; E.pop("CUDA_VISIBLE_DEVICES", None); E.pop("CUDA_DEVICE_ORDER", None)
A.read_gpu = lambda *a: dict(name="Apple M2 Pro", total=32.0, free=24.0) if A.MAC else dict(name="NVIDIA GeForce RTX 5070", total=11.94, free=11.0)
A.App._build = lambda *x, **k: None      # (nothing goes to the GPU)
ui, a, e_, w = G.build([])
shot = lambda n, lo, asked: dict(file=n, first=lo, lo=lo, hi=lo + 30, fps=[30, 1], size=asked["size"], asked=asked, label="", peak_gb=1, made=1)

# five seconds on or back from the window, and both notes about missing models
from PySide6.QtQml import QQmlExpression
a.open(str(one)); ok(wait(lambda: a.scanned), "scan"); x = QQmlExpression(e_.rootContext(), w, "App.jump(1)"); x.evaluate()
ok(not x.hasError() and a.player.target == 30, "jump"); a.player.goto(0)

# [ and ]: exactly the frame on screen, however short the video is, and the other end stays
def items(o): return [o] + [x for k in o.childItems() for x in items(k)]
def bars(): return sorted((o for o in items(w.contentItem()) if o.property("color") and o.property("color").name(o.property("color").NameFormat.HexArgb) == "#c80b0b0d"), key=lambda o: o.x())
keep = a.info, a.project; tl = [o for o in items(w.contentItem()) if o.metaObject().indexOfProperty("hoverX") >= 0][0]
for n in (60, 36000):
    a.info, a.project, got = dict(keep[0], frames=n), dict(keep[1]), []
    a._settings_moved = lambda: 0; a.save_timer.stop()
    for side, at in ((-1, n - 20), (1, n - 10), (1, n - 20), (-1, n - 1), (0, 5), (1, 0)): a.player.target = at; a.setPart(side); a.save_timer.stop(); got.append(a.part())
    ok(got == [(n - 20, n), (n - 20, n - 9), (n - 20, n - 19), (n - 1, n), (0, n), (0, 1)], got)
    a.project["part"] = [n // 3, n // 2]; a.changed.emit(); a.settingsChanged.emit(); wait(lambda: False, .1); L, R = bars(); at = lambda f: f / (n - 1) * tl.width()
    ok(abs(L.x() + L.width() - at(n // 3)) < .6 and abs(R.x() - at(n // 2 - 1)) < .6 and tl.width() > 300, (L.width(), R.x(), at(n // 3), at(n // 2 - 1)))
for lo, hi, text, name in ((61, 62, "0:02.03 to 0:02.06", " 0.02.03-0.02.06"), (1799, 1800, "0:59.96 to 1:00.00", " 0.59.96-1.00.00"), (60, 360, "0:02 to 0:12", " 0.02-0.12"), (0, 36000, "", "")):
    a.project["part"] = [lo, hi]; ok((a._part_info()["text"], a.part_name()) == (text, name), (a._part_info()["text"], a.part_name()))
a.info, a.project = keep; del a._settings_moved; a.changed.emit(); a.settingsChanged.emit()

# the brackets on the timeline can be dragged, but not past each other
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtTest import QTest
def drag(side, f):
    g = next(o for o in items(tl) if o.property("side") == side); y = 20; B = Qt.MouseButton.LeftButton; N = Qt.KeyboardModifier.NoModifier
    at = lambda x: tl.mapToScene(QPointF(x, y)).toPoint(); QTest.mousePress(w, B, N, at(g.x() + 5)); QTest.mouseMove(w, at(g.x() + 9)); QTest.mouseMove(w, at(f / (a.info["frames"] - 1) * tl.width())); QTest.mouseRelease(w, B, N, at(f / (a.info["frames"] - 1) * tl.width())); wait(lambda: False, .1)
    return a.part()
a.player.goto(20); a.setPart(-1); a.player.goto(40); a.setPart(1); wait(lambda: False, .1)
got = [drag(-1, 10), drag(1, 30), drag(1, 3), drag(1, 50), drag(-1, 55)]; ok(got == [(10, 41), (10, 31), (10, 11), (10, 51), (50, 51)], got)
a.setPart(0); a.player.goto(0)

# the sizes go from small to large; what is in force stays the suggested one, and a picked one is the one that was clicked
for key in ("ai_size", "output"):
    L = a.options(key); ok([x[0] for x in L] == sorted(x[0] for x in L) and sum("suggested" in x[1] for x in L) == 1, L)
    s_ = a.setting(key); ok(a.value(key) == L[s_["index"]][0] and "suggested" in s_["text"] and not s_["changed"], s_)
    i = next(i for i, x in enumerate(L) if x[2] and "suggested" not in x[1]); a.choose(key, i); ok(a.value(key) == L[i][0] and a.setting(key)["changed"], (key, L[i])); a.resetSettings()

# a setting picked with the mouse: the closed pop-up no longer listens to the keyboard
v = next(o for o in items(w.contentItem()) if o.property("key") == "detail"); mid = lambda o: o.mapToScene(QPointF(o.width() / 2, o.height() / 2)).toPoint()
click = lambda o: (QTest.mouseClick(w, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, mid(o)), wait(lambda: False, .15))
click(v); rows = [o for o in items(w.contentItem()) if o.metaObject().className().startswith("QQuickMouseArea") and o.isVisible() and o.height() == 34 and o.width() > 200]
ok(w.property("menuOwner") is not None and len(rows) == 4, ("pop-up", len(rows))); click(rows[1]); was = a.setting("detail")["text"]; ok(w.property("menuOwner") is None and was == a.setting("detail")["options"][1]["text"], was)
for k in (Qt.Key.Key_Down, Qt.Key.Key_Down, Qt.Key.Key_Return): QTest.keyClick(w, k)
ok(a.setting("detail")["text"] == was, ("changed unseen", was, a.setting("detail")["text"])); a.resetSettings()

# a button or a setting that disappears lets go of the keyboard: Space plays again and doesn't press what can't be seen
from PySide6.QtCore import qInstallMessageHandler
from PySide6.QtQuick import QQuickItem
named = lambda n: next(o for o in items(w.contentItem()) if n in (o.property("text"), o.property("label")) and o.property("isControl") and o.isVisible())
R = a.render; R.state = "paused"; R.changed.emit(); wait(lambda: False, .1); pressed = []; real, R.resume = type(R).resume, lambda: pressed.append(1)
for n in ("Resume", "Memory limit"):
    R.state = "paused"; R.changed.emit(); wait(lambda: False, .1); named(n).forceActiveFocus(); ok(w.property("onControl"), ("reached with Tab", n))
    R.state = ""; R.changed.emit(); wait(lambda: False, .1); QTest.keyClick(w, Qt.Key.Key_Space); ok(not w.property("onControl") and not pressed and w.property("menuOwner") is None and a.player._play, ("pressed unseen", n)); a.player.pause()
del R.resume
up = w.findChild(QQuickItem, "paneLeft"); named("Preview frame").forceActiveFocus(); QTest.mouseClick(w, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, mid(up)); ok(not w.property("onControl"), "a click on the picture lets go too")

# the row with the volume settles: opened with a video that has sound, at any width, and after the fix tool
loud = T / "loud.mp4"
with av.open(str(one)) as c, av.open(str(loud), "w") as o:
    v = o.add_stream_from_template(c.streams.video[0]); s_ = o.add_stream("aac", rate=48000)
    for p in c.demux(video=0):
        if p.dts is not None: p.stream = v; o.mux(p)
    g = av.AudioFrame.from_ndarray(np.zeros((2, 1024), np.float32), format="fltp", layout="stereo"); g.sample_rate = 48000; g.pts = 0; o.mux(s_.encode(g)); o.mux(s_.encode(None))
heard = []; old = qInstallMessageHandler(lambda k, c, x: heard.append(x)); a.open(str(loud)); ok(wait(lambda: a.scanned) and a.hasAudio, "sound")
for x in (900, 1480, 940, 1100, 900):
    w.resize(x, 700); a.setPart(-1 if x > 1000 else 0); a.fixer.start(); wait(lambda: False, .06); a.fixer.cancel(); wait(lambda: False, .06)
a.setPart(0); w.resize(1200, 800); a.open(str(one)); wait(lambda: a.scanned); qInstallMessageHandler(old); ok(not [x for x in heard if "loop" in x], heard[:2])

r = a.render; a.project["render"] = dict(id="1")
r.state, r._read, r._learn = "running", lambda: dict(state="running", notes=["no_span", "no_pose"]), lambda: None; A_ = __import__("render")
keep, A_.alive = A_.alive, lambda d: True
r._poll(); ok({"no_span", "no_pose"} <= set(a.notices), ("notes", a.notices)); a.notices.clear(); r._poll(); ok(not a.notices, "said once")
A_.alive = keep; r.poll.stop(); r.state, r.st = "", {}; del r._read, r._learn; a.project.pop("render")

# a failed file check never hides work
a.open(str(one)); ok(wait(lambda: a.scanned), "scan"); d = a.dir; ok(a.canPreview, "ready")
(d / "preview_0007.mp4").write_bytes(one.read_bytes()); a.project["previews"].append(shot("preview_0007.mp4", 0, a._signature()))
(d / "fixes" / "fix_0003").mkdir(parents=True); a.kind.pop("fill", None); a._scanned(a.scan, dict(event="failed", text="x")); wait(lambda: False, .3)
ok(a.dir == d and len(a.project["previews"]) == 1 and "Delete work" in a.notices["scan"] and a.scan_failed, "failed check with work"); a.notices.clear()

# a damaged project file: its previews and fixes stay, also the second time, and new ones get other names
a.open(str(two)); (d / "project.json").write_bytes(bytes(900)); a.open(str(one))
ok((d / "project_damaged.json").exists() and a.project["count"] == 7 and a.project["fix_count"] == 3, ("names", a.project))
a.open(str(two)); a.open(str(one)); ok((d / "preview_0007.mp4").exists() and (d / "fixes" / "fix_0003").exists() and a.project["count"] == 7, "damaged project")

# without work it does go on with the damaged frames filled in
a.open(str(two)); wait(lambda: a.scanned); e = a.dir; a._scanned(a.scan, dict(event="failed", text="x"))
ok(wait(lambda: a.dir != e, 5) and a.dir.name == "filled", "filled")

# a file check that dies says so
a.open(str(one)); wait(lambda: a.scanned); a.scanned = False; a._scanned(a.scan, dict(event="ended", code=1))
ok(a.scan_failed and "scan" in a.notices, "dead check")

# a fix during a pause is made in the size of the paused render, whatever the limit says now
a.open(str(one)); wait(lambda: a.scanned); s = a._signature(); L = a.outputs(); old = dict(s, size=[640, 480], output=[640, 480])
ok(old != s, "other size"); sent = []; F = a.fixer
a.project["render"] = dict(id="1", file=a.src, out=str(T / "out.mp4"), size=old["size"], source=list(a.source()), settings=dict(old),
                           label="", asked=old)
a.render.state = "paused"
a._begin_job = lambda size, then, **k: (setattr(a, "job", dict(id="x", then=then)), sent.append(size))
a.engine = type("E", (), dict(send=lambda s, **m: sent.append(m), close=lambda s, **k: None))()
F.state, F.lo, F.hi, F.whole_ = "draw", 10, 40, True; F.make()
ok(sent[0] == (640, 480) and sent[1]["settings"]["output"] == [640, 480] and sent[1]["sizes"][0] == (640, 480), ("fix in a pause", sent))
a.job = None; F.state = ""; a.engine = None; a.project["render"]["finished"] = 1; ok(F._asked() == s, "after the render: today's settings")
a.project["render"].pop("finished")
a.project["fixes"] = [dict(id="fix_0009", lo=0, hi=30, out=[1280, 960], undo=False, applied=False, version="span", asked=s, versions=[])]
a.scanned = False; a.render.resume(); L = F.for_render([640, 480], 0, 120); ok([(x["id"], x["out"]) for x in L] == [("fix_0009", [640, 480])], "a fix made for another output size goes in"); a.render.state = "paused"
a.project["fixes"] = []

# Keep while the file is in use: no other video in between, and nothing is touched after one was opened anyway
a.render.state = ""; a.project["render"].update(finished=1)
r = a.project["review"] = dict(old=str(T / "out.mp4"), new=str(T / "out (fixed).mp4"), all=[], done=[], gone=[])
Path(r["old"]).write_bytes(b"old"); Path(r["new"]).write_bytes(b"new")
h = open(r["old"], "rb")
if A.MAC:                                                                    # (there an open file can be replaced: play the busy one)
    def busy(*x): raise PermissionError("in use")
    real_, os.replace = os.replace, lambda x, y: busy() if str(y) == r["old"] and not h.closed else real_(x, y)
F.keep(); ok(F.swapping, "swapping"); a.open(str(two)); ok(a.path == str(one), "not now"); F.swapping = False
a.open(str(two)); a.project["review"] = dict(old="x", new="y"); wait(lambda: False, .6)
ok(a.path == str(two) and a.project["review"] == dict(old="x", new="y") and not F.swapping and Path(r["new"]).exists(), "another video")
h.close(); a.project.pop("review")
if A.MAC: os.replace = real_
a.open(str(one)); ok(Path(r["new"]).exists() and a.project.get("review"), "still there"); F.keep()
ok(wait(lambda: not F.swapping, 5) and Path(r["old"]).read_bytes() == b"new" and not a.project.get("review"), "kept")

# a clock that jumps: said, and nothing can be rendered
a._scanned(a.scan, dict(event="jump", at=3.0)); ok(not a.canPreview and "0:03" in a.notices["scan"], "jump"); a.open(str(two))
ok(a.canPreview, "the next video is fine")

# a question about the work is open: no video can be dropped on it
from PySide6.QtQuick import QQuickItem
drop = next(x for x in w.findChildren(QQuickItem) if x.metaObject().className().startswith("QQuickDropArea")); ok(drop.isEnabled(), "drop")
a.project["to_fix"] = [5]; w.close(); wait(lambda: False, .3); ok(w.isVisible() and not drop.isEnabled(), "question")
ok(len({round(named(n).mapToScene(QPointF(0, named(n).height() / 2)).y()) for n in ("Delete work", "Save")}) == 1, "its buttons are in line")
# measurements that can't be saved don't cost the preview
a.open(str(one)); wait(lambda: a.scanned); a.engine = type("E", (), dict(send=lambda s, **m: sent.append(m), close=lambda s, **k: None))()
n = len(a.project["previews"]); (a.dir / "preview_0050.mp4").write_bytes(one.read_bytes())
a.job = dict(id="p", then=None, file="preview_0050.mp4", asked=a._signature(), label="x", serial=a.serial, src=a.source(), build=None,
             cold=False, stage="upscaling", opt=False, done=0, total=1)
write = A.write_json
def full(f, x):
    if f.name == "measurements.json": raise OSError(28, "No space left on device")
    write(f, x)
A.write_json = full
a._engine(a.engine, dict(event="preview_done", id="p", gpu="g", size=[640, 480], first=0, lo=0, hi=30, fps=[30, 1], peak_gb=6., resident=30,
                         rendered=90, ms_per_frame=20., optimized=False, certain=True))
A.write_json = write
ok(a.job is None and len(a.project["previews"]) == n + 1, "preview kept"); a.engine = None

# a face detector that doesn't work is no damaged video
a._scanned(a.scan, dict(event="failed", faces=True, text="x")); ok("ace detection" in a.notices["scan"] and a.dir.name != "filled", "detector")

# playing stops although the last pictures can't be read
P = a.player; f = T / "cut.mkv"
with av.open(str(one)) as c, av.open(str(f), "w") as o:
    v = o.add_stream_from_template(c.streams.video[0]); K = [p for p in c.demux(video=0) if p.dts is not None]
    for k, p in enumerate(K):
        if k > 112: q = av.Packet(bytes(p.size)); q.pts, q.dts, q.time_base = p.pts, p.dts, p.time_base; p = q
        p.stream = v; o.mux(p)
a.open(str(f)); wait(lambda: a.index.pts is not None, 10); P.goto(80); wait(lambda: False, .5)
for s in (P.left, P.right): s.size = (32, 24); s.pane = s.pane or type("N", (), dict(im=None, show=lambda s, x: setattr(s, "im", x)))()
P.play(); ok(P.playing, "plays"); ok(wait(lambda: not P.playing, 8), "stops at the end")

# temporary files of a finished video with [...] in its name; the parts of a render that failed as it was resumed
F.going = dict(new=str(T / "A [1080p]_x.mp4"))
L = [T / "A [1080p]_x.video.part.mp4", T / "A [1080p]_x.video.part.mp4.0.run.mp4", T / "A 1_x.video.part.mp4"]
[x.write_bytes(b"1") for x in L]; F._leftovers()
ok([x.exists() for x in L] == [False, False, True], "leftovers"); a.open(str(one)); w_ = a.dir / "hy_test"; w_.mkdir()
(w_ / "c_00000000_00000060.mp4").write_bytes(b"1")
a.project["render"] = dict(id="2", file=a.src, out=str(T / "o2.mp4"), size=[640, 480], source=list(a.source()), settings=a._signature(),
                           label="", asked=a._signature(), work="hy_test")
a.render.state, a.render.st = "paused", {}; a.render.discard()
ok(not (w_ / "c_00000000_00000060.mp4").exists(), "parts of a cancelled render")

# a finished video that was moved or deleted: the button says so, and the line is gone the next time
import subprocess; out = T / "o3, [x].mp4"; out.write_bytes(one.read_bytes()); r = a.render; ran = []
real, subprocess.Popen = subprocess.Popen, lambda c, **k: ran.append(c)
a.project["render"] = dict(id="3", file=a.src, out=str(out), size=[640, 480], source=list(a.source()), settings=a._signature(), label="",
                           asked=a._signature(), finished=1)
a.notices.clear()
r.opened(); ok(r.state == "done", "finished line"); r.showFile(); ok(ran == [["/usr/bin/open", "-R", str(out)] if A.MAC else f'explorer /select,"{out}"'] and not a.notices, ("shown", ran))
r.parts = []; a.player.right.cache.clear(); a.player.right.dec.let_go(out); out.unlink(); r.showFile()
ok(len(ran) == 1 and "no longer" in a.notices["engine"] and r.state == "", "gone while open")
r.opened(); ok(r.state == "" and not r.spec().get("seen"), "gone before"); subprocess.Popen = real; a.project.pop("render")
# a preview of one frame covers that frame only, though its file starts earlier (the model's run-up)
a.project["previews"] = [dict(shot("preview_0007.mp4", 10, a._signature()), lo=25, hi=26)]; a.project.pop("picked", None); a.clips.clear()
(a.dir / "preview_0007.mp4").write_bytes(one.read_bytes())
c = a._preview_clip(25)
ok([a._shown(f) is None for f in (10, 24, 25, 26)] == [True, True, False, True] and (c[0].first, c[1], c[2]) == (10, 25, 25)
   and [(m["lo"], m["hi"]) for m in a._marks()] == [(25, 26)], "one frame")
# what the player shows is what a render takes
S1 = a._signature(); S2 = dict(S1, detail="off"); F, P = a.fixer, a.project; P["fixes"] = []; P.pop("render", None); r.parts, r.older, r.state = [], [], ""
def new(k, lo, asked, **kw):
    f = f"preview_{k:04d}.mp4"; (a.dir / f).write_bytes(one.read_bytes()); p = dict(shot(f, lo, asked), pick=a.next_pick(), **kw); P["previews"].append(p); return p
names = lambda *x: [int(p["file"][8:12]) for p in F.edits(S1, *(x or (0, 120)))]
P["previews"] = []; p1 = new(11, 0, S1); ok(names() == [], "the video's own settings"); p2 = new(12, 40, S2); ok(names() == [12] and names(80, 120) == [], "other settings")
p = new(17, 40, dict(S1, detail="strong")); ok(names() == [17], "only the top one of a pile"); P["previews"].remove(p)
p3 = new(13, 50, S1); ok(names() == [12, 13] and a._shown(55) is p3 and a._shown(45) is p2, "own settings on top of others")
a.player.goto(55); a._pick("preview_0012.mp4"); ok(names() == [12] and a._shown(55) is p2, "switched back"); ok("1 preview" in a.renderHint, a.renderHint)
p4 = dict(new(14, 90, S2), hi=91); P["previews"][-1] = p4; ok(names() == [12], "a single frame stays out")
P["render"] = dict(id="9", file=a.src, out=str(T / "o9.mp4"), size=S1["size"], source=list(a.source()), settings=S1, label="", asked=S1)
F.begin_render(S1, 0, 120); x = F.fixes[0]; ok([y["preview"] for y in F.fixes] == ["preview_0012.mp4"] and (F.folder(x["id"]) / "raw_preview.mp4").exists() and not a.fixer.here["ok"], "in the list")
F.take_previews(S1, 0, 120, True); ok(len(F.fixes) == 1 and not x["undo"], "resumed, nothing new")
r.state = "paused"; r.parts = [dict(file=str(one), lo=0, hi=120, first=0, fps=[30, 1], label="", asked=S1)]; a._pick(str(one)); ok(a._shown(55) is r.parts[0] and names() == [12], "looking at the part while paused")
a._pick("preview_0012.mp4"); a._pick("preview_0012.mp4"); a.removePreview(); F.take_previews(S1, 0, 120, True); ok(x["undo"], "removed while paused"); F.given_up(); ok(not F.fixes, "given up")
p5 = new(15, 60, S2); F.begin_render(S1, 0, 120); P["render"]["finished"] = 1; Path(P["render"]["out"]).write_bytes(one.read_bytes()); r.state = ""; F.rendered([F.fixes[0]["id"]])
ok(p5 not in P["previews"] and "preview" not in F.fixes[0] and F.fixes[0]["applied"] and not F._todo() and a._shown(5) is r.parts[0], "finished")
a.player.goto(65); ok(F.here["text"] == "Preview", F.here); p6 = new(16, 60, S1); ok(F._todo() == [p6] and F.strip["text"] == "1 change to apply" and not F.here["ok"], "a new preview for the finished video")
a._pick(str(one)); ok(not F._todo(), "the video is fine as it is"); P.update(fixes=[], previews=[]); P.pop("render")
# the picture shown now has a preview in it, and so what lies under that one too
P["render"] = dict(id="10", file=a.src, out=str(T / "o10.mp4"), size=S1["size"], source=list(a.source()), settings=S1, label="", asked=S1)
low, top = new(21, 40, S2), new(22, 50, S2); F.begin_render(S1, 0, 120); r.state = "paused"
r.parts = [dict(file=str(one), lo=0, hi=120, first=0, fps=[30, 1], label="", asked=S1)]; a.player.goto(55); a._pick(str(one))
ok(low.get("hidden") and top.get("hidden") and a._shown(55) is r.parts[0], "nothing older comes up")
r.parts = [dict(r.parts[0], hi=60), dict(r.parts[0], file=str(one) + "2", lo=60)]; ok(a._shown(55) is r.parts[0] and a._shown(65) is r.parts[1], "the same over two parts in a row")
r.parts[1]["lo"] = 61; ok(a._shown(55) is top, "but not over a gap")
# the rendered video is no version to switch to until it has the whole preview, and a click there does nothing, also not later
def seen(k=0):
    if k: a.flip(k)
    s = a._shown(a.player.target); return (s["file"][8:12] if a.own(s) else "video", a._flip()["count"])
base = r.parts[0]; part = lambda lo, hi: dict(base, file=str(one) + str(lo), lo=lo, hi=hi)
P["previews"] = []; low, top = new(31, 40, S2), new(32, 50, S2); r.parts = [part(0, 60)]; a.player.goto(45); before = json.dumps(P)
ok([seen(), seen(1), seen(-1)] == [("0031", 1)] * 3 and json.dumps(P) == before and a._flip()["text"] == low["label"], "one version left")
a.player.goto(55); ok([seen(), seen(1), seen(1), seen(-1)] == [("0032", 2), ("0031", 2), ("0032", 2), ("0031", 2)], "two previews can still be switched")
a.player.goto(45); r.parts.append(part(60, 90)); ok(seen() == ("0031", 2) and not any(p.get("hidden") for p in P["previews"]), "the video is back, and nothing switched by itself")
ok([seen(1), seen(1), seen(-1)] == [("video", 2), ("0031", 2), ("video", 2)], "and can be switched to")
r.parts = []; F.begin_render(S1, 0, 120); r.parts = [part(0, 120)]; ok(seen() == ("0031", 2), "a click for a render that is gone doesn't count for the next one")
P["previews"] = []; low, top = new(33, 50, S2), new(34, 40, S2); F.begin_render(S1, 0, 120); r.parts = [part(0, 75)]; ok(seen(1) == ("0034", 1), "what lies under it has to be finished too")
r.parts = [part(0, 80)]; ok(seen(1) == ("video", 2) and a._shown(75) is r.parts[0], "now it is")
P["previews"] = []; p = new(35, 40, S1); p["fix"] = "fix_0035"; P["fixes"] = [dict(id="fix_0035", lo=40, hi=70, version="span", undo=True, applied=False)]; ok(seen() == ("video", 1), "a fix that was taken back")
r.state, r.parts = "", []; P.update(fixes=[], previews=[]); P.pop("render")
# a fix made on a preview with other settings brings that picture along; what is on top goes in last
def fixed(k, lo, asked, **kw):
    p = new(k, lo, asked); p["fix"] = i = f"fix_{k:04d}"; F.folder(i).mkdir(parents=True, exist_ok=True)
    x = dict(id=i, lo=p["lo"], hi=p["hi"], version="span", out=S1["output"], applied=False, undo=False, asked=asked, **kw); P["fixes"].append(x); return x
new(23, 60, S2); f1, f2 = fixed(24, 0, S2), fixed(25, 60, S2); F.take_previews(S1, 0, 120, True)
ok(f1["whole"] and not f2["whole"] and F.goes_in(f1).name == "whole" and (F.goes_in(f1) / "raw_span.mp4").exists() and F.goes_in(f2) == F.folder(f2["id"]), "the picture around a fix")
P["fixes"].reverse(); F.take_previews(S1, 0, 120, True); ok([x["id"] for x in F.fixes if not x.get("preview")] == [f1["id"], f2["id"]], "the order of the player")
P.update(fixes=[], previews=[])
# a fix that is switched off in the player stays out of the video, and can be switched on again
P["render"] = dict(id="11", file=a.src, out=str(T / "o11.mp4"), size=S1["size"], source=list(a.source()), settings=S1, label="", asked=S1, finished=1)
Path(P["render"]["out"]).write_bytes(one.read_bytes()); r.parts = [dict(file=P["render"]["out"], lo=0, hi=120, first=0, fps=[30, 1], label="", asked=S1)]
f3 = fixed(26, 60, S1, versions=["current", "span"]); a.player.goto(65); video = P["render"]["out"]; sent = lambda: [x["id"] for x in F.for_render(S1["output"], 0, 120)]
ok(F._todo() == [f3] and F.here["ok"] and "1 fix" in a.renderHint, "a fix that is on")
a._pick(video); ok(not F._todo() and not F.here["ok"] and F.strip["state"] == "" and "fix" not in a.renderHint and f3 in F.fixes, "switched off")
F.begin_render(S1, 0, 120); r.state = "running"; ok(not sent() and f3 in F.fixes, "not in a render")
r.state = ""; F._again(f3, "span"); ok(F._todo() == [f3] and F.here["ok"], "used again")
F.begin_render(S1, 0, 120); r.state = "paused"; a._pick(video); F.take_previews(S1, 0, 120, True)
ok(sent() == [f3["id"]] and F.here["ok"], "looking at a paused render that has the fix in it")
f3["inside"] = False; F.take_previews(S1, 0, 120, True); ok(not sent() and not F.here["ok"], "made during the pause, then switched off")
r.state, r.parts = "", []; P.update(fixes=[], previews=[]); P.pop("render")
# a finished part that is playing is free for the render as soon as a fix has to go in
P["render"] = dict(id="12", file=a.src, out=str(T / "o12.mp4"), size=S1["size"], source=list(a.source()), settings=S1, label="", asked=S1, work="hy_play"); d = a.dir / "hy_play"; d.mkdir()
f = d / "c_00000000_00000120.mp4"; f.write_bytes(one.read_bytes()); r.state, r.st = "running", dict(stage="upscaling", work="hy_play"); r._look(True); a.player.right.size = (64, 48)
a.player.goto(0); a.player.play(); wait(lambda: str(f) in a.player.right.dec.open_); time.sleep(.2); ok(a.player.playing, "playing"); r.st["stage"] = "fixing"; r._look(True); t = time.time()
while time.time() - t < 1.5:
    wait(lambda: True)
    try: os.replace(f, f.with_suffix(".x")); break
    except PermissionError: time.sleep(.02)
ok(not f.exists(), "let go of"); a.player.pause(); r.state, r.st, r.parts, r.files = "", {}, [], set(); r.hold = False; P.pop("render")
# what goes wrong for a video that was open before isn't said about this one
keep = a.engine, a.job, a._end_job; a.engine, a._end_job = "engine", lambda *q: None
for old in (1, 0):
    a.dismiss("engine"); a.job = dict(id="x", serial=a.serial - old, build=None, then=None, stage="starting")
    a._engine("engine", dict(event="error", id="x", kind="problem", text="broken")); ok(("engine" in a.notices) == (not old), "whose error")
a.dismiss("engine"); a.engine, a.job, a._end_job = keep
# fewer frames than the file's header says, a menu that is out of date, and a resize while the video closes
a.player.goto(110); a.player.resize(100); ok(a.player.target == 99 and a.player.total == 100, "behind the end"); a.player.resize(120)
a.choose("detail", 99); a.choose("detail", -1); a.player.close(); a.player.refresh(); ok(a.player.total == 0, "closed")
print(f"project: {checks} checks passed", flush=True); a.quit(); os._exit(0)
