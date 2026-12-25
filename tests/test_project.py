"""The work on a video must survive accidents: a failed file check, a damaged project file, another video opened too soon, a pause.
A hidden window, no GPU work, a few seconds:  python -I -X utf8 tests/test_project.py"""
import json, os, sys, tempfile, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]; sys.dont_write_bytecode = True; t = tempfile.mkdtemp()
os.environ.update(UPSCALER_DATA_DIR=t + "/data", QT_QPA_PLATFORM="offscreen", QT_QPA_FONTDIR="C:/Windows/Fonts"); sys.path[:0] = [str(ROOT), str(ROOT / "gui")]; sys.path.append(str(ROOT / ".gui_deps"))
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


T = Path(t); one, two = T / "one.mp4", T / "two.mp4"; film(one, 80); film(two, 140)
A.read_gpu = lambda *a: dict(name="NVIDIA GeForce RTX 5070", total=11.94, free=11.0); A.App._build = lambda *x, **k: None      # (nothing goes to the GPU)
ui, a, e_, w = G.build([])
shot = lambda n, lo, asked: dict(file=n, first=lo, lo=lo, hi=lo + 30, fps=[30, 1], size=asked["size"], asked=asked, label="", peak_gb=1, made=1)

# a failed file check never hides work
a.open(str(one)); ok(wait(lambda: a.scanned), "scan"); d = a.dir; ok(a.canPreview, "ready"); (d / "preview_0007.mp4").write_bytes(one.read_bytes()); a.project["previews"].append(shot("preview_0007.mp4", 0, a._signature()))
(d / "fixes" / "fix_0003").mkdir(parents=True); a.kind.pop("fill", None); a._scanned(a.scan, dict(event="failed", text="x")); wait(lambda: False, .3)
ok(a.dir == d and len(a.project["previews"]) == 1 and "Delete work" in a.notices["scan"] and a.scan_failed, "failed check with work"); a.notices.clear()

# a damaged project file: its previews and fixes stay, also the second time, and new ones get other names
a.open(str(two)); (d / "project.json").write_bytes(bytes(900)); a.open(str(one)); ok((d / "project_damaged.json").exists() and a.project["count"] == 7 and a.project["fix_count"] == 3, ("names", a.project))
a.open(str(two)); a.open(str(one)); ok((d / "preview_0007.mp4").exists() and (d / "fixes" / "fix_0003").exists() and a.project["count"] == 7, "damaged project")

# without work it does go on with the damaged frames filled in
a.open(str(two)); wait(lambda: a.scanned); e = a.dir; a._scanned(a.scan, dict(event="failed", text="x")); ok(wait(lambda: a.dir != e, 5) and a.dir.name == "filled", "filled")

# a file check that dies says so
a.open(str(one)); wait(lambda: a.scanned); a.scanned = False; a._scanned(a.scan, dict(event="ended", code=1)); ok(a.scan_failed and "scan" in a.notices, "dead check")

# a fix during a pause is made in the size of the paused render, whatever the limit says now
a.open(str(one)); wait(lambda: a.scanned); s = a._signature(); L = a.outputs(); old = dict(s, size=[640, 480], output=[640, 480]); ok(old != s, "other size"); sent = []; F = a.fixer
a.project["render"] = dict(id="1", file=a.src, out=str(T / "out.mp4"), size=old["size"], source=list(a.source()), settings=dict(old), label="", asked=old); a.render.state = "paused"
a._begin_job = lambda size, then, **k: (setattr(a, "job", dict(id="x", then=then)), sent.append(size)); a.engine = type("E", (), dict(send=lambda s, **m: sent.append(m), close=lambda s, **k: None))()
F.state, F.lo, F.hi, F.whole_ = "draw", 10, 40, True; F.make(); ok(sent[0] == (640, 480) and sent[1]["settings"]["output"] == [640, 480] and sent[1]["sizes"][0] == (640, 480), ("fix in a pause", sent))
a.job = None; F.state = ""; a.engine = None; a.project["render"]["finished"] = 1; ok(F._asked() == s, "after the render: today's settings"); a.project["render"].pop("finished")
a.project["fixes"] = [dict(id="fix_0009", lo=0, hi=30, out=[1280, 960], undo=False, applied=False, version="span", asked=s, versions=[])]; a.scanned = False; a.render.resume(); ok("fixes" in a.notices, "a fix that is left out is said"); a.render.state = "paused"; a.project["fixes"] = []

# Keep while the file is in use: no other video in between, and nothing is touched after one was opened anyway
a.render.state = ""; a.project["render"].update(finished=1); r = a.project["review"] = dict(old=str(T / "out.mp4"), new=str(T / "out (fixed).mp4"), all=[], done=[], gone=[]); Path(r["old"]).write_bytes(b"old"); Path(r["new"]).write_bytes(b"new")
h = open(r["old"], "rb"); F.keep(); ok(F.swapping, "swapping"); a.open(str(two)); ok(a.path == str(one), "not now"); F.swapping = False; a.open(str(two)); a.project["review"] = dict(old="x", new="y"); wait(lambda: False, .6)
ok(a.path == str(two) and a.project["review"] == dict(old="x", new="y") and not F.swapping and Path(r["new"]).exists(), "another video"); h.close(); a.project.pop("review")
a.open(str(one)); ok(Path(r["new"]).exists() and a.project.get("review"), "still there"); F.keep(); ok(wait(lambda: not F.swapping, 5) and Path(r["old"]).read_bytes() == b"new" and not a.project.get("review"), "kept")

# a clock that jumps: said, and nothing can be rendered
a._scanned(a.scan, dict(event="jump", at=3.0)); ok(not a.canPreview and "0:03" in a.notices["scan"], "jump"); a.open(str(two)); ok(a.canPreview, "the next video is fine")

# a question about the work is open: no video can be dropped on it
from PySide6.QtQuick import QQuickItem
drop = next(x for x in w.findChildren(QQuickItem) if x.metaObject().className().startswith("QQuickDropArea")); ok(drop.isEnabled(), "drop")
a.project["to_fix"] = [5]; w.close(); wait(lambda: False, .3); ok(w.isVisible() and not drop.isEnabled(), "question")
print(f"project: {checks} checks passed", flush=True); a.quit(); os._exit(0)
