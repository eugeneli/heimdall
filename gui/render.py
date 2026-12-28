"""The window's side of a full render: starts gui/full.py, follows its status file, shows its live pictures. The render process does
not need the window: it can go on without it, and a window opened later finds it again."""
import ctypes, json, os, shutil, sys, time
from pathlib import Path

from PySide6.QtCore import Property, QObject, Qt, QTimer, Signal, Slot
from PySide6.QtGui import QImage, QWindow

import live, sizing as S
from live import lock_name

ROOT = Path(__file__).resolve().parents[1]
MAC = sys.platform == "darwin"
NO_NEURAL = "The Neural Engine isn't working right now, so everything takes 2 to 3 times as long. Heimdall tries it again later."
if MAC: import platform_mac as PM
ACTIVE = ("waiting", "running", "pausing")


def alive(d):
    """is a render process working in this project folder?"""
    if MAC: return PM.locked(PM.render_lock(d))
    K = ctypes.WinDLL("kernel32"); K.OpenMutexW.restype = ctypes.c_void_p; h = K.OpenMutexW(0x100000, False, lock_name(d))
    if h: K.CloseHandle(ctypes.c_void_p(h))
    return bool(h)


class Render(QObject):
    changed = Signal(); liveChanged = Signal(); partsChanged = Signal(); closeNow = Signal()

    def __init__(self, app):
        super().__init__(app); self.app, self.p, self.state, self.st, self.ring, self.window = app, None, "", {}, None, None
        self.older = []
        self.started, self.parts, self.files, self.frame, self.held, self.was_live, self.leave, self.hold = 0.0, [], set(), -1, None, False, False, False
        self.poll = QTimer(self); self.poll.setInterval(400); self.poll.timeout.connect(self._poll)
        self.tick = QTimer(self); self.tick.setSingleShot(True); self.tick.setTimerType(Qt.TimerType.PreciseTimer); self.tick.timeout.connect(self._tick)

    @property
    def dir(self): return self.app.dir

    def spec(self): return self.app.project.get("render") or {}

    def stretch(self):
        """[first, end) of the video that this render is of"""
        s, n = self.spec(), self.app.info["frames"]; a = s.get("start", 0); return a, min(n, a + s["frames"]) if s.get("frames") else n

    def _shelve(self):
        """a new render begins: the finished one can still be watched, but fixes go into the new one only"""
        s = self.spec(); L = self.app.project.setdefault("older", [])
        if s.get("finished") and Path(s["out"]).exists(): L[:] = [x for x in L if x["out"] != s["out"]] + [s]

    def _unshelve(self, lo, hi):
        """the new render was given up: the one before is back, unless the new one was of the same frames (its fixes were reset)"""
        L = self.app.project.get("older", [])
        if L and Path(L[-1]["out"]).exists():
            a = L[-1].get("start", 0); b = a + L[-1]["frames"] if L[-1].get("frames") else self.app.info["frames"]
            if a >= hi or b <= lo: self.app.project["render"] = L.pop()

    def busy(self): return self.state in ACTIVE

    # ============================================================ start, pause, go on, give up
    @Slot()
    def start(self):
        a = self.app
        if self.state in ACTIVE + ("paused",) or not a.canPreview or a.job or a.fixer.state or a.fixer.p: return
        if a.project.get("review"): a.notice("engine", "Keep or undo the last change to the video first."); return
        if a.index.pts is None: a.notice("engine", "Still reading the file. Try again in a moment."); return
        src = Path(a.path); f = src.with_name(src.stem + "_upscaled" + a.part_name() + ".mp4"); stem, k = f.stem, 2
        while f.exists(): f = f.with_name(f"{stem} ({k}).mp4"); k += 1
        out = a.save_dialog(self.window, f)
        if out: self.begin(out)

    def begin(self, out):
        a = self.app; out = Path(out)
        if out.suffix.lower() != ".mp4": out = out.with_name(out.name + ".mp4")
        if out.resolve() == Path(a.path).resolve() or out.exists(): a.notice("engine", "That file already exists. Choose another name."); return
        from app import PREVIEW_KEYS; st = {k: a.value(k) for k in ("output", *PREVIEW_KEYS, "format", "crf")}
        need = a.file_gb()
        same = os.path.splitdrive(self.dir)[0].lower() == os.path.splitdrive(out.resolve())[0].lower()      # the parts, then the finished video next to them
        if MAC: same = PM.volume(self.dir) == PM.volume(out.parent)
        for d, n in [(self.dir, need * (2 if same else 1))] + ([] if same else [(out.parent, need)]):
            try: free = PM.free_gb(d) if MAC else shutil.disk_usage(d).free / 2 ** 30
            except OSError: a.notice("engine", "The video can't be saved there. Choose another folder."); return
            if free < n:
                a.notice("engine", f"Not enough space on {PM.volume(d) if MAC else os.path.splitdrive(str(Path(d).resolve()))[0]} (needs up to {n:.0f} GB, {free:.0f} GB free).")
                return
        e = a.value("ai_size"); real = any(m.get("full") and [m["w"], m["h"]] == e for m in a.learned())
        lo, hi = a.part(); part = dict(start=lo, frames=hi - lo) if hi - lo < a.info["frames"] else {}
        self._shelve(); sec = (hi - lo) * a.speed(e, a.skips())[0] / 1000
        ahead = round(min(.25, max(.02, 60 / (60 + sec))), 3)                  # the bar's share for what comes before the first frame (about a minute)
        a.project["render"] = dict(part, ahead=ahead, id=f"{int(time.time())}", file=a.src, out=str(out), size=e, source=list(a.source()),
                                   settings=st, tested=real, label="Full render, " + a._label(e), asked=a._signature())
        (self.dir / "render_status.json").unlink(missing_ok=True); a.fixer.begin_render(a._signature(), lo, hi); a.save(); self.resume()

    @Slot()
    def resume(self):
        a = self.app
        if self.busy() or a.job or a.fixer.state: return
        a.dismiss("engine"); a.fixer.take_previews(self.spec()["asked"], *self.stretch(), True); a.player.pause()
        self.state, self.st = "waiting", {}; self.poll.start(); self._poll(); a.settingsChanged.emit()

    def _launch(self):
        a = self.app
        if a.engine: a.unload()
        if a.old_engine and a.old_engine.p.poll() is None:
            if time.time() - a.unloaded > 20: a.old_engine.close(now=True)
            return
        s = dict(self.spec(), live="" if not self.dir else "Local\\upscaler_live_" + lock_name(self.dir)[-16:],
                 memory_gb=S.hard_cap(a.gpu["name"], a.gpu["total"], a.limit()), learned=a.learned(),
                 fixes=a.fixer.for_render(self.spec()["settings"]["output"], *self.stretch()))
        from app import Process, write_json
        f = Path(s["file"])                                                  # a source made in the project folder (deinterlaced, gaps filled)
        if not f.exists() and self.dir.name in f.parts:                      # of a folder moved since: the same file in its new place
            s["file"] = a.project["render"]["file"] = str(self.dir.joinpath(*f.parts[len(f.parts) - f.parts[::-1].index(self.dir.name):]))
        write_json(self.dir / "render.json", s)
        for f in ("render_stop", "render_status.json"): (self.dir / f).unlink(missing_ok=True)
        self._sleep_file()
        self.p = Process([ROOT / "gui" / "full.py", a.data, self.dir], self.dir / "render.log"); self.started = time.time(); self.state = "running"

    @Slot()
    def pause(self):
        if self.state == "waiting": self.state = "paused"
        elif self.state == "running": (self.dir / "render_stop").write_text(""); self.state = "pausing"; self.asked = time.time()
        self._live_off(); self.changed.emit(); self.liveChanged.emit()

    @Slot()
    def discard(self):
        """give up a paused render: its finished parts are deleted"""
        if self.state != "paused": return
        w = self.st.get("work") or self._work() or self.spec().get("work", "")
        self._sweep(w, "*")
        for f in ("render_status.json", "render.json"): (self.dir / f).unlink(missing_ok=True)
        self.app.fixer.given_up(); lo, hi = self.stretch(); self.app.project.pop("render", None); self._unshelve(lo, hi); self.state, self.st = "", {}
        self._look(True); self.app.save(); self.changed.emit(); self.app.settingsChanged.emit()

    @Slot()
    def seen(self):
        """the 'finished' line is dismissed"""
        if self.state == "done": self.spec()["seen"] = True; self.state = ""; self.app.save(); self.changed.emit()

    @Slot()
    def showFile(self):
        import subprocess
        f = Path(self.spec()["out"])
        if MAC and f.exists(): PM.show_file(f)
        elif f.exists(): subprocess.Popen(f'explorer /select,"{f}"')
        else: self.state = ""; self._look(True); self.changed.emit(); self.app.notice("engine", f"{f.name} is no longer in {f.parent}.")

    @Slot(str)
    def closing(self, how):
        """answer to 'a render is running': keep it going without the window, or pause first"""
        if how == "keep" and self.p: self.p.group.release(); self.p = None; self._live_off(); self.state = ""; self.closeNow.emit()
        elif how == "keep": self._live_off(); self.state = ""; self.closeNow.emit()      # it was running on its own before
        else: self.leave = True; self.pause(); self._left()

    def _sweep(self, work, what, tries=20):
        """delete files of a render that ended; the player may have one open, so it lets go of them first"""
        if not work or not work.startswith("hy_") or self.dir is None or self.busy(): return
        d, left = self.dir / work, 0; self.app.player.right.dec.let_go(d)
        for f in [f for f in d.rglob(what) if f.is_file()]:
            try: f.unlink()
            except OSError: left += 1
        if what == "*" and not left: shutil.rmtree(d, ignore_errors=True)
        here = self.dir
        if left and tries: QTimer.singleShot(500, lambda: self.dir == here and self._sweep(work, what, tries - 1))

    def _left(self):
        if self.leave and not self.busy(): self.leave = False; self.closeNow.emit()

    # ============================================================ following it
    def _work(self):
        s = self._read(); return s.get("work", "")

    def _read(self):
        try: return json.loads((self.dir / "render_status.json").read_text(encoding="utf8"))
        except (OSError, ValueError, TypeError): return {}

    def opened(self):
        """a video was opened: is there a render of it, finished, broken off or still going?"""
        self.state, self.st, self.p = "", {}, None; s = self.spec()
        if s:
            self.st = self._read()
            if alive(self.dir): self.state = "running"; self.started = time.time(); self.poll.start()
            elif self.st.get("state") == "done" or s.get("finished"): self._finished(False)
            else: self.state = "paused"
        self._look(True); self.changed.emit(); self.liveChanged.emit()

    def closed(self):
        self.poll.stop(); self._live_off()
        if self.ring: self.ring.close(); self.ring = None
        if self.p:
            self.p.close(now=True); self.p = None
            if MAC: self._forget(True)
        self.older = []; self.state, self.parts, self.files = "", [], set(); self.changed.emit()

    def _finished(self, fresh):
        # (later its name is the fix tool's business)
        s = self.spec(); new = not s.get("finished"); s["finished"] = self.st.get("finished") or s.get("finished")
        s["out"] = new and self.st.get("out") or s["out"]; s["preset"] = self.st.get("preset", "slow")
        s["work"] = self.st.get("work") or s.get("work")
        self.state = "" if s.get("seen") or not Path(s["out"]).exists() else "done"      # (moved or deleted since: nothing to show)
        self._look(True)                                                     # first: the parts are being deleted right now
        if new: self.app.fixer.rendered(self.st.get("fixes", []))
        if fresh and self.st.get("audio") == "none" and self.app.info["audio"]:
            self.app.notice("sound", "The sound has an unknown format, so the finished video is silent.")
        if fresh or new: self.app.save()
        if Path(s["out"]).exists(): self._sweep(s["work"], "c_*.mp4"); self._sweep(s["work"], "dense_*")

    def _poll(self):
        a = self.app
        if self.state == "waiting":
            if a.scan_failed: self.state = "paused"; a.notice("engine", "This video can't be rendered: part of it couldn't be read.")
            elif a.scanned: self._launch()
        elif self.state in ("running", "pausing"):
            self.st = self._read() or self.st; gone = self.p.p.poll() is not None if self.p else not alive(self.dir)
            self._learn()
            if self.st.get("work"): self.spec()["work"] = self.st["work"]
            if gone:
                self.st = self._read() or self.st; e = self.st.get("state"); was = self.state; self.p = None; self._live_off()
                if e == "done": self._finished(True)
                else:
                    self.state = "paused"
                    if e == "failed": a.notice("engine", self.st.get("text") or "The render stopped.")
                    elif e != "paused" and was != "pausing": a.notice("engine", "The render stopped. Resume to continue.")
                a.settingsChanged.emit()
            elif self.state == "pausing" and time.time() - self.asked > 40 and self.p: self.p.close(now=True)
            for k, t in dict(no_span="The SPAN model is missing, so small faces are only enlarged.", no_pose="The model that finds hidden faces is missing, so some small faces may be missed.", no_neural=NO_NEURAL).items():
                if k in self.st.get("notes", ()) and k not in (L := self.spec().setdefault("notes", [])): L.append(k); a.notice(k, t)
        self._look(self.hold != (self.st.get("stage") == "fixing" and self.busy())); self._want()
        if not self.busy(): self.poll.stop()
        if self.showing() != self.was_live: self.was_live = self.showing(); self.liveChanged.emit()
        self.changed.emit(); self._left()

    def _learn(self):
        m = self.st.get("measured")
        if not m or m == getattr(self, "_m", None): return
        self._m = m; L = self.app.learned_all.setdefault(m["gpu"], []); L[:] = [x for x in L if x.get("run") != m["run"]][-199:]
        L.append(S.record(m, run=m["run"], src=m["src"], full=True, frames=m["frames"], ms_per_frame=m["ms_per_frame"])); self.app.keep_learned()

    def _look(self, force=False):
        """finished parts and face lists that are new in the render's folder"""
        s = self.spec(); w = s.get("work") or self.st.get("work") if s else None; names = set()
        if w and self.dir and (self.dir / w).exists():
            names = {f.name for f in (self.dir / w).iterdir() if f.name.startswith(("c_", "tilted_", "risky_")) and not f.name.endswith(".tmp")}
        if names == self.files and not force: return
        old = self.app.project.get("review") if s else None
        self.files = names; done = s.get("finished") and Path(s["out"]).exists()
        self.parts = [dict(file=s["out"], first=self.stretch()[0], lo=self.stretch()[0], hi=self.stretch()[1])] if done else [
            dict(file=str(self.dir / w / n), first=int(n[2:10]), lo=int(n[2:10]), hi=int(n[11:19])) for n in sorted(names) if n.startswith("c_")]
        self.hold = self.st.get("stage") == "fixing" and self.busy()             # finished parts are being replaced: none may be open
        if self.app.fixer.swapping or self.hold: self.parts = []
        if self.hold: self.app.player.right.cache.clear(); self.app.player.right.dec.let_go(self.dir / w)
        f = self.app.info["fps"]
        for p in self.parts: p.update(fps=[f.numerator, f.denominator], label=s["label"] if not old else "With the new fixes", asked=s["asked"])
        if old and self.parts and done and Path(old["old"]).exists(): self.parts.insert(0, dict(self.parts[0], file=old["old"], label="Earlier video"))
        self.older = []
        for o in self.app.project.get("older", []):
            if Path(o["out"]).exists():
                lo = o.get("start", 0)
                self.older.append(dict(file=o["out"], first=lo, lo=lo, hi=lo + o["frames"] if o.get("frames") else self.app.info["frames"],
                                       fps=[f.numerator, f.denominator], label=o["label"], asked=o["asked"]))
        self.partsChanged.emit()

    def found(self):
        """face lists of the finished checks: [(a, b, tilted ranges, missed frames)]"""
        s = self.spec(); w = s.get("work") or self.st.get("work") if s else None; out = []
        for n in self.files:
            if n.startswith("tilted_") and w:
                try:
                    a, b = map(int, n[7:-5].split("_")); T = json.loads((self.dir / w / n).read_text()); r = self.dir / w / f"risky_{a}_{b}.json"
                    out.append((a, b, [(t[0], t[1]) for t in T], [x[0] for x in json.loads(r.read_text())] if r.exists() else []))
                except (OSError, ValueError): pass
        return out

    # ============================================================ live pictures
    def showing(self): return self.state == "running" and self.app.prefs.get("live", True)

    def _visible(self):
        w = self.window; return bool(w and w.isExposed() and w.visibility() not in (QWindow.Visibility.Hidden, QWindow.Visibility.Minimized))

    def _want(self):
        on = self.showing() and self._visible()
        if on and self.ring is None: self.ring = live.Ring("Local\\upscaler_live_" + lock_name(self.dir)[-16:])
        if self.ring: self.ring.want(on, *self.app.player.right.size)
        if on and not self.tick.isActive(): self.ring.skip(); self.app.player.follow_start(); self.tick.start(30)

    def _live_off(self):
        self.tick.stop(); self.held = None; self.frame = -1
        if self.ring: self.ring.want(False)
        if MAC: self._forget()
        self.app.player.follow_stop()

    def _forget(self, ended=False):
        """Mac: the pictures' memory stays until somebody says it can go"""
        if self.ring: self.ring.close(); self.ring = None
        if self.dir and (ended or not alive(self.dir)): PM.forget_memory("Local\\upscaler_live_" + lock_name(self.dir)[-16:])

    def _tick(self):
        if not self.showing() or not self._visible():
            if self.ring: self.ring.want(False)
            self.held = None; return
        if self.held is None and (x := self.ring.take()):
            f, w, h, d = x; im = QImage(d, w, h, w * 4, QImage.Format.Format_RGBA8888_Premultiplied).copy(); self.held = (f, im, time.time())
        wait = self.ring.waiting(); fps = self.st.get("fps") or 12.0
        if self.held and (self.app.player.follow(self.held[0], self.held[1]) or time.time() - self.held[2] > 1.0):
            if self.frame < 0: self.frame = self.held[0]; self.liveChanged.emit()
            # the model gives 8 frames at a time: spread them evenly
            self.frame = self.held[0]; self.held = None; self.tick.start(int(1000 / max(5.0, fps * (1 + .12 * (wait - 5))))); return
        self.tick.start(8 if self.held else 25)

    @Slot(bool)
    def setAwake(self, on):
        """keep the PC awake while rendering (the render itself does it: it may go on after the window closes)"""
        self.app.prefs["awake"] = bool(on); self.app.save(); self._sleep_file(); self.changed.emit()

    def _sleep_file(self):
        if not self.dir: return
        f = self.dir / "render_sleep"
        try:
            if self.app.prefs.get("awake", True): f.unlink(missing_ok=True)
            else: f.write_text("")
        except OSError: pass

    @Slot(bool)
    def setLive(self, on):
        self.app.prefs["live"] = bool(on); self.app.save()
        if not on: self._live_off(); self.app.player.refresh()
        self._want(); self.changed.emit(); self.liveChanged.emit()

    # ============================================================ for the window
    STAGES = dict(starting="Loading model...", scanning="Getting ready...", heads="Looking for missed faces...",
                  faces="Looking for faces...", fixing="Applying fixes...", joining="Putting the video together...",
                  catching_up="Picking up where it stopped...")

    def _info(self):
        a, s, st = self.app, self.state, self.st
        if not s or not a.info: return dict(state="", percent=0, part=0.0, left="", speed="", text="", liveOn=a.prefs.get("live", True))
        lo, hi = self.stretch(); total = st.get("total") or hi - lo; have = sum(p["hi"] - p["lo"] for p in self.parts)
        done = max(have, st.get("done", 0)) if st and s != "paused" else have
        ahead = self.spec().get("ahead", 0); part = ahead * (1 if done else st.get("prep", 0)) + (1 - ahead) * min(1, done / max(1, total))
        stage, fps, text, left = st.get("stage"), st.get("fps") or 0, "", ""
        if s == "waiting": text = a.scan_text() or "Getting ready..."
        elif s == "pausing": text = "Pausing..."
        elif s == "paused": left = "Paused"
        elif s == "done": text = f"Finished: {Path(self.spec()['out']).name}"
        elif stage == "upscaling":
            opt = st.get("opt")
            text = f"Optimizing for this hardware... {opt[0] / opt[1]:.0%}" if opt else "" if fps or self.spec().get("tested") else "Testing this size..."
            if fps: left = S.time_text(max(0, total - done - st.get("waiting", 0)) / fps, st.get("fresh", 0) < 500) + " left"
            elif not text:
                left = S.time_text((total - done) * a.speed(self.spec()["size"], self.spec()["settings"].get("skip") == "on")[0] / 1000,
                                   False) + " left (est.)"
        else:
            text = self.STAGES.get(stage, "Getting ready...") + (f" {st.get('joined', 0) / total:.0%}" if stage == "joining"
                                                                 else f" {st['heads']:.0%}" if stage == "heads" and st.get("heads") else "")
        return dict(state=s, percent=int(part * 100), part=float(part), left=left,
                    speed=f"{fps:.0f} fps" if fps and s == "running" and stage == "upscaling" else "", text=text,
                    liveOn=a.prefs.get("live", True))

    info = Property("QVariantMap", _info, notify=changed)
    locked = Property(bool, lambda s: s.state in ACTIVE + ("paused",), notify=changed)
    live = Property(bool, lambda s: s.showing(), notify=liveChanged)
    awake = Property(bool, lambda s: s.app.prefs.get("awake", True), notify=changed)
    livePicture = Property(bool, lambda s: s.frame >= 0, notify=liveChanged)
