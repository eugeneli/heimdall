"""The fix tool, window side: a box drawn on the picture, followed through the shot by gui/follow.py; every version of it made by the
engine; the approved one saved with the project, used by the full render or spliced into the finished file by gui/fixes.py."""
import glob, json, os, shutil, time
from pathlib import Path

from PySide6.QtCore import Property, QObject, Qt, QTimer, Signal, Slot

import fixes as X, media
from live import read_json
from player import Side

ROOT = Path(__file__).resolve().parents[1]
NAMES = dict(original="Original", current="Current", upright="Tilted face fix", span="SPAN", bicubic="Bicubic", preview="Preview")
TIPS = dict(upright="The same model as Current, but it sees the tilted face upright.")
fixed = lambda v: "Fixed: " + NAMES[v].removesuffix(" fix")
LENGTHS = [(1, "1 s"), (5, "5 s"), (15, "15 s"), (60, "Shot")]          # a whole shot: at most a minute
LEAST = 12                                          # frames


class Loop(QObject):
    """plays the clips of a comparison in sync, over and over"""
    changed = Signal(); moved = Signal()

    def __init__(self):
        super().__init__(); self.sides, self.clips, self.n, self.fps, self.f, self.on, self.t0, self.begun, self.big, self.pick = [], [], 0, 25.0, 0, False, 0.0, False, None, 0
        self.timer = QTimer(self); self.timer.setTimerType(Qt.TimerType.PreciseTimer); self.timer.setSingleShot(True); self.timer.timeout.connect(self._tick)

    def open(self, files, n, fps):
        self.close(); self.n, self.fps, self.f = n, float(fps), 0
        for p in files:
            i = media.probe(p); c = media.Clip(p, media.Index(i["t0"], i["tb"], fps, n)); s = Side(self._ready, lambda t: None)
            s.clip_at = lambda f, c=c: (c, 0, n - 1); self.sides.append(s); self.clips.append(c)

    def close(self):
        self.on = False; self.timer.stop()
        for s in self.sides: s.dec.close(); s.pane = None
        self.sides, self.clips, self.big, self.pick = [], [], None, 0

    def attach(self, k, pane):
        if k >= len(self.sides): return
        if k < 0: self.big = pane
        else: self.sides[k].pane = pane
        pane.widthChanged.connect(self._fit); pane.heightChanged.connect(self._fit); self._fit()

    def choose(self, k):
        """clip k is the one that is also shown large"""
        self.pick = k; im = self.sides[k].get(self.f) if k < len(self.sides) else None
        if self.big and im is not None: self.big.show(im)

    def _fit(self):
        new = False
        for s in self.sides:
            p = s.pane
            if p is None or p.width() < 8 or p.height() < 8 or p.window() is None: continue
            if self.big and self.big.width() > p.width(): p = self.big                 # any of them may be shown large at once
            r = p.window().devicePixelRatio(); z = (round(p.width() * r / 2) * 2, round(p.height() * r / 2) * 2)
            if s.size != z: s.size = z; s.cache.clear(); new = True
        if new: self._from(self.f)

    def _from(self, f):
        self.f = f; self.begun = False
        for s, c in zip(self.sides, self.clips):
            if s.size[0] <= 2: continue
            if self.on: s.dec.play(c, f, s.size, self.n - 1)
            else: s.dec.seek(c, f, s.size)
        self.timer.start(5)

    def _show(self, f):
        P = [s.get(f) for s in self.sides]
        if any(p is None or s.pane is None for p, s in zip(P, self.sides)): return False
        for p, s in zip(P, self.sides): s.pane.show(p)
        if self.big and self.pick < len(P): self.big.show(P[self.pick])
        self.f = f; self.moved.emit(); return True

    def _ready(self):
        if not self.on or not self.begun: self.timer.start(1)

    def _tick(self):
        if not self.sides: return
        if not self.on:
            for s in self.sides: s.collect()
            self._show(self.f); return
        pos = self.f if not self.begun else (time.perf_counter() - self.t0) * self.fps; f = int(pos)
        if f >= self.n: self._from(0); return
        for s in self.sides: s.collect(f + 1)
        if self._show(f):
            if not self.begun: self.begun = True; self.t0 = time.perf_counter() - f / self.fps
            self.f = f; self.timer.start(max(1, int((f + 1 - pos) / self.fps * 1000) + 1)); return
        if self.begun and pos - f > .9: self.t0 += .5 / self.fps                  # slower than it should be: all of them wait
        self.timer.start(4)

    @Slot()
    def toggle(self):
        self.on = not self.on; self._from(self.f); self.changed.emit()

    @Slot(int)
    def step(self, d):
        """one frame on or back, on all of them; stops the playback. Goes round at the ends like the playback does"""
        if not self.sides or self.n < 1: return
        was = self.on; self.on = False; self._from((self.f + d) % self.n); self.moved.emit()
        if was: self.changed.emit()

    playing = Property(bool, lambda s: s.on, notify=changed)
    frame = Property(int, lambda s: s.f, notify=moved)
    count = Property(int, lambda s: s.n, notify=moved)


class Fixer(QObject):
    changed = Signal(); boxChanged = Signal(); listChanged = Signal(); hereChanged = Signal(); stripChanged = Signal()

    def __init__(self, app):
        super().__init__(app); self.app, self.loop = app, Loop(); self.state, self.helper, self.p, self.clicks, self.swapping = "", None, None, 0, False
        self._clear(); self.lo, self.hi, self.len_ = 0, 0, 1
        self.made, self.picked, self.part = {}, 0, 0.0
        self.look = QTimer(self); self.look.setSingleShot(True); self.look.setInterval(350); self.look.timeout.connect(self._faces)
        self.listChanged.connect(self.hereChanged); self.was = None; app.player.frameChanged.connect(self._moved)
        app.previewsChanged.connect(self.stripChanged); app.previewsChanged.connect(self.hereChanged); app.render.changed.connect(self.stripChanged)

    @property
    def fixes(self): return self.app.project.setdefault("fixes", [])

    @property
    def kept(self):
        """comparisons where today's picture won, or that were taken back: not fixes, but their versions are there to look at again"""
        return self.app.project.setdefault("compared", [])

    def _keep(self, m):
        for x in [x for x in self.kept if m["lo"] <= x["lo"] and x["hi"] <= m["hi"]]: self.kept.remove(x); self._drop(x["id"])
        self.kept.append(dict({k: m[k] for k in ("id", "lo", "hi", "versions", "aspect", "already", "asked")},
                              out=list(m["asked"]["output"]), version="current", applied=False, undo=False))
        self.app.save()

    def folder(self, id): return self.app.dir / "fixes" / id

    def goes_in(self, x):
        """the folder with what a video gets of a fix: its box, or the whole picture"""
        return self.folder(x["id"]) / "whole" if x.get("whole") else self.folder(x["id"])

    def off(self, x):
        """switched off in the player: it shows the video without this fix. One that is in a paused or running render shows as part of it"""
        a = self.app; p = next((p for p in a.project["previews"] if p.get("fix") == x["id"]), None)
        if p is None or x["applied"] or x["undo"] or a.live(p): return False
        return not (x.get("inside", True) and (a.render.busy() or a.render.state == "paused"))

    def out(self):
        """size of the finished video the fixes go into"""
        s = self._render(); return (s["settings"]["output"] if s else None) or self.app.value("output")

    def _render(self):
        """the render the fixes are for: one that is paused, or the finished video while it exists"""
        s = self.app.render.spec(); return s if s and (not s.get("finished") or Path(s["out"]).exists()) else {}

    # ============================================================ drawing
    @Slot()
    def start(self):
        a = self.app
        if self.state or a.job or a.render.busy() or self.p or not a.canPreview: return
        if a.index.pts is None or (a.cuts is None and not a.scan_failed): a.notice("engine", "Still looking for scene changes. Try again in a moment."); return
        if a.project.get("review"): a.notice("engine", "Keep or undo the last change to the video first."); return
        a.dismiss("engine"); a.player.pause(); self.state = "draw"; self.len_ = 1; self._clear(); self._ask()
        self._range(a.player.target); self.look.start(); self.changed.emit(); self.boxChanged.emit()

    def _ask(self, **m):
        """a question for the box follower, which is started if it isn't there"""
        from app import Process
        a = self.app
        if self.helper is None:
            self.helper = Process([ROOT / "gui" / "follow.py", a.src, a.dir / "index.npy"], a.dir / "follow.log")
            self.helper.message.connect(self._heard)
        if m: self.helper.send(**m)

    def _clear(self):
        self.keys, self.path, self.faces, self.lost, self.whole_, self.waiting, self.last_faces = {}, None, [], None, False, False, -1

    @Slot()
    def cancel(self):
        if self.state == "make": self.app.cancel(); return
        if self.state == "pick" and not self.made.get("again"): self._keep(self.made)
        self._end(); self.listChanged.emit()

    def _end(self):
        self.loop.close(); self.state = ""; self._clear(); self.look.stop(); self.made = {}
        if self.helper: self.helper.close(now=True); self.helper = None
        self.changed.emit(); self.boxChanged.emit(); self.stripChanged.emit()

    def closed(self):
        """the video is closed"""
        if self.state == "pick" and not self.made.get("again"): self._keep(self.made)
        if self.state: self._end()
        if self.p: self.stopApply()
        self.swapping = False; self.listChanged.emit()

    def _shot(self, f):
        E = [0] + [c for c in self.app.cuts or [] if 0 < c < self.app.info["frames"]] + [self.app.info["frames"]]
        return max(x for x in E if x <= f), min(x for x in E if x > f)

    def _range(self, f):
        a, b = self._shot(f); n = round(LENGTHS[self.len_][0] * float(self.app.info["fps"]))
        if self.len_ == len(LENGTHS) - 1:
            self.lo, self.hi = (a, b) if b - a <= n else (max(a, min(f - n // 2, b - n)), min(b, max(a, min(f - n // 2, b - n)) + n))
        else: self.lo, self.hi = f, min(b, f + n)
        if self.hi - self.lo < LEAST: self.lo = max(a, self.hi - LEAST); self.hi = min(b, max(self.hi, self.lo + LEAST))

    def _here(self): f = self.app.player.target; return f if self.lo <= f < self.hi else None

    def _moved(self):
        x = self._seen()
        if x is not self.was: self.was = x; self.hereChanged.emit()
        if self.state == "draw":
            self.boxChanged.emit()
            if not self.keys and not self.whole_: self.look.start()

    def _faces(self):
        f = self.app.player.target
        if self.state == "draw" and not self.keys and not self.whole_ and f != self.last_faces:
            self.faces = []; self.boxChanged.emit(); self.last_faces = f; self._ask(cmd="faces", id=f, frame=f)

    def _scale(self): i = self.app.info; return i["raw_w"], i["raw_h"]

    @Slot(float, float, float, float)
    def setBox(self, x, y, w, h):
        """the box on the frame on screen: left, top, width, height as shares of the picture"""
        if self.state != "draw": return
        W, H = self._scale(); f = self.app.player.target; x, y, w, h = x * W, y * H, max(w * W, 12), max(h * H, 12)
        if self.whole_ or self._here() is None: self.keys, self.path = {}, None; self.whole_ = False; self._range(f)
        self.keys[f] = [x + w / 2, y + h / 2, w, h]
        self.path = self.path if self.path is not None else [self.keys[f]] * (self.hi - self.lo); self.path[f - self.lo] = self.keys[f]
        self._follow()

    @Slot(int)
    def pickFace(self, k):
        if k < len(self.faces): W, H = self._scale(); x, y, s = self.faces[k]; self.setBox((x - .65 * s) / W, (y - .75 * s) / H, 1.3 * s / W, 1.5 * s / H)

    @Slot()
    def wholePicture(self):
        if self.state != "draw": return
        if self._here() is None: self._range(self.app.player.target)
        self.clicks += 1; self.keys, self.path, self.lost, self.whole_, self.waiting = {}, None, None, True, False; self.changed.emit(); self.boxChanged.emit()

    @Slot(int)
    def setLength(self, k): self.len_ = k; self._trim(*self._new_range())

    def _new_range(self):
        """(first, end) with the length chosen now, without changing anything"""
        was = self.lo, self.hi; self._range(self.app.player.target if not self.keys else min(self.keys)); r = self.lo, self.hi; self.lo, self.hi = was; return r

    def _trim(self, lo, hi):
        """another range: boxes outside it are replaced by where the box was at its edge"""
        K = {}
        for f, b in self.keys.items():
            g = min(max(f, lo), hi - 1)
            if g == f: K[f] = b
            elif g not in self.keys and self.path and self.lo <= g < self.hi: K.setdefault(g, self.path[g - self.lo])
        if self.keys and not K: self.path = None; self.app.notice("engine", "Draw the box again in this range.")
        self.path = [self.path[min(max(f, self.lo), self.hi - 1) - self.lo] for f in range(lo, hi)] if self.path and K else None
        self.lo, self.hi, self.keys = lo, hi, K
        if K: self._follow()
        else: self.changed.emit(); self.boxChanged.emit()

    def _follow(self):
        self.clicks += 1; self.waiting = True; self.lost = None
        self._ask(cmd="follow", id=self.clicks, lo=self.lo, hi=self.hi, keys=self.keys); self.changed.emit(); self.boxChanged.emit()

    def _heard(self, p, m):
        if p is not self.helper: return
        e = m["event"]
        if e == "ended":
            self.helper = None
            if self.state != "draw": return
        if e == "faces" and m["frame"] == self.app.player.target: self.faces = m["faces"]
        elif e == "path" and m["id"] == self.clicks: self.path, self.lost, self.waiting = m["path"], m["lost"], False
        elif e in ("failed", "ended"):
            if e == "ended": self._end()
            if e == "ended" or m.get("cmd") == "follow":
                self.waiting = False; self.path = None; self.keys = {}
                self.app.notice("engine", f"The box couldn't be followed. Details are in {self.app.dir / 'follow.log'}.")
        self.changed.emit(); self.boxChanged.emit()

    def _box(self):
        f = self._here(); none = dict(ok=False, x=0.0, y=0.0, w=0.0, h=0.0)
        if self.state not in ("draw", "make") or f is None: return none
        if self.whole_: return dict(ok=True, x=0.0, y=0.0, w=1.0, h=1.0)
        if not self.path: return none
        W, H = self._scale(); x, y, w, h = self.path[f - self.lo]; return dict(ok=True, x=(x - w / 2) / W, y=(y - h / 2) / H, w=w / W, h=h / H)

    box = Property("QVariantMap", _box, notify=boxChanged)
    faceList = Property("QVariantList", lambda s: [dict(x=(x - .65 * z) / s._scale()[0], y=(y - .75 * z) / s._scale()[1],
                                                        w=1.3 * z / s._scale()[0], h=1.5 * z / s._scale()[1]) for x, y, z in s.faces]
                        if s.state == "draw" and not s.keys and not s.whole_ else [], notify=boxChanged)

    # ============================================================ making the versions
    def _on_screen(self):
        """the preview, or the part of the render, that is shown in this range"""
        a = self.app; p = a._shown(min(max(a.player.target, self.lo), self.hi - 1)); return None if p in a.render.older else p

    def _asked(self):
        """the settings the fixed video has: those of the preview on screen, else those of a paused render of these frames (its size stays, whatever the memory limit is now), else today's"""
        p = self._on_screen()
        if p and self.app.own(p): return p["asked"]
        r = self.app.render; s = r.spec(); lo, hi = r.stretch() if s else (0, 0)
        return s["asked"] if s and not s.get("finished") and lo <= self.lo and self.hi <= hi else self.app._signature()

    def _base(self):
        """the file that shows this stretch as it is now: what is on screen, the finished video, a finished part, a preview with the same settings"""
        a, r = self.app, self.app.render; p = self._on_screen()
        if p and p["lo"] <= self.lo and p["hi"] >= self.hi: return p
        done = self._render().get("finished") and r.parts and not (p and a.own(p)); now = None if done else self._asked()
        L = r.parts if done else [p for p in a.project["previews"] if p["asked"] == now] + r.parts
        return next((p for p in reversed(L) if p["lo"] <= self.lo and p["hi"] >= self.hi and list(p["asked"]["output"]) == list(self.out())), None)

    @Slot()
    def make(self):
        a = self.app
        if self.state != "draw" or self.waiting or not (self.whole_ or self.path) or a.job: return
        self.state = "make"; a.player.pause(); self.changed.emit(); b = self._base()
        if b: self._send(b)
        else: a._preview(self.lo, self.hi - self.lo, self._shown, self._asked())

    def _shown(self, ok):
        """the preview this fix needs is ready, or not"""
        b = self._base() if ok else None
        if b is None: self.state = "draw"; self.changed.emit(); self.boxChanged.emit(); return
        self._send(b)

    def _send(self, b, remake=None):
        from app import PREVIEW_KEYS
        a = self.app; i = a.info; n = a.project["fix_count"] = a.project.get("fix_count", 0) + 1; id = f"fix_{n:04d}"; W, H = self._scale()
        r = [i["w"] / W, i["h"] / H] * 2
        if self.whole_: P = [[i["w"] / 2, i["h"] / 2, i["w"], i["h"]]] * (self.hi - self.lo)
        else: P = [[v * k for v, k in zip(p, r)] for p in self.path]
        E = [0] + [c for c in a.cuts or []] + [i["frames"]]
        s = self._render().get("settings"); st = {k: b["asked"].get(k, (s or {}).get(k, a.value(k))) for k in PREVIEW_KEYS}; st["output"] = b["asked"]["output"]
        self.made = dict(id=id, base=b, lo=self.lo, hi=self.hi, asked=b["asked"], remake=remake); f = Path(b["file"]); f = f if f.is_absolute() else a.dir / f
        job = dict(cmd="fix", file=a.src, index=str(a.dir / "index.npy"), total=i["frames"], lo=self.lo, hi=self.hi, path=P, whole=self.whole_,
                   edges=[x for x in E if x in (self.lo, self.hi)], base=dict(file=str(f), first=b["first"]),
                   size=b["size"] if "size" in b else b["asked"]["size"], output=st["output"], settings=st, work=str(a.dir / "work"),
                   out=str(self.folder(id)))
        a._engine_job(job, b["asked"]["size"], self._ready)

    def _ready(self, ok, m=None):
        if self.made.get("remake"): self._remade(ok, m); return
        if not ok:
            if self.made: self._drop(self.made["id"])
            self.made = {}; self.state = "draw"; self.changed.emit(); self.boxChanged.emit(); return
        d = self.folder(self.made["id"])
        self.made.update(versions=m["versions"], already=m["upright_already"], aspect=m["size"][0] / m["size"][1])
        self.loop.open([d / f"view_{v}.mp4" for v in ["original"] + m["versions"]], self.hi - self.lo, self.app.info["fps"])
        self.picked = m["versions"].index("upright") if "upright" in m["versions"] else 0; self.state = "pick"; self.changed.emit()
        self.boxChanged.emit(); self.loop.toggle()

    # ============================================================ picking one
    @Slot(int, QObject)
    def attach(self, k, pane):
        """slot 0 is the original, then the versions; -1 shows the chosen one large"""
        self.loop.attach(k if k < 0 else k - self._lead(), pane); self._large()

    def _lead(self): return 0 if self.made.get("original", True) else 1

    def _large(self): self.loop.choose(self.picked + 1 - self._lead())

    @Slot(int)
    def choose(self, k):
        if self.state == "pick" and 0 <= k < len(self.made["versions"]): self.picked = k; self._large(); self.changed.emit()

    @Slot()
    def use(self):
        if self.state != "pick": return
        m = self.made; v = m["versions"][self.picked]; id = m["id"]; self.loop.close()
        if m.get("again"): self._again(m["again"], v); return
        if v == "current": self._keep(m); self._end(); self.listChanged.emit(); return
        self._take(dict(id=id, lo=m["lo"], hi=m["hi"], version=v, out=list(m["asked"]["output"]), applied=False, undo=False,
                        versions=m["versions"], aspect=m["aspect"], already=m["already"], asked=m["asked"]))
        self._taken()

    def _take(self, x):
        """a fix goes in the list, its picture becomes a preview. The clips of all versions stay: the comparison can be opened again"""
        a = self.app; k = a.project["count"] = a.project.get("count", 0) + 1; name = f"preview_{k:04d}.mp4"; f = a.info["fps"]
        self._same(self.folder(x["id"]) / f"full_{x['version']}.mp4", a.dir / name); x.update(made=int(time.time()), inside=False); self.fixes.append(x)
        a.project["previews"].append(dict(file=name, first=x["lo"], lo=x["lo"], hi=x["hi"], fps=[f.numerator, f.denominator],
                                          size=x["asked"]["size"], asked=x["asked"], label=fixed(x["version"]), fix=x["id"],
                                          made=x["made"], pick=a.next_pick()))

    @staticmethod
    def _same(old, new):
        """the same file under a second name, without using the space twice where the disk can do that"""
        try: os.link(old, new)
        except OSError: shutil.copyfile(old, new)

    def _taken(self):
        a, m = self.app, self.made
        a.project["to_fix"] = [x for x in a.project.get("to_fix", []) if not m["lo"] <= x < m["hi"]]; a.save(); self._end()
        a._find_spots(); a.spotsChanged.emit(); self.listChanged.emit(); a.previewsChanged.emit(); a.player.refresh()

    # ============================================================ the comparison of an earlier fix once more
    def _clips(self, x):
        """(versions, their clips, the original's or None). A fix from before the clips were kept has only two, of the bare area"""
        d = self.folder(x["id"]); V = x.get("versions") or []; L = [d / f"view_{v}.mp4" for v in V]; o = d / "view_original.mp4"
        if V and all(f.exists() for f in [o, *L]): return V, L, o
        V = ["current", x["version"]]; L = [d / f"raw_{v}.mp4" for v in V]; return (V, L, None) if all(f.exists() for f in L) else ([], [], None)

    @Slot()
    def compareAgain(self):
        a = self.app; x = self._seen()
        if x is None or self.state or self.p or a.job or a.render.busy() or a.project.get("review"): return
        V, L, o = self._clips(x)
        if not V: return
        if o is None and self._remake(x): return
        self._open_again(x, V, L, o)

    def _remake(self, x):
        """a fix from before the clips were kept: make every version of it again, from the box that is stored with it"""
        a = self.app; d = self.folder(x["id"])
        b = next((p for p in reversed(a.project["previews"]) if not p.get("fix") and p["lo"] <= x["lo"] and p["hi"] >= x["hi"]
                  and list(p["asked"]["output"]) == list(x["out"])), None)
        if x["applied"] or x.get("as_is") or b is None or any(d.glob("before_*")) or any(d.glob("new_*")): return False
        if not a.canPreview or a.index.pts is None or (a.cuts is None and not a.scan_failed):
            return False
        J = json.loads((d / "fix.json").read_text(encoding="utf8")); W, H = self._scale(); k = [W / x["out"][0], H / x["out"][1]] * 2
        a.dismiss("engine"); a.player.pause(); self._clear(); self.lo, self.hi = x["lo"], x["hi"]; self.whole_ = J["whole"]
        self.path = None if J["whole"] else [[v * q for v, q in zip(y, k)] for y in J["path"]]
        self.state = "make"; self.changed.emit(); self.boxChanged.emit(); self._send(b, x); return True

    def _remade(self, ok, m):
        x, id = self.made["remake"], self.made["id"]; new, d = self.folder(id), self.folder(x["id"]); good = ok and x["version"] in m["versions"]
        if good:
            R = [json.loads((q / "fix.json").read_text(encoding="utf8"))["region"] for q in (new, d)]        # what was approved stays as it is
            for f in new.iterdir():
                if R[0] != R[1] or not (d / f.name).exists(): os.replace(f, d / f.name)
            x.update(versions=m["versions"], aspect=m["size"][0] / m["size"][1], already=m["upright_already"], asked=self.made["asked"]); self.app.save()
        elif ok: x["as_is"] = True; self.app.save()                              # the chosen version isn't offered any more: don't try every time
        self._drop(id); self._end()
        if ok:
            V, L, o = self._clips(x)
            if V: self._open_again(x, V, L, o)

    def _open_again(self, x, V, L, o):
        a = self.app; aspect = x.get("aspect") if o else None
        if aspect is None: r = json.loads((self.folder(x["id"]) / "fix.json").read_text(encoding="utf8"))["region"]; aspect = r[2] / r[3]
        a.player.pause(); self.lo, self.hi = x["lo"], x["hi"]; self.whole_ = False
        self.made = dict(id=x["id"], versions=V, aspect=aspect, already=x.get("already"), again=x, original=o is not None)
        self.loop.open([o, *L] if o else L, x["hi"] - x["lo"], a.info["fps"]); self.picked = 0 if x["undo"] or x in self.fixes and self.off(x) else V.index(x["version"])
        self.state = "pick"; self.changed.emit(); self.boxChanged.emit(); self.loop.toggle()

    def _again(self, x, v):
        """what was picked this time. A fix that may be in the video already is taken back and the other version goes in as a new one"""
        a = self.app; self._end()
        if x in self.kept:
            if v != "current": self.kept.remove(x); self.made = dict(lo=x["lo"], hi=x["hi"]); self._take(dict(x, version=v)); self._taken()
            return
        if v == "current":
            if not x["undo"]: self.remove()
            return
        if v == x["version"]:
            if x["undo"]: self.remove()
            elif self.off(x): a._pick(next(p["file"] for p in a.project["previews"] if p.get("fix") == x["id"])); a.player.refresh()
            return
        if self._elsewhere(x): return
        new = {k: x[k] for k in ("lo", "hi", "out", "versions", "aspect", "already", "asked")}; new.update(version=v, applied=False, undo=False, id=x["id"])
        if x["applied"] or a.render.state == "paused":
            n = a.project["fix_count"] = a.project.get("fix_count", 0) + 1; new["id"] = f"fix_{n:04d}"; d = self.folder(new["id"])
            d.mkdir(parents=True, exist_ok=True); x["undo"] = True
            for f in self.folder(x["id"]).iterdir():
                if f.name == "fix.json" or f.name.startswith(("raw_", "view_", "full_")): self._same(f, d / f.name)
        else: self.fixes[:] = [y for y in self.fixes if y["id"] != x["id"]]; self._no_preview(x)
        self.made = dict(lo=x["lo"], hi=x["hi"]); self._take(new); self._taken()

    def _drop(self, id): self._delete(self.folder(id))

    def _delete(self, p, tries=20):
        """a file or folder; the players may still have it open"""
        self.app.player.right.dec.let_go(p)
        try:
            if p.is_dir(): shutil.rmtree(p)
            else: p.unlink(missing_ok=True)
        except OSError:
            if tries: QTimer.singleShot(300, lambda: self._delete(p, tries - 1))

    def _forget(self, f):
        """a fix and its preview"""
        a = self.app; self.fixes[:] = [x for x in self.fixes if x["id"] != f["id"]]; self._no_preview(f); self._drop(f["id"]); a.save()

    def _no_preview(self, f):
        a = self.app; L = [p for p in a.project["previews"] if p.get("fix") == f["id"] or p["file"] == f.get("preview")]
        a.project["previews"] = [p for p in a.project["previews"] if p not in L]; a.previewsChanged.emit(); a.player.refresh()
        for p in L: a.clips.pop(p["file"], None); self._delete(a.dir / p["file"])

    # ============================================================ the list of fixes
    def _at(self, f):
        L = [x for x in reversed(self.fixes) if x["lo"] <= f < x["hi"] and not x.get("preview")]
        return next((x for x in L if not self.off(x)), L[0] if L else None)

    def _seen(self):
        """the fix or the kept comparison on screen"""
        if not self.app.info: return None
        f = self.app.player.target; return self._at(f) or next((x for x in reversed(self.kept) if x["lo"] <= f < x["hi"]), None)

    def _look(self): x = self._seen(); return dict(ok=bool(x and self._clips(x)[0]), lo=x["lo"] if x else 0, hi=x["hi"] if x else 0)

    look_ = Property("QVariantMap", _look, notify=hereChanged)
    anyLook = Property(bool, lambda s: bool(s.app.info and (s.fixes or s.kept)), notify=listChanged)

    def _info_here(self):
        x = self._at(self.app.player.target) if self.app.info else None
        p = self.app._shown(self.app.player.target) if x else None                  # a preview on top of it hides the fix
        if x is None or self.off(x) or p and self.app.own(p) and not p.get("fix"): return dict(ok=False, text="", undo=False)
        return dict(ok=True, text=(NAMES["preview"] if x["version"] == "preview" else fixed(x["version"])) + (" (to undo)" if x["undo"] else ""), undo=x["undo"])

    here = Property("QVariantMap", _info_here, notify=hereChanged)
    marks = Property("QVariantList", lambda s: [dict(lo=x["lo"], hi=x["hi"]) for x in s.fixes if not x["undo"] and x["version"] != "preview"] if s.app.info else [], notify=listChanged)

    @Slot()
    def remove(self):
        """take back the fix on screen. One that is in the video already is only marked: the video changes with the next Apply"""
        a = self.app; x = self._at(a.player.target)
        if x is None or self.state or self.p or a.render.busy() or a.project.get("review"): return
        if self._elsewhere(x): return
        if x["undo"]: x["undo"] = False
        elif x["applied"] or a.render.state == "paused": x["undo"] = True
        elif x.get("versions"): self.fixes[:] = [y for y in self.fixes if y["id"] != x["id"]]; self._no_preview(x); self._keep(x)
        else: self._forget(x)
        a.save(); self.listChanged.emit(); self.stripChanged.emit()

    def _elsewhere(self, x):
        """is the fix in an earlier finished part, which isn't changed any more? Says so"""
        lo, hi = self.app.render.stretch()
        if not x["applied"] or not self.app.render.spec() or (x["lo"] < hi and x["hi"] > lo): return False
        self.app.notice("engine", "This fix is in an earlier finished part. Render that part again to change it."); return True

    # ============================================================ with a full render
    # A preview goes into a video as a fix of the whole picture. Its entry in the list has the preview's file under "preview" until the
    # video is finished; from then on it is a fix like the others.
    def edits(self, asked, lo, hi):
        """the previews that frames [lo, hi) of a video with these settings need to look as in the player, in the order they go in"""
        a = self.app; P = a.project["previews"]; picks = {p["fix"]: p.get("pick", 0) for p in P if p.get("fix")}; out = []
        F = [(0 if x["applied"] else picks.get(x["id"], 0), x) for x in self.fixes if not x["undo"] and not x.get("preview") and not self.off(x)]
        inside = {x["preview"]: x["pick"] for x in self.fixes if x.get("preview") and not x["undo"]} if a.render.state == "paused" else {}
        L = [p for p in sorted(P, key=lambda p: p.get("pick", 0)) if not p.get("fix") and p["hi"] - p["lo"] >= 2 and p["lo"] < hi and p["hi"] > lo
             and (a.live(p) or inside.get(p["file"]) == p.get("pick", 0))]
        for i, p in enumerate(L):
            k = p.get("pick", 0)
            if any(q["lo"] <= p["lo"] and p["hi"] <= q["hi"] for q in L[i + 1:]): continue      # nothing of it can be seen
            # one with the video's own settings is only needed to cover something else
            if p["asked"] != asked or any(x["lo"] < p["hi"] and x["hi"] > p["lo"] for x in out + [x for n, x in F if n <= k]): out.append(p)
        return out

    def _whole(self, asked, lo, hi):
        """The player shows a fix with the picture it was made on. Where the video looks different around the box, the whole picture goes in"""
        a = self.app; L = sorted((p for p in a.project["previews"] if not p.get("fix") and p["hi"] - p["lo"] >= 2 and a.live(p)), key=lambda p: p.get("pick", 0))
        for x in self.fixes:
            p = next((p for p in a.project["previews"] if p.get("fix") == x["id"]), None)
            if p is None or x["applied"] or x["undo"] or "whole" in x or x["lo"] >= hi or x["hi"] <= lo or self.off(x): continue
            under = next((q for q in reversed(L) if q.get("pick", 0) < p.get("pick", 0) and q["lo"] < x["hi"] and q["hi"] > x["lo"]), None)
            x["whole"] = x["asked"] != (under["asked"] if under else asked) or bool(under and not (under["lo"] <= x["lo"] and x["hi"] <= under["hi"]))
            if x["whole"]: self._picture(p, self.goes_in(x), x["version"])

    def _enter(self, p):
        """a preview becomes a fix of the whole picture"""
        a = self.app; n = a.project["fix_count"] = a.project.get("fix_count", 0) + 1; id = f"fix_{n:04d}"; self._picture(p, self.folder(id), "preview"); w, h = p["asked"]["output"]
        self.fixes.append(dict(id=id, lo=p["lo"], hi=p["hi"], version="preview", out=[w, h], applied=False, undo=False, asked=p["asked"], preview=p["file"], pick=p.get("pick", 0)))

    def _picture(self, p, d, name):
        """a preview's file as a fix of the whole picture, in the folder d"""
        a = self.app; d.mkdir(parents=True, exist_ok=True); w, h = p["asked"]["output"]; E = [0, a.info["frames"], *(a.cuts or [])]
        (d / "fix.json").write_text(json.dumps(dict(lo=p["lo"], hi=p["hi"], first=p["first"], out=[w, h], region=[0, 0, w, h], feather=0, whole=True,
                                                    fade=[p["lo"] not in E, p["hi"] not in E], path=[[w / 2, h / 2, w, h]] * (p["hi"] - p["lo"]))), encoding="utf8")
        (d / f"raw_{name}.mp4").unlink(missing_ok=True); self._same(a.dir / p["file"], d / f"raw_{name}.mp4")

    def take_previews(self, asked, lo, hi, started=False):
        """the list of fixes gets the previews of today; started: the video may have earlier ones in it, which then have to come out"""
        if started:
            for p in self.app.project["previews"]:                             # what is on screen now stays there, also when this render gets to its end
                if self.app.live(p): p.pop("hidden", None)
        L = self.edits(asked, lo, hi)
        for x in [x for x in self.fixes if x.get("preview")]:
            p = next((p for p in L if p["file"] == x["preview"] and p.get("pick", 0) == x["pick"]), None)
            if p: L.remove(p); x["undo"] = False
            elif started: x["undo"] = True
            else: self._leave(x)
        for p in L: self._enter(p)
        if started:
            for x in self.fixes:
                if not x["undo"]: x["inside"] = not self.off(x)
        self._whole(asked, lo, hi)
        if started: self._order()
        self.app.save()

    def _order(self):
        """what is on top in the player goes in last"""
        picks = {p["fix"]: p.get("pick", 0) for p in self.app.project["previews"] if p.get("fix")}
        self.fixes.sort(key=lambda x: 0 if x["applied"] else x["pick"] if x.get("preview") else picks.get(x["id"], 0))

    def _leave(self, x): self.fixes.remove(x); self._drop(x["id"])

    def given_up(self):
        """the render was discarded: the previews wait for the next one"""
        for x in [x for x in self.fixes if x.get("preview")]: self._leave(x)

    def for_render(self, size, lo, hi):
        return [dict(folder=str(self.goes_in(x)), version=x["version"], undo=x["undo"], id=x["id"], out=list(size)) for x in self.fixes
                if x["lo"] < hi and x["hi"] > lo and x.get("inside", True)]

    def begin_render(self, asked, lo, hi):
        """a new render starts from nothing: what was taken back in its frames is gone, everything else there goes in"""
        for x in self.fixes: x["applied"] or x.pop("whole", None)
        self.given_up(); self.take_previews(asked, lo, hi, True)
        L = [x for x in self.fixes if x["lo"] < hi and x["hi"] > lo and (x["undo"] or x["inside"])]
        for x in [x for x in L if x["undo"]]: self._forget(x); L.remove(x)
        for x in L:
            x["applied"] = False
            for f in [*self.goes_in(x).glob("before_*.mp4"), *self.goes_in(x).glob("new_*.mp4")]: f.unlink(missing_ok=True)
        self.listChanged.emit()

    def rendered(self, ids):
        """a render finished with these fixes in it"""
        self._settle([x for x in self.fixes if x["id"] in ids], [x for x in self.fixes if x["undo"] and x["id"] not in ids])

    def _settle(self, done, gone, upto=None):
        """upto: the last pick this video knows of. The video is what the player shows now in place of those previews"""
        a = self.app; lo, hi = a.render.stretch()
        for x in gone: self._forget(x)
        for x in done: x["applied"] = True; x["undo"] = False; self._no_preview(x); x.pop("preview", None); x.pop("pick", None)
        for p in a.project["previews"]:
            if not p.get("fix") and p["lo"] < hi and p["hi"] > lo and (upto is None or p.get("pick", 0) <= upto): p["hidden"] = True
        self.app.save(); self.listChanged.emit(); self.stripChanged.emit()

    # ============================================================ into the finished file
    def _todo(self):
        """fixes to put in or take out; for previews that aren't in the list yet, what edits() says"""
        r = self.app.render; s = r.spec()
        if not s.get("finished") or r.busy() or r.state == "paused" or not Path(s["out"]).exists(): return []
        lo, hi = r.stretch()
        return [x for x in self.fixes if x["applied"] == x["undo"] and x["lo"] < hi and x["hi"] > lo and not x.get("preview") and not self.off(x)] + self.edits(s["asked"], lo, hi)

    @Slot()
    def apply(self):
        a = self.app; s = a.render.spec()
        if not self._todo() or self.p or a.job or self.state or a.project.get("review"): return
        for x in self.fixes: x["applied"] or x.pop("whole", None)
        from app import Process, write_json
        lo, hi = a.render.stretch(); self.take_previews(s["asked"], lo, hi); T = [x for x in self.fixes if x["applied"] == x["undo"] and x["lo"] < hi and x["hi"] > lo and not self.off(x)]
        picks = {p["fix"]: p.get("pick", 0) for p in a.project["previews"] if p.get("fix")}; T.sort(key=lambda x: x["pick"] if x.get("preview") else picks.get(x["id"], 0))
        undo = [x for x in T if x["undo"]]; out, again = X.unwind([x for x in self.fixes if x["applied"]], undo)
        ops = [dict(x, undo=True) for x in out] + [dict(x, undo=False) for x in again] + [x for x in T if not x["undo"]]
        old = Path(s["out"]); new = old.with_stem(old.stem + " (fixed)"); k = 2
        while new.exists(): new = old.with_stem(f"{old.stem} (fixed {k})"); k += 1
        self.fixes[:] = [x for x in self.fixes if x not in T or x["undo"]] + [x for x in T if not x["undo"]]      # (the list keeps the order they went in)
        P = [dict(folder=str(self.goes_in(x)), version=x["version"], undo=x["undo"], id=x["id"], out=s["settings"]["output"]) for x in ops]
        write_json(a.dir / "apply.json", dict(first=a.render.stretch()[0], source=a.src, folder=str(a.dir), rendered=str(old), out=str(new),
                                              codec=s["settings"]["format"], crf=s["settings"]["crf"], preset=s["preset"], patches=P))
        self.going = dict(picks=a.project.get("picks", 0), old=str(old), new=str(new), all=[x["id"] for x in ops], done=[x["id"] for x in T if not x["undo"]],
                          gone=[x["id"] for x in undo])
        self.part = 0.0; a.dismiss("engine"); self.p = Process([ROOT / "gui" / "fixes.py", a.dir / "apply.json"], a.dir / "fixes.log")
        self.p.message.connect(self._applied); self.stripChanged.emit()

    @Slot()
    def stopApply(self):
        if self.p: p, self.p = self.p, None; p.close(now=True); self._wait(p); self._leftovers(); self.stripChanged.emit()

    def _wait(self, p):
        try: p.p.wait(3)
        except Exception: pass

    def opened(self):
        """after a crash: finish or clean up what was going on"""
        a = self.app; r = a.project.get("review"); J = read_json(a.dir / "apply.json")
        if r and r.get("keeping") and not Path(r["new"]).exists(): self._swap(Path(r["old"]), Path(r["new"]), True)
        elif r and not Path(r["new"]).exists(): a.project.pop("review"); a.render.spec()["out"] = r["old"]; a.save(); a.render._look(True)
        elif J and not r: self.going = dict(new=J["out"]); self._leftovers()
        (a.dir / "apply.json").unlink(missing_ok=True)

    def _leftovers(self):
        n = Path(self.going["new"])
        for f in [*n.parent.glob(glob.escape(n.stem) + ".video.part.mp4*"), n.with_name(n.stem + ".part.mp4")]:
            if f.exists(): self._delete(f)

    def _applied(self, p, m):
        if p is not self.p: return
        a, e = self.app, m["event"]
        if e == "progress": self.part = m["done"] / max(1, m["total"])
        else:
            self.p = None
            if e == "done": a.project["review"] = self.going; a.render.spec()["out"] = self.going["new"]; a.save(); a._pick(None); a.render._look(True)
            else: self._leftovers(); a.notice("engine", "The fixes couldn't be applied: " + m.get("text", "it stopped unexpectedly") + ". The video is unchanged.")
        self.stripChanged.emit()

    @Slot()
    def keep(self):
        """the new file takes the place and the name of the earlier one"""
        r = self.app.project.get("review")
        if r and not self.swapping: self._swap(Path(r["old"]), Path(r["new"]), True)

    @Slot()
    def undoApply(self):
        r = self.app.project.get("review")
        if r and not self.swapping: self._swap(Path(r["old"]), Path(r["new"]), False)

    def _swap(self, old, new, keep, tries=30):
        a = self.app; here = a.dir; a.player.pause(); self.swapping = True; a.render._look(True); d = a.player.right.dec
        for p in (old, new): d.let_go(p); a.clips.pop(str(p), None)
        a.player.right.cache.clear()
        try:
            if keep:
                a.project["review"]["keeping"] = True; a.save()
                if new.exists(): os.replace(new, old)                               # (in one step: there is always a whole video)
            else: new.unlink(missing_ok=True)
        except OSError:
            if tries: QTimer.singleShot(200, lambda: a.info and a.dir == here and self.swapping and self._swap(old, new, keep, tries - 1)); return
            self.swapping = False; a.render._look(True); a.notice("engine", "Another program is using the video. Close it there and try again."); return
        r = a.project.pop("review")
        for i in r.get("all", []):
            try: X.accept(self.folder(i), keep); X.accept(self.folder(i) / "whole", keep)
            except OSError: pass
        a.render.spec()["out"] = str(old); self.swapping = False; a.save()
        if keep: self._settle([x for x in self.fixes if x["id"] in r["done"]], [x for x in self.fixes if x["id"] in r["gone"]], r.get("picks"))
        a.render._look(True); a.player.right.pane.show(None); a.player.refresh(); self.stripChanged.emit()

    def _strip(self):
        a = self.app; none = dict(state="", text="", part=0.0)
        if not a.info: return none
        if self.p: return dict(state="running", text="Applying..." if self.part < 1 else "Adding the sound...", part=float(self.part))
        if a.project.get("review"): return dict(state="review", text="Fixed. Press X to compare with the earlier video.", part=1.0)
        n = len(self._todo()); return dict(state="ready", text=f"{n} change{'' if n == 1 else 's'} to apply", part=0.0) if n else none

    strip = Property("QVariantMap", _strip, notify=stripChanged)

    # ============================================================ for the window
    def _text(self):
        t = self.app.timeAt
        if self.state != "draw": return ""
        if self.waiting: return "Following..."
        if self.lost is not None: return f"Lost at {t(self.lost)}. Move the box there."
        if self.whole_: return "Whole picture"
        if not self.path: return "Draw a box" + (" or click a face" if self.faces else "")
        return "Play to check, drag to correct" if self._here() is not None else "Outside the range"

    def _info(self):
        t = self.app.timeAt if self.app.info else lambda f: ""; d = self.state == "draw"; V = self.made.get("versions", []) if self.state == "pick" else []
        use = note = ""
        if V:
            v = V[self.picked]
            if v != "current": use = "Use " + (NAMES[v].lower() if v == "upright" else NAMES[v])
            else: use = "Undo fix" if self.made.get("again") in self.fixes else "Keep current"
            note = "Current already has the tilted face fix." if self.made.get("already") and "upright" not in V else ""
        return dict(state=self.state, text=self._text(), lo=self.lo, hi=self.hi, when=f"{t(self.lo)} to {t(self.hi)}" if self.state else "",
                    ready=d and not self.waiting and (self.whole_ or bool(self.path)), length=LENGTHS[self.len_][1], lengthIndex=self.len_,
                    names=[NAMES[v] for v in V], tips=[TIPS.get(v, "") for v in V], picked=self.picked, aspect=float(self.made.get("aspect", 1.33)),
                    original=bool(self.made.get("original", True)), use=use, note=note)

    info = Property("QVariantMap", _info, notify=changed)
    lengths = Property("QVariantList", lambda s: [dict(text=t, ok=True) for _, t in LENGTHS], constant=True)
