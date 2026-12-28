"""The window's side of everything: the open video, its project file, settings, previews and the engine process. No torch."""
import ctypes, hashlib, json, os, re, shutil, subprocess, sys, threading, time, unicodedata
from ctypes import wintypes
from fractions import Fraction
from pathlib import Path

from PySide6.QtCore import Property, QObject, QTimer, QUrl, Signal, Slot

import media, sizing as S
from fix import Fixer
from live import file_count, read_json
from player import Player
from render import NO_NEURAL, Render

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("UPSCALER_DATA_DIR") or Path(os.environ.get("LOCALAPPDATA", str(ROOT))) / "Upscaler")
MAC = sys.platform == "darwin"
if MAC: import platform_mac as PM
if MAC and not os.environ.get("UPSCALER_DATA_DIR"): DATA = PM.DATA
HIDDEN, LOW = 0x08000000, 0x00004000          # no console window; below normal priority
IDLE_UNLOAD_S = 300
# helpers: a hidden console
PYTHON = str(Path(sys.executable).with_name("python.exe")) if Path(sys.executable).name.lower() == "pythonw.exe" else sys.executable
VIDEO = "*.mp4 *.mkv *.avi *.mov *.m4v *.wmv *.mpg *.mpeg *.ts *.m2ts *.webm *.vob *.flv *.3gp".split()


def write_json(path, d):
    """in one step, and safely on the disk before the old file goes: there is always a whole one"""
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "w", encoding="utf8") as f: f.write(json.dumps(d, indent=1)); f.flush(); os.fsync(f.fileno())
    for k in range(20):
        try: os.replace(tmp, path); return
        except PermissionError:                                              # a virus scanner or a backup is looking at it
            if k == 19: raise
            time.sleep(.02)


def time_label(sec, whole=False, fine=False):
    c = max(0, int(sec * 100 + 1e-6)); sec = c // 100; h, m, s = sec // 3600, sec % 3600 // 60, sec % 60
    return (f"{h}:{m:02d}:{s:02d}" if h or whole else f"{m}:{s:02d}") + (f".{c % 100:02d}" if fine else "")


def length_label(sec):
    m = round(sec / 60)
    return f"{int(sec)} s" if sec < 90 else f"{m // 60} h {m % 60} min" if m >= 60 else f"{m} min"


def cards():
    """the NVIDIA cards, from the driver's own library (no CUDA): dicts name, total and free memory, uuid, cc (compute capability)"""
    L = []
    try:
        N = ctypes.WinDLL("nvml.dll"); n = ctypes.c_uint()
        if N.nvmlInit_v2(): return L
        N.nvmlDeviceGetCount_v2(ctypes.byref(n))
        for i in range(n.value):
            h = ctypes.c_void_p()
            if N.nvmlDeviceGetHandleByIndex_v2(i, ctypes.byref(h)): continue
            b, u = ctypes.create_string_buffer(96), ctypes.create_string_buffer(96); N.nvmlDeviceGetName(h, b, 96); N.nvmlDeviceGetUUID(h, u, 96)
            m = (ctypes.c_ulonglong * 3)(); N.nvmlDeviceGetMemoryInfo(h, m); c = (ctypes.c_int * 2)()
            N.nvmlDeviceGetCudaComputeCapability(h, ctypes.byref(c, 0), ctypes.byref(c, 4))
            L.append(dict(name=b.value.decode(), total=m[0] / S.GB, free=m[1] / S.GB, uuid=u.value.decode(), cc=tuple(c)))
        N.nvmlShutdown()
    except (OSError, AttributeError): pass
    return L


def read_gpu():
    """the card the model runs on: the one CUDA_VISIBLE_DEVICES names, else the best. With several cards, or a name that no card has any
    more (data/gpu.json of a PC whose card was replaced), the variable is set: the engine must take the same one"""
    if MAC: return PM.gpu()
    L, want = cards(), os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0].strip()
    if not L: return dict(name="", total=0, free=0)
    g = next((c for c in L if want.startswith("GPU-") and c["uuid"].startswith(want)), None)
    if want.isdigit() and int(want) < len(L): os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"; g = L[int(want)]
    if g is None:
        g = max(L, key=lambda c: (c["cc"], c["total"]))
        if len(L) > 1 or want: os.environ["CUDA_VISIBLE_DEVICES"] = g["uuid"]
    return {k: g[k] for k in ("name", "total", "free")}


class JobObject:
    """Windows ends everything in it, children of children too, when it is closed or when this window is gone for any reason"""
    def __init__(self, handle):
        self.K = K = ctypes.WinDLL("kernel32", use_last_error=True); K.CreateJobObjectW.restype = ctypes.c_void_p
        info = (ctypes.c_ulonglong * 18)(); info[2] = 0x2000            # JOBOBJECT_EXTENDED_LIMIT_INFORMATION, LimitFlags = KILL_ON_JOB_CLOSE
        self.h = ctypes.c_void_p(K.CreateJobObjectW(None, None))
        if not (K.SetInformationJobObject(self.h, 9, info, ctypes.sizeof(info)) and K.AssignProcessToJobObject(self.h, ctypes.c_void_p(handle))):
            print("job object failed:", ctypes.get_last_error(), file=sys.stderr)

    def release(self):
        """let go of the processes: they outlive this window"""
        info = (ctypes.c_ulonglong * 18)(); self.K.SetInformationJobObject(self.h, 9, info, ctypes.sizeof(info)); self.end()

    def end(self):
        h, self.h = self.h, None
        if h: self.K.CloseHandle(h)


class Process(QObject):
    """a helper process that talks JSON lines; its messages arrive in the window's thread"""
    message = Signal(object, dict)

    def __init__(self, args, log, low=False):
        super().__init__(); self.log = open(log, "a", encoding="utf8")
        how = dict(start_new_session=True) if MAC else dict(creationflags=HIDDEN | (LOW if low else 0))
        self.p = subprocess.Popen([PYTHON, "-I", "-X", "utf8", *map(str, args)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=self.log, text=True, encoding="utf8", cwd=str(ROOT), **how)
        self.group = PM.Group(self.p.pid) if MAC else JobObject(int(self.p._handle)); threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        try:
            for l in self.p.stdout:
                try: m = json.loads(l)
                except ValueError: continue
                self.message.emit(self, m)
            code = self.p.wait(); self.end(); self.message.emit(self, dict(event="ended", code=code))
        except RuntimeError: pass

    def end(self):
        """nothing of it stays: no children, no open log"""
        self.group.end(); self.log.close()

    def note(self, *x):
        if not self.log.closed: print(*x, file=self.log, flush=True)

    def send(self, **m):
        try: self.p.stdin.write(json.dumps(m) + "\n"); self.p.stdin.flush()
        except (OSError, ValueError): pass

    def close(self, now=False):
        """let it finish by itself, or end it at once with all its children"""
        try: self.p.stdin.close()
        except (OSError, ValueError): pass
        if now: self.end()


# ============================================================================================== the compiled GPU programs (kernels)
KERNELS = Path(os.environ.get("TRITON_CACHE_DIR") or DATA / "kernels")


def kernel_state():
    """what the kernels depend on: the compiler, the card and the kernels' code (not the driver). Another value: they are stale"""
    if MAC: return "mac"                                                       # nothing to build per video size there
    from importlib import metadata
    h = hashlib.sha1()
    for name in ("triton", "triton-windows"):
        try: h.update(f"{name} {metadata.version(name)}".encode())
        except metadata.PackageNotFoundError: pass
    h.update(read_gpu()["name"].encode())
    for f in sorted([*ROOT.glob("*.py"), *(ROOT / "standalone").rglob("*.py")]):
        t = f.read_bytes()
        if re.search(rb"^\s*(import|from)\b.*\btriton\b", t, re.M): h.update(t.replace(b"\r\n", b"\n"))
    return h.hexdigest()[:16]


# ============================================================================================== settings
AUTO = dict(small_faces="span", detail="light", grain="auto", steady="auto", skip="off", format="x264", crf=14, tilted="on",
            face_limit=[52, 60], match=0.85, deblock=True)
HELP = {
    "ai_size": ("Model size", "The size the model works at. A larger size gives more detail but renders more slowly."),
    "output": ("Output size", "The size of the finished video."),
    "small_faces": ("Small faces", "How faces too small for the model are handled. SPAN sharpens them gently without inventing features. Bicubic only "
                                   "enlarges them."),
    "detail": ("Keep original detail", "Restores real detail the model redrew, such as text, logos and thin lines. Stronger settings stay closer to the original but look softer. "
                                     "Off is the sharpest, but small faces can warp."),
    "grain": ("Grain", "Restores the original's grain, which the model removes. This makes the file bigger."),
    "steady": ("Steady detail", "Stops fine detail from shimmering when the camera moves. Auto uses it only in those scenes."),
    "skip": ("Skip frames (beta)", "Trades some quality for speed. Calm scenes render faster, but their sharpness can vary."),
    "format": ("Video format", "8-bit H.264 plays almost everywhere. 10-bit has smoother gradients, but not every TV or phone can play it. AV1 makes smaller files, but older devices may not play it."),
    "deinterlace": ("Deinterlacing", "For interlaced video. Full motion is the smoothest, but it doubles the render time."),
    "crf": ("File quality", "Lower numbers keep more detail and make bigger files."),
    "tilted": ("Tilted faces", "Improves faces that are tilted or sideways."),
    "face_limit": ("Face size limit", "Faces shorter than this in the original use the Small faces setting. In between, the two are blended."),
    "match": ("Match colors", "Keeps brightness and color close to the original. Without it, dark areas get darker."),
    "deblock": ("Reduce blocks", "Softens the square blocks that heavy compression leaves in old files."),
}
CHOICES = {
    "small_faces": [("span", "SPAN"), ("bicubic", "Bicubic"), ("ai", "Leave to the model")],
    "detail": [("light", "Light"), ("auto", "Auto"), ("strong", "Strong"), ("off", "Off")],
    "grain": [("auto", "Original"), ("off", "Off")],
    "steady": [("auto", "Auto"), ("on", "On"), ("off", "Off")],
    "skip": [("off", "Off"), ("on", "On")],
    "format": [("x264", "H.264, 10-bit"), ("x264-8", "H.264, 8-bit"), ("av1", "AV1, 10-bit")],
    "tilted": [("on", "On"), ("off", "Off")],
    "face_limit": [([40, 48], "40 to 48 px"), ([52, 60], "52 to 60 px"), ([70, 80], "70 to 80 px")],
    "match": [(1.0, "100%"), (0.85, "85%"), (0.5, "50%"), (0.0, "Off")],
    "deblock": [(True, "Light"), (False, "Off")],
}
BITS = {"x264": 0.30, "x264-8": 0.30, "av1": 0.20}            # per pixel at the best quality: twice what test clips needed
CRF = {"x264": ([14, 16, 18, 20], 14), "x264-8": ([14, 16, 18, 20], 14), "av1": ([16, 20, 24, 28], 16)}
# besides the sizes: what changes a preview's picture
PREVIEW_KEYS = ("small_faces", "detail", "grain", "steady", "skip", "tilted", "face_limit", "match", "deblock")


class App(QObject):
    changed = Signal(); settingsChanged = Signal(); previewsChanged = Signal(); jobChanged = Signal(); thumbsChanged = Signal()
    engineChanged = Signal(); noticesChanged = Signal(); buildChanged = Signal(); spotsChanged = Signal(); keysChanged = Signal()
    hereChanged = Signal(); thumbReady = Signal(int, int)
    THUMBS = 14

    def __init__(self):
        super().__init__(); DATA.mkdir(parents=True, exist_ok=True)
        self.data, self.old_engine = DATA, None
        self.faces, self.scanned, self.scan_failed, self.scan_part, self.spots, self.clock_jump = [], False, False, None, [], False
        self.player = Player(); self.player.frameChanged.connect(self._moved)
        self.player.failed.connect(lambda t: self.notice("read", "This part of the video can't be shown. " + t))
        self.path = self.src = self.info = self.dir = self.index = self.cuts = self.scan = self.engine = self.job = None
        self.mode, self.kind, self.cut_part = "off", {}, 0                # how the open video is deinterlaced; what is known about that
        self.project, self.notices, self.thumbs, self.clips, self.serial, self.loaded = {}, {}, {}, {}, 0, False
        self._sizes = None, []; self.learned_all = read_json(DATA / "measurements.json", {}); self.gpu = read_gpu()
        self.prefs = read_json(DATA / "app.json", {})
        if isinstance(self.prefs.get("volume"), (int, float)): self.player._volume = min(1.0, max(.01, self.prefs["volume"]))
        self.player.mutedChanged.connect(lambda: (self.prefs.update(volume=round(self.player._volume, 3)), self.save_timer.start()))
        self.over = False; self._delete_rest()
        self.unload_timer = QTimer(self); self.unload_timer.setSingleShot(True); self.unload_timer.setInterval(IDLE_UNLOAD_S * 1000)
        self.unload_timer.timeout.connect(self.unload)
        self.save_timer = QTimer(self); self.save_timer.setSingleShot(True); self.save_timer.setInterval(1500); self.save_timer.timeout.connect(self.save)
        self.thumbReady.connect(self._thumb); self.spotsChanged.connect(self.hereChanged); self.unloaded = 0.0
        self.spot_timer = QTimer(self); self.spot_timer.setSingleShot(True); self.spot_timer.setInterval(700)
        self.spot_timer.timeout.connect(lambda: self.info and self._find_spots())
        self.told = False; self.build, self.build_skip, self.kernel_state = None, set(), None      # the build in progress; sizes not to try again today

        def state(): self.kernel_state = kernel_state()                       # (half a second: not in the window's thread)
        threading.Thread(target=state, daemon=True).start()
        self.build_timer = QTimer(self); self.build_timer.setSingleShot(True); self.build_timer.timeout.connect(self._build); self.build_timer.start(2000)
        self.render = Render(self); self.render.partsChanged.connect(self._parts_moved); self.fixer = Fixer(self)

    # ============================================================ the video
    def _seconds(self): return self.info["frames"] / float(self.info["fps"])

    isOpen = Property(bool, lambda s: s.info is not None, notify=changed)
    fileName = Property(str, lambda s: Path(s.path).name if s.info else "", notify=changed)
    fileInfo = Property(str, lambda s: f"{s.info['w']}x{s.info['h']}, {float(s.info['fps']):.4g} fps, {length_label(s._seconds())}"
                        if s.info else "", notify=changed)
    aspect = Property(float, lambda s: s.info["w"] / s.info["h"] if s.info else 4 / 3, notify=changed)
    total = Property(int, lambda s: s.info["frames"] if s.info else 0, notify=changed)
    hasAudio = Property(bool, lambda s: bool(s.info and s.info["audio"]), notify=changed)
    durationText = Property(str, lambda s: time_label(s._seconds()) if s.info else "0:00", notify=changed)

    @Slot(float, result=str)
    def timeAt(self, frame):
        return time_label(frame / float(self.info["fps"]), self._seconds() >= 3600) if self.info else "0:00"

    @Slot(float)
    def jump(self, seconds):
        self.player.goto(self.player.target + round(seconds * float(self.info["fps"])))

    @Slot(QObject)
    def browse(self, window):
        f = self._dialog(window, "Open video", None)
        if f: self.open(f)

    def save_dialog(self, window, path): return self._dialog(window, "Save upscaled video as", path)

    def _dialog(self, window, title, save):
        """Windows' own open dialog, or with a suggested path the one for saving"""
        if MAC: return PM.dialog(title, save, VIDEO)
        D, P, W = wintypes.DWORD, ctypes.c_void_p, wintypes.LPCWSTR

        class OFN(ctypes.Structure):
            _fields_ = [("size", D), ("owner", P), ("inst", P), ("filter", P), ("cf", P), ("ncf", D), ("fi", D), ("file", P), ("nfile", D), ("ft", P), ("nft", D),
                        ("dir", W), ("title", W), ("flags", D), ("off", wintypes.WORD), ("ext", wintypes.WORD), ("defext", W), ("cust", P), ("hook", P),
                        ("tmpl", W), ("r1", P), ("r2", D), ("fx", D)]
        buf = ctypes.create_unicode_buffer(str(save.name) if save else "", 4096)
        flt = ctypes.create_unicode_buffer("MP4 video\0*.mp4\0\0" if save else "Videos\0" + ";".join(VIDEO) + "\0All files\0*.*\0\0")
        o = OFN(); o.size = ctypes.sizeof(o); o.owner = int(window.winId()); o.filter = ctypes.addressof(flt); o.file = ctypes.addressof(buf); o.nfile = 4096
        o.title = title; o.flags = 0x80000 | 0x800 | 0x8 | 0x4 | (0 if save else 0x1000)      # explorer style, path (and file) must exist, keep the folder
        if save: o.dir = str(save.parent); o.defext = "mp4"
        C = ctypes.windll.comdlg32; return buf.value if (C.GetSaveFileNameW if save else C.GetOpenFileNameW)(ctypes.byref(o)) else None

    @Slot(QUrl)
    def openUrl(self, u):
        if u.isLocalFile(): self.open(u.toLocalFile())

    def project_dir(self, path):
        if MAC: path = unicodedata.normalize("NFC", str(path))              # "é" comes as one or as two characters, depending on who hands it over
        st = os.stat(path); return DATA / "projects" / hashlib.sha1(f"{path}|{st.st_size}|{st.st_mtime_ns}".encode()).hexdigest()[:12]

    def where(self, path):
        """(project folder, file to read, way of deinterlacing) of a video. A deinterlaced one has other frame numbers, so it is a project
        of its own inside the first one"""
        import deinterlace
        d = self.project_dir(path); k = read_json(d / "source.json", {}); mode = k.get("deinterlace") or ("double" if (k.get("share") or 0) > .5 else "off")
        fill = k.get("grid") if k.get("fill") else None
        if mode == "off" and not fill: return d, path, mode
        f = d / (("filled" if mode == "off" else f"fields_{mode}") + ("_filled" if fill and mode != "off" else ""))
        return f, deinterlace.make(f / "source.dei", path, mode, k.get("order", "tff"), fill), mode

    def _fields(self, **k):
        """remember something about the open video's fields"""
        d = self.project_dir(self.path); d.mkdir(parents=True, exist_ok=True); self.kind = {**read_json(d / "source.json", {}), **k}
        self.kind = {a: b for a, b in self.kind.items() if b is not None}; write_json(d / "source.json", self.kind)

    def _gap_text(self):
        if self.kind.get("fields") and not self.kind.get("holes") and not self.kind.get("damaged"): return ""
        if self.kind.get("even"): return f"Uneven frame rate: evened out to {float(Fraction(self.kind['grid']['fps'])):.4g} fps."
        n = self.kind.get("holes") or 0
        return (f"{n} missing frame{'s' * (n != 1)}" + " and " * bool(self.kind.get("damaged")) if n
                else "") + (("damaged" if n else "Damaged") + " frames" if self.kind.get("damaged")
                            else "") + ": the previous frame is repeated there, so the sound stays in sync."

    def _again(self, text=None):
        """the open video once more, with another way of deinterlacing, at the same place and with the same settings"""
        if self.info is None: return                                         # (closed since)
        t, st, was, vol = self.player.target / float(self.info["fps"]), dict(self.project["settings"]), self.src, self.path; self.open(self.path)
        if self.src != was and self.path == vol:
            if not self.project["settings"] and not self.project["previews"] and not self.project.get("render"):
                self.project["settings"] = st; self._settings_moved()
            self.player.goto(round(t * float(self.info["fps"])))
        if text: self.notice("interlaced", text)

    @Slot(str)
    def open(self, path):
        path = str(Path(path).resolve())
        if self.render.busy(): self.notice("engine", "Pause the render to open another video."); return
        try:
            if os.path.isdir(path): raise ValueError("it's a folder")
            st = os.stat(path); d, src, mode = self.where(path); info = media.probe(src)
            if path.lower().endswith(".dei"): raise ValueError("open the video itself")
        except Exception as e:
            why = "it's damaged or not a video" if type(e).__name__ == "InvalidDataError" else getattr(e, "strerror", None) or e       # (without FFmpeg's number and the whole path)
            self.notice("open", f"{Path(path).name} can't be opened: {why}."); return
        if self.fixer.p: self.notice("engine", "Fixes are being applied. Wait for that before opening another video."); return
        if self.fixer.swapping: self.notice("engine", "The video is being replaced. Try again in a moment."); return
        self.close_video(); self.notices.clear()
        self.path, self.src, self.mode, self.info, self.dir = path, src, mode, info, d
        self.kind = read_json(self.project_dir(path) / "source.json", {}); self.dir.mkdir(parents=True, exist_ok=True)
        f = self.dir / "project.json"; p = self.project = read_json(f, None); whole = p is not None
        if not whole and f.exists(): os.replace(f, f.with_name("project_damaged.json"))
        p = self.project = p or {}
        p.setdefault("version", 1); p.setdefault("settings", {}); p["source"] = dict(path=path, size=st.st_size, mtime_ns=st.st_mtime_ns)
        p["previews"] = [x for x in p.get("previews", []) if (self.dir / x["file"]).exists()]
        if "picks" not in p:                                                 # from before previews went into the video: a finished one is without them
            p["picks"] = 0; [x.update(hidden=True) for x in p["previews"] if not x.get("fix")]
        if not (d / "project_damaged.json").exists():
            if whole: self._tidy()
        elif not whole:                                                      # the files of the damaged project stay, so new ones need other names
            for k, L in (("count", d.glob("preview_*.mp4*")), ("fix_count", d.glob("fixes/fix_*"))):
                p[k] = max((int(x.name[-4:] if k == "fix_count" else x.name[8:12]) for x in L), default=0)
        self.index = media.Index(info["t0"], info["tb"], info["fps"], info["frames"]); self.clip = media.Clip(src, self.index)
        self.cuts, self.clips = None, {}
        self.faces, self.scanned, self.scan_failed, self.scan_part, self.cut_part, self.clock_jump = [], False, False, None, 0, False
        self.player.open(path, info, self.clip); self.player.right.clip_at = self._preview_clip
        self.gpu = read_gpu(); t = S.card_status(self.gpu["name"], self.gpu["total"])[1]
        if t: self.notices["card"] = t
        if self.kind.get("fill") and self._gap_text(): self.notices["timing"] = self._gap_text()
        if info["turned"]: self.notices["turned"] = "This video is stored sideways and turned during playback. The finished video will be sideways."
        if info["hdr"]: self.notices["hdr"] = "HDR video: Heimdall can't convert it, so the colors will look pale."
        self._check_size(); self.changed.emit(); self.keysChanged.emit(); self.settingsChanged.emit(); self.previewsChanged.emit(); self.noticesChanged.emit()
        self.scan = Process([ROOT / "gui" / "analyse.py", src, self.dir], self.dir / "analyse.log", low=True); self.scan.message.connect(self._scanned)
        self.render.opened(); self.fixer.opened(); self._find_spots(); self.fixer.listChanged.emit(); self.fixer.stripChanged.emit()
        self.player.goto(min(p.get("position", 0), info["frames"] - 1)); self._make_thumbs()
        self.build_timer.start(2000)

    def _used(self):
        """is there work that belongs to the frame numbers of today?"""
        p = self.project; return bool(any(p.get(k) for k in ("previews", "fixes", "compared", "to_fix", "render")) or self.job or self.fixer.state)

    def _tidy(self):
        """what a crash or a cancelled job left in this project's folder"""
        p = self.project; keep = {x["file"] for x in p["previews"]}; ids = {x["id"] for x in p.get("fixes", []) + p.get("compared", [])}
        for f in self.dir.glob("preview_*.mp4*"):
            if f.name not in keep: self._gone(f.unlink)
        for d in self.dir.glob("fixes/fix_*"):
            if d.name not in ids: shutil.rmtree(d, ignore_errors=True)

    @staticmethod
    def _gone(f):
        try: f()
        except OSError: pass

    def close_video(self):
        if self.info:
            self.save(); self.cancel(); self.fixer.closed(); self.render.closed(); self.player.close()
            if self.scan: self.scan.close(now=True); self.scan = None
        self.thumbs = {}; self.serial += 1; self.thumbsChanged.emit()

    # ---- closing: keep the work on this video or delete it
    def _work(self):
        """the open video's folder and what is in it, or None. Every way of deinterlacing it has a folder inside"""
        if not self.info or self.dir is None: return None
        top = DATA / "projects" / self.dir.relative_to(DATA / "projects").parts[0]; N = [0, 0, 0, 0]
        for d in [top, *(x for x in top.iterdir() if x.is_dir())]:
            p = self.project if d == self.dir else read_json(d / "project.json", None)
            if not p: continue
            import render
            if render.alive(d): return None
            r = p.get("render"); N[0] += sum(not x.get("fix") for x in p.get("previews", [])); N[1] += len(p.get("fixes", []))
            N[2] += len(p.get("to_fix", [])); N[3] += bool(r and not r.get("finished"))
        return (top, N) if any(N) else None

    @Slot(result=str)
    def workText(self):
        """what closing has to ask about, or nothing"""
        w = self._work()
        if not w: return ""
        self.save(); size = 0
        for f in w[0].rglob("*"):
            try: size += f.stat().st_size if f.is_file() else 0
            except OSError: pass
        a, b, c, d = w[1]
        T = [f"{n} {x}{e * (n != 1)}" for n, x, e in ((a, "preview", "s"), (b, "fix", "es"), (c, "mark", "s"))
             if n] + ["an unfinished render"] * bool(d)
        return (T[0][:1].upper() + ", ".join(T)[1:] if T else "") + (f" ({size / 2 ** 30:.1f} GB)" if size > 2 ** 29 else f" ({max(1, size / 2 ** 20):.0f} MB)") + "."

    @Slot()
    def quit(self, delete=False):
        if self.over: return
        self.over = True; w = self._work() if delete else None; self.build_timer.stop(); self.close_video(); self.unload()
        self.build_timer.stop(); self.player.shutdown()
        if w: self._delete_work(w[0])

    @Slot()
    def quitAndDelete(self): self.quit(True)

    def _delete_work(self, top):
        import gc
        # (a mapped file can't be deleted)
        self.save_timer.stop(); self.info = None; self.index.pts = None; self.index = self.clip = None; self.clips = {}
        self.prefs.pop("last_video", None); gc.collect()
        if self.old_engine:
            try: self.old_engine.p.wait(8)
            except subprocess.TimeoutExpired: pass
            self.old_engine.close(now=True)
        for _ in range(20):                                                  # helpers that were just ended still hold files for a moment
            shutil.rmtree(top, ignore_errors=True)
            if not top.exists(): break
            time.sleep(.15)
        else: self.prefs["delete"] = [*self.prefs.get("delete", []), top.name]
        self.save()

    def _delete_rest(self):
        """work that should have gone with the last window but was held open"""
        L = [n for n in self.prefs.pop("delete", []) if len(n) == 12 and n.isalnum()]
        for n in L: shutil.rmtree(DATA / "projects" / n, ignore_errors=True)
        left = [n for n in L if (DATA / "projects" / n).exists()]
        if left: self.prefs["delete"] = left
        if L: self.save()

    def _moved(self):
        if self.player.following: return
        self.hereChanged.emit(); self.save_timer.start(); s = self._flip()
        if s != getattr(self, "_flip_was", None): self._flip_was = s; self.previewsChanged.emit()

    def save(self):
        try:
            if self.info:
                self.prefs["last_video"] = self.path; self.project["position"] = self.player.target
                write_json(self.dir / "project.json", self.project)
            write_json(DATA / "app.json", self.prefs)
        except OSError as e: self.notice("save", f"The project can't be saved ({e.strerror}). Check the free space on {DATA.drive or 'the disk'}.")
        else:
            if "save" in self.notices: self.dismiss("save")

    # ---- the background look at the file
    def _scanned(self, p, m):
        if p is not self.scan: return
        e = m["event"]
        if e == "index":
            import numpy as np
            pts = np.load(self.dir / "index.npy", mmap_mode="r"); self.index.pts, self.index.frames = pts, len(pts)
            if len(pts) != self.info["frames"]: self.info["frames"] = len(pts); self.player.resize(len(pts)); self.changed.emit(); self.settingsChanged.emit()
            self.player.left.cache.clear(); self.player.refresh()               # (pictures so far were found with estimated numbers)
        elif e == "timing":
            if self.src == self.path: self._fields(grid=m["grid"], holes=m["holes"], even=m["even"] or None, fields=m.get("fields") or None)
        elif e == "interlaced":
            self._fields(share=m["share"], order=m["order"]); x = m["share"] or 0; own = self.kind.get("deinterlace"); self.keysChanged.emit()
            used = self._used(); gaps, even, two = self.kind.get("holes"), self.kind.get("even"), self.kind.get("fields")
            if (gaps or even or two) and self.kind.get("grid"):
                if used:
                    if gaps or even:
                        self.notice("timing", "Uneven frame rate: the finished video will drift out of sync with its sound." if even
                                    else f"{gaps} missing frame{'s' * (gaps != 1)}: the finished video will run ahead of its sound.")
                else:
                    self._fields(fill=True)
                    if self._gap_text(): self.notice("timing", self._gap_text())
                    if not (x > .5 and not own): QTimer.singleShot(0, lambda p=self.path: self.path == p and self.src == p and self._again())
            if x > .5 and not own:
                if used:
                    self._fields(deinterlace="off"); own = "off"               # work that is there already stays as it is
                else:
                    def again(p=self.path):
                        if self.path != p or self.src != p: return
                        fps = 2 * float(Fraction(self.kind["grid"]["fps"]) if self.kind.get("fill") else self.info["fps"])
                        self._again(f"Interlaced video: deinterlaced to {fps:.4g} fps. Change it in the settings.")
                    QTimer.singleShot(0, again)
            if own == "off" and x > .5: self.notice("interlaced", "Interlaced video: moving edges will look like combs. Turn on Deinterlacing in the settings.")
            elif .2 < x <= .5 and not own:
                self.notice("interlaced", "Parts look interlaced. If moving edges look like combs, turn on Deinterlacing in the settings.")
        elif e == "jump":
            self.clock_jump = self.scan_failed = True; self.settingsChanged.emit()
            self.notice("scan", f"The timing of this video jumps at {time_label(m['at'])}, probably because two recordings were joined. It can't be upscaled like this. Open the original recordings instead.")
        elif e == "scanning": self.cut_part = m["part"]
        elif e == "cuts": self.cuts = m["cuts"]
        elif e == "faces": 
            self.faces += m["faces"]; self.scan_part = m["done"] / max(1, m["total"])
            if not self.spot_timer.isActive(): self.spot_timer.start()
        elif e == "scanned": self.scanned = True; self._find_spots()
        elif e == "failed" and m.get("faces"):
            self.scan_failed = True
            self.notice("scan", ("Face detection" if MAC else "Windows' face detection") + f" didn't work, so this video can't be rendered. Details are in {self.dir / 'analyse.log'}." + ("" if MAC else " On Windows N, install the Media Feature Pack."))
        elif e == "failed" and self.kind.get("grid") and not self.kind.get("fill") and self._used():
            self.scan_failed = True
            self.notice("scan", "Part of this video may be damaged. Previews still work where it can be read. To render it, close Heimdall, choose Delete work and open the video again.")
        elif e == "failed" and self.kind.get("grid") and not self.kind.get("fill"):
            self._fields(fill=True, damaged=True); QTimer.singleShot(0, lambda p=self.src: self.src == p and self._again())
        elif e == "failed" or e == "ended" and not self.scanned and not self.scan_failed:
            self.scan_failed = True
            self.notice("scan", "Part of this video couldn't be analyzed, so it may be damaged. Previews still work where it can be read.")

    def scan_text(self):
        if self.scanned: return ""
        if self.scan_part is not None: return f"Looking for faces... {self.scan_part:.0%}"
        return "Looking for scene changes..." + (f" {self.cut_part:.0%}" if self.cut_part else "")

    # ---- spots to check
    def _find_spots(self):
        """from the first look at the file, then from the render's own closer look, plus the user's marks"""
        import bisect
        out, n = [], self.info["frames"]; E = [0] + [c for c in self.cuts or [] if 0 < c < n] + [n]; hi = self.value("face_limit")[1]
        G = {}; R = self.render.found()
        for f, px, tilt, votes in self.faces:
            k = bisect.bisect_right(E, f) - 1; kind = "Small face" if px < hi else "Tilted face" if tilt is not None and abs(tilt) >= 35 and px <= 210 else None
            if kind and 0 <= k < len(E) - 1: G.setdefault((k, kind), []).append((f, votes))
        for (k, kind), L in G.items():
            if sum(v for _, v in L) < 2: continue                             # a single hit is mostly a false alarm
            lo, b = max(E[k], min(f for f, _ in L) - 30), min(E[k + 1], max(f for f, _ in L) + 30)
            if kind == "Small face" or not any(x <= lo < y for x, y, _, _ in R): out.append((lo, b, kind))
        for _, _, T, M in R:
            out += [(a, b + 1, "Tilted face") for a, b in T]
            for f in sorted(M):
                if out and out[-1][2] == "Missed face" and f - out[-1][1] < 100: out[-1] = (out[-1][0], f + 1, "Missed face")
                else: out.append((f, f + 1, "Missed face"))
        out += [(f, f + 1, "Marked") for f in self.project.get("to_fix", [])]; gap = float(self.info["fps"]); S2 = []
        for lo, b, kind in sorted(out):
            if S2 and lo <= S2[-1]["hi"] + gap: S2[-1]["hi"] = max(S2[-1]["hi"], b); S2[-1]["kinds"] += [kind] if kind not in S2[-1]["kinds"] else []
            else: S2.append(dict(lo=lo, hi=b, kinds=[kind]))
        S2 = [dict(lo=s["lo"], hi=s["hi"], text=", ".join(s["kinds"])) for s in S2]
        if S2 != self.spots: self.spots = S2; self.spotsChanged.emit()

    def _spot(self):
        f = self.player.target; i = next((i for i, s in enumerate(self.spots) if s["lo"] <= f < s["hi"]), -1); n = len(self.spots)
        return dict(count=n, pos=i + 1, text=f"{i + 1} of {n}: {self.spots[i]['text']}" if i >= 0 else f"{n} spot{'' if n == 1 else 's'} to check")

    spotInfo = Property("QVariantMap", lambda s: s._spot() if s.info else dict(count=0, pos=0, text=""), notify=hereChanged)
    def _spot_marks(self):
        """for the timeline: at most one mark per 400th of the video"""
        n = max(1, self.info["frames"]) if self.info else 1; out, was = [], -1
        for s in self.spots:
            if (k := s["lo"] * 400 // n) != was: out.append(dict(lo=s["lo"])); was = k
        return out

    spotList = Property("QVariantList", _spot_marks, notify=spotsChanged)

    @Slot(int)
    def nextSpot(self, step):
        f = self.player.target; L = [s["lo"] for s in self.spots if (s["lo"] > f if step > 0 else s["lo"] < f)]
        if self.spots: self.player.goto((L[0] if step > 0 else L[-1]) if L else self.spots[0 if step > 0 else -1]["lo"])

    @Slot()
    def markSpot(self):
        """remember the frame on screen for later; again at the same place: forget it"""
        f, L = self.player.target, self.project.setdefault("to_fix", []); near = [x for x in L if abs(x - f) < float(self.info["fps"])]
        self.project["to_fix"] = sorted([x for x in L if x not in near] + ([] if near else [f])); self.save(); self._find_spots(); self.spotsChanged.emit()

    marked = Property(bool, lambda s: bool(s.info) and any(abs(x - s.player.target) < float(s.info["fps"])
                                                           for x in s.project.get("to_fix", [])), notify=hereChanged)

    # ---- thumbnails: a few small pictures, kept on disk
    thumbCount = Property(int, lambda s: s.THUMBS, constant=True)
    thumbList = Property("QVariantList", lambda s: [s.thumbs.get(i, "") for i in range(s.THUMBS)], notify=thumbsChanged)

    def _make_thumbs(self):
        n, d, clip, total, serial = self.THUMBS, self.dir / "thumbs", self.clip, self.info["frames"], self.serial; ar = self.info["w"] / self.info["h"]

        def run():
            import av, deinterlace
            from PySide6.QtGui import QImage
            c = None
            try:
                d.mkdir(exist_ok=True)
                for i in range(n):
                    f = d / f"{i}.jpg"
                    if not f.exists():
                        c = c or av.open(clip.path); v = c.streams.video[0]
                        t = clip.index.pts_of(int(total * (i + .5) / n)); g = next(deinterlace.frames_at(c, v, t, t))
                        h = 108; w = round(h * ar / 4) * 4
                        a = g.reformat(width=w, height=h, format="rgb24", src_colorspace=deinterlace.matrix(g)).to_ndarray().tobytes()
                        QImage(a, w, h, w * 3, QImage.Format.Format_RGB888).save(str(f), "JPG", 88)
                    if self.serial != serial: return
                    self.thumbReady.emit(serial, i)
            except Exception as e: print("thumbnails:", repr(e), file=sys.stderr)
            finally:
                if c: c.close()
        threading.Thread(target=run, daemon=True).start()

    def _thumb(self, serial, i):
        if serial == self.serial: self.thumbs[i] = QUrl.fromLocalFile(str(self.dir / "thumbs" / f"{i}.jpg")).toString(); self.thumbsChanged.emit()

    # ============================================================ notices: short sentences above the video
    noticeList = Property("QVariantList", lambda s: [dict(key=k, text=t) for k, t in s.notices.items()], notify=noticesChanged)

    def notice(self, key, text):
        self.notices[key] = text; self.noticesChanged.emit()

    @Slot(str)
    def dismiss(self, key):
        if self.notices.pop(key, None): self.noticesChanged.emit()

    # ============================================================ settings
    def _tape(self): return self.mode != "off" or (self.kind.get("share") or 0) > .2
    basicKeys = Property("QStringList", lambda s: ["ai_size", "output"] + ["deinterlace"] * s._tape() + ["small_faces", "detail", "grain", "steady", "skip"], notify=keysChanged)
    advancedKeys = Property("QStringList", lambda s: ["format", "crf", "tilted", "face_limit", "match",
                                                      "deblock"] + ["deinterlace"] * (not s._tape()), notify=keysChanged)

    def source(self): return (self.info["w"], self.info["h"]) if self.info else None

    def skips(self): return self.value("skip") == "on"

    def learned(self): return self.learned_all.get(self.gpu["name"], [])

    def sizes(self):
        if not self.info: return []
        k = (self.info["w"], self.info["h"], self.limit(), self.skips(), self.gpu["name"])         # (asked for several times per shown frame)
        if self._sizes[0] != k: self._sizes = k, S.size_options(*k[:3], self.learned(), skip=k[3])
        return self._sizes[1]

    # ---- the memory limit: belongs to the card, not to one video
    def limit(self):
        lo, hi = S.limit_range(self.gpu["total"]); v = self.prefs.get("limit_gb", {}).get(self.gpu["name"])
        return min(hi, max(lo, v if v is not None else S.default_limit(self.gpu["name"], self.gpu["total"])))

    @Slot(float)
    def setLimit(self, gb):
        if self.render.busy(): return
        lo, hi = S.limit_range(self.gpu["total"]); gb = min(hi, max(lo, round(gb, 1))); own = self.prefs.setdefault("limit_gb", {})
        d = S.default_limit(self.gpu["name"], self.gpu["total"])
        if abs(gb - d) < 0.15: gb = d
        if gb == self.limit(): return
        if gb == d: own.pop(self.gpu["name"], None)
        else: own[self.gpu["name"]] = gb
        self._settings_moved()

    def _limit_info(self):
        if not self.gpu["total"]: return dict(ok=False)
        lo, hi = S.limit_range(self.gpu["total"]); d, v = S.default_limit(self.gpu["name"], self.gpu["total"]), self.limit()
        e = self.value("ai_size") if self.info else None
        return dict(ok=hi > lo, low=lo, high=hi, start=d, value=v, total=self.gpu["total"], need=self.peak(e) if e else 0.0, changed=v != d, over=v > d,
                    text=f"{v:.1f} GB" + (" (suggested)" if v == d else ""))
    limitInfo = Property("QVariantMap", _limit_info, notify=settingsChanged)

    def outputs(self):
        e = self.value("ai_size"); return [list(x) for x in S.output_options(self.info["w"], self.info["h"], e)] if e else []

    def value(self, key):
        """what is in force: the user's own choice if it is still possible, else the automatic one"""
        own = self.project.get("settings", {}).get(key)
        if key == "ai_size":
            L = [[o["w"], o["h"]] for o in self.sizes() if o["fits"]]; return own if own in L else L[0] if L else None
        if key == "output": L = self.outputs(); return own if own in L else L[0] if L else None
        if key == "deinterlace": return self.mode
        if key == "crf": L, d = CRF[self.value("format")]; return own if own in L else d
        return AUTO[key] if own is None else own

    def options(self, key):
        """[(value, text, can be picked)]"""
        if key == "ai_size":
            return [([o["w"], o["h"]], f"{o['w']}x{o['h']}" + " (suggested)" * o["suggested"], o["fits"]) for o in sorted(self.sizes(), key=lambda o: o["w"])]
        if key == "output": L = self.outputs(); return [(x, f"{x[0]}x{x[1]}" + " (suggested)" * (x == L[0]), True) for x in sorted(L)]
        if key == "deinterlace":
            f = float(self.info["fps"]) / (2 if self.mode == "double" else 1)
            return [("double", f"Full motion, {2 * f:.4g} fps", True), ("same", f"Normal, {f:.4g} fps", True), ("off", "Off", True)]
        if key == "crf": L, d = CRF[self.value("format")]; return [(c, f"{c} (suggested)" if c == d else str(c), True) for c in L]
        return [(v, t, True) for v, t in CHOICES[key]]

    def _size_notes(self):
        """what holds for several sizes of the list, said once above it"""
        L = self.sizes(); low = [o for o in L if o["fits"] and o["low_scale"]]; m = max(low, key=lambda o: o["w"], default=None)
        return (f" {m['w']}x{m['h']}{' and smaller' * (len(low) > 1)} may look rough." if low else "") + (" The gray ones don't fit the memory limit." if any(not o["fits"] for o in L) else "")

    @Slot(str, result="QVariantMap")
    def setting(self, key):
        label, text = HELP[key]; text += self._size_notes() if key == "ai_size" else ""
        if not self.info: return dict(label=label, help=text, text="", changed=False, options=[], index=0)
        v, L = self.value(key), self.options(key); i = next((i for i, o in enumerate(L) if o[0] == v and o[2]), 0)
        return dict(label=label, help=text, text=L[i][1] if L and L[i][2] else "Doesn't fit", changed=key in self.project["settings"] or (key == "deinterlace" and self._own_fields()),
                    options=[dict(text=t, ok=ok) for _, t, ok in L], index=i)

    @Slot(str, int)
    def choose(self, key, i):
        L = self.options(key) if self.info else []
        if not 0 <= i < len(L): return
        v, _, ok = L[i]; own = self.project["settings"]
        if not ok or self.render.locked: return
        if key == "deinterlace": self._deinterlace(v); return
        own.pop(key, None)
        if v != self.value(key): own[key] = v
        if key == "format": own.pop("crf", None)
        if key == "ai_size" and own.get("output") not in self.outputs(): own.pop("output", None)
        self._settings_moved()

    def _auto_fields(self): return "double" if (self.kind.get("share") or 0) > .5 else "off"
    def _own_fields(self): return self.mode != self._auto_fields()

    def _deinterlace(self, mode):
        if mode == self.mode: return True
        if self.job or self.fixer.state or self.fixer.p or self.project.get("review"):
            self.notice("engine", "Finish or cancel the current step first."); return False
        self._fields(deinterlace=None if mode == self._auto_fields() else mode); self._again(); return True

    @Slot()
    def resetSettings(self):
        if self.render.locked: return
        if self._own_fields() and not self._deinterlace(self._auto_fields()): return
        self.project["settings"] = {}; self.prefs.get("limit_gb", {}).pop(self.gpu["name"], None); self._settings_moved()

    def _check_size(self):
        t = None
        if self.info and S.card_status(self.gpu["name"], self.gpu["total"])[0] in ("ok", "untested"):
            t = S.too_large(*self.source(), self.limit(), self.skips(), S.limit_range(self.gpu["total"])[1])
        if t == self.notices.get("size"): return
        if t: self.notice("size", t)
        else: self.dismiss("size")

    def _settings_moved(self):
        self._check_size(); self._find_spots()
        self.save_timer.start(); self.settingsChanged.emit(); self._flip_was = self._flip(); self.previewsChanged.emit(); self.player.refresh()

    # ---- only a part of the video
    def part(self):
        """[first, end) of what "Render" makes"""
        n = self.info["frames"]; r = self.project.get("part")
        if not r: return 0, n
        lo = max(0, min(r[0], n - 1)); hi = max(lo + 1, min(r[1], n)); return lo, hi

    @Slot(int)
    def setPart(self, side):
        """the part starts (-1) or ends (1) at the frame on screen; 0: the whole video again"""
        if not self.info or self.render.locked: return
        n, f = self.info["frames"], self.player.target; lo, hi = self.part()
        if side < 0: lo = min(f, n - 1); hi = hi if hi > lo else n
        elif side > 0: hi = f + 1; lo = lo if lo < hi else 0
        if not side or hi - lo >= n: self.project.pop("part", None)
        else: self.project["part"] = [lo, hi]
        self.save_timer.start(); self.settingsChanged.emit(); self.previewsChanged.emit()

    def _part_times(self):
        """where the part starts and ends, with hundredths if it is shorter than 10 seconds"""
        fps = float(self.info["fps"]); lo, hi = self.part(); return [time_label(f / fps, self._seconds() >= 3600, hi - lo < 10 * fps) for f in (lo, hi)]

    def part_name(self):
        lo, hi = self.part(); return "" if hi - lo >= self.info["frames"] else " " + "-".join(self._part_times()).replace(":", ".")

    def _part_info(self):
        if not self.info: return dict(on=False, lo=0, hi=1, text="")
        lo, hi = self.part(); on = hi - lo < self.info["frames"]; return dict(on=on, lo=lo, hi=hi, text=" to ".join(self._part_times()) if on else "")

    partInfo = Property("QVariantMap", _part_info, notify=settingsChanged)

    def speed(self, size, skip):
        """(milliseconds per frame of the open video at this size, measured?)"""
        return S.ms_per_frame(*size, self.gpu["name"], self.learned(), skip, S.resident(*size, self.limit(), self.learned(), self.source(), skip))

    def peak(self, size): return S.peak_gb(*size, self.limit(), self.learned(), self.source(), self.skips())

    def _time(self):
        e = self.value("ai_size") if self.info else None
        if not e: return ""
        ms, real = self.speed(e, self.skips())
        return S.time_text(ms * (self.part()[1] - self.part()[0]) / 1000, real) + ("" if real else " (est.)")

    def _memory(self):
        e = self.value("ai_size") if self.info else None
        return f"{self.peak(e):.1f} of {self.gpu['total']:.0f} GB" if e else ""

    def file_gb(self):
        """the largest the finished video can get"""
        w, h = self.value("output"); f = self.value("format")
        return (self.part()[1] - self.part()[0]) * w * h * BITS[f] * 2 ** (-(self.value("crf") - CRF[f][1]) / 6) / 8 / 2 ** 30

    def _disk(self):
        if not self.info or not self.value("output"): return ""
        n = 2 * self.file_gb(); return f"Up to {n:.0f} GB" if n >= 1.5 else "Up to 1 GB"

    diskText = Property(str, _disk, notify=settingsChanged)
    renderTime = Property(str, _time, notify=settingsChanged)
    memoryText = Property(str, _memory, notify=settingsChanged)
    anyChanged = Property(bool, lambda s: bool(s.project.get("settings") or s.limit() != S.default_limit(s.gpu["name"], s.gpu["total"])
                                               or (s.info and s._own_fields())), notify=settingsChanged)
    canPreview = Property(bool, lambda s: bool(s.info and not s.clock_jump and s.value("ai_size")), notify=settingsChanged)

    # ============================================================ building the kernels before they are needed
    def _build_key(self):
        """[source, AI size, output size] of the open video (and "skip" if frames are skipped), else of the last one, else of a usual 640x480 one"""
        if self.info:
            e = self.value("ai_size"); return [list(self.source()), e, self.value("output")] + ["skip"] * self.skips() if e else None
        k = self.prefs.get("last_key")
        if k and S.fits(*k[1], self.limit(), k[0], "skip" in k): return k
        o = next((o for o in S.size_options(640, 480, self.limit(), self.learned()) if o["fits"]), None)
        return [[640, 480], [o["w"], o["h"]], list(S.output_options(640, 480, [o["w"], o["h"]])[0])] if o else None

    def _built(self):
        """the sizes whose kernels are there and up to date"""
        b = self.prefs.get("built") or {}
        return [x for k in b.get("sizes", []) for x in (k, k[:3])] if b.get("state") == self.kernel_state and file_count(KERNELS) >= b.get("files", 1) else []

    def _build(self):
        """on startup and when a video is opened: build what is missing or stale, then give the GPU memory back"""
        if MAC or self.build or self.job or self.render.busy() or not self.gpu["total"]: return
        if self.kernel_state is None: self.build_timer.start(500); return
        k = self._build_key()
        if not k: return
        if self.info and self.prefs.get("last_key") != k: self.prefs["last_key"] = k; self.save_timer.start()
        if k in self._built() or str(k) in self.build_skip: return
        self.gpu = read_gpu(); need = S.peak_gb(*k[1], self.limit(), self.learned(), k[0], "skip" in k); own = self.engine is None
        if own and need > self.gpu["free"] + 0.8: self.build_timer.start(60000); return          # something else is using the card: not now
        if own: self._start_engine(low=True)
        self.unload_timer.stop(); self.build_count = getattr(self, "build_count", 0) + 1
        self.build = dict(id=f"build.{self.build_count}", key=k, own=own, part=-1.0)
        st = {x: AUTO[x] for x in PREVIEW_KEYS}; st.update(steady="on", output=k[2], skip="on" if "skip" in k else "off")
        self.engine.send(cmd="build", id=self.build["id"], source=k[0], sizes=[k[1]], settings=st,
                         memory_gb=S.hard_cap(self.gpu["name"], self.gpu["total"], self.limit()), work=str(DATA / "build"),
                         learned=self.learned())
        self.buildChanged.emit()

    def _build_event(self, m):
        e, b = m["event"], self.build
        if e == "progress":
            if not self.loaded and m["stage"] != "starting": self.loaded = True; self.engineChanged.emit()
            if m["stage"] == "optimizing": b["part"] = m["done"] / m["total"]; self.buildChanged.emit()
        elif e in ("built", "error", "cancelled"):
            if e == "built":
                sizes = self._built()
                others = [x for i, x in enumerate(sizes) if x != b["key"] and x not in sizes[:i]]
                self.prefs["built"] = dict(state=self.kernel_state, files=m["kernels"], sizes=others[-40:] + [b["key"]])
                self.save()
            else: self.build_skip.add(str(b["key"])); self.engine.note("background build:", m)
            self.build = None; self.buildChanged.emit(); self.unload_timer.start()
            if self._build_key() in self._built() + [b["key"]] or e != "built":
                if b["own"]: self.unload()
            else: self._build()

    buildText = Property(str, lambda s: "" if not s.build else "Optimizing for your hardware in the background..." + (f" {s.build['part']:.0%}" if s.build["part"] >= 0 else ""), notify=buildChanged)

    def _start_engine(self, low=False):
        self.engine = Process([ROOT / "gui" / "engine.py", DATA], DATA / "engine.log", low=low); self.engine.message.connect(self._engine)

    # ============================================================ previews
    def _signature(self):
        """(skipping only when it is on: previews from before the setting existed still count as made with today's settings)"""
        return dict(size=self.value("ai_size"), output=self.value("output"), **{k: self.value(k) for k in PREVIEW_KEYS if k != "skip" or self.skips()})

    def _covering(self, f):
        new = self.project.get("review")                                    # only the new and the earlier video then
        return [p for p in ([] if new else self.project.get("previews", []) + self.render.older) + self.render.parts if p["lo"] <= f < p["hi"]]

    def _shown(self, f):
        """what the player shows at frame f, and what a render puts there: the preview or fix made or picked last, else a part of a render"""
        L = self._covering(f); P = [p for p in L if self.own(p) and self.live(p)]
        if P: return max(reversed(P), key=lambda p: p.get("pick", 0))
        return next((p for p in L if p["file"] == self.project.get("picked")), L[-1] if L else None)

    def own(self, p):
        """a preview or a fix, not a part of a render"""
        return not Path(p["file"]).is_absolute()

    def live(self, p):
        """not passed over for the rendered video, while that is there"""
        return not self._undone(p) and not (p.get("hidden") and self._rendered(p))

    def _undone(self, p): return bool(p.get("fix")) and any(x["id"] == p["fix"] and x["undo"] for x in self.fixer.fixes)

    def _rendered(self, p):
        """is every frame of this preview in a finished part?"""
        end = p["lo"]                                                          # (a render that was paused has several parts in a row)
        for q in sorted(self.render.older + self.render.parts, key=lambda q: q["lo"]):
            if q["lo"] <= end: end = max(end, q["hi"])
        return end >= p["hi"]

    def _passed(self, f):
        """what is passed over for the rendered video at frame f: the previews there and, where one is in that video already, what lies under it"""
        L = [q for q in self._covering(f) if self.own(q)]; inside = {x["preview"]: x["pick"] for x in self.fixer.fixes if x.get("preview") and not x["undo"]}
        return L + [p for q in L if q["file"] in inside and inside[q["file"]] == q.get("pick", 0) for p in self.project["previews"]
                    if p.get("pick", 0) < q.get("pick", 0) and p["lo"] < q["hi"] and p["hi"] > q["lo"]]

    def _versions(self, f):
        """what can be switched to at frame f. The rendered video only once it has every frame of the previews it would replace"""
        s = self._shown(f); L = [p for p in self._covering(f) if p is s or not self._undone(p)]
        if s and self.own(s) and not all(self._rendered(p) or self._undone(p) for p in self._passed(f)): L = [p for p in L if self.own(p)]
        return L

    def next_pick(self): n = self.project["picks"] = self.project.get("picks", 0) + 1; return n

    def _preview_clip(self, f):
        p = self._shown(f)
        if p is None: return None
        c = self.clips.get(p["file"])
        if c is None:
            try: i = media.probe(self.dir / p["file"])
            except Exception: return None
            c = self.clips[p["file"]] = media.Clip(self.dir / p["file"],
                                                   media.Index(i["t0"], i["tb"], media.Fraction(*p["fps"]), p["hi"] - p["first"]),
                                                   p["first"])
        return c, p["lo"], p["hi"] - 1

    def _parts_moved(self):
        if self.info: self._find_spots(); self._flip_was = self._flip(); self.previewsChanged.emit(); self.player.refresh()

    def _pick(self, name):
        p = next((p for p in self.project["previews"] if p["file"] == name), None)
        if p: p["pick"] = self.next_pick(); p.pop("hidden", None)
        else:
            self.project["picked"] = name
            for q in self._passed(self.player.target) if name else []: q["hidden"] = True
        self.save_timer.start(); self._flip_was = self._flip(); self.previewsChanged.emit()

    def _flip(self):
        p = self._shown(self.player.target) if self.info else None
        if p is None: return dict(count=0, pos=0, text="", own=False)
        L = self._versions(self.player.target); return dict(count=len(L), pos=L.index(p) + 1, text=p["label"], own=self.own(p) and not p.get("fix"))

    def _marks(self):
        out = []
        for p in sorted(self.project.get("previews", []) + self.render.older + self.render.parts, key=lambda p: p["lo"]):
            if out and p["lo"] <= out[-1]["hi"]: out[-1]["hi"] = max(out[-1]["hi"], p["hi"])
            else: out.append(dict(lo=p["lo"], hi=p["hi"]))
        return out

    flipInfo = Property("QVariantMap", _flip, notify=previewsChanged)
    marks = Property("QVariantList", _marks, notify=previewsChanged)

    @Slot(int)
    def flip(self, step):
        L, s = self._versions(self.player.target), self._flip()
        if len(L) < 2: return
        self._pick(L[(s["pos"] - 1 + step) % len(L)]["file"])
        if self.player.playing: self.player._restart(self.player.target)
        else: self.player.refresh()

    @Slot()
    def removePreview(self):
        """forget the preview on screen"""
        p = self._shown(self.player.target) if self.info else None
        if p is None or not self.own(p) or p.get("fix") or self.job or self.render.busy() or self.fixer.state or self.fixer.p: return
        self.project["previews"].remove(p); self.clips.pop(p["file"], None); self.fixer._delete(self.dir / p["file"])
        self._parts_moved(); self.save()

    def _render_hint(self):
        """on the Render button: which part, and what goes in as it is"""
        if not self.info: return ""
        lo, hi = self.part(); F = [x["version"] == "preview" for x in self.fixer.fixes if not x["undo"] and not x.get("preview") and not self.fixer.off(x) and x["lo"] < hi and x["hi"] > lo]; k = F.count(False)
        n = len(self.fixer.edits(self._signature(), lo, hi)) + F.count(True)
        L = [f"{c} {w}{'' if c == 1 else p}" for c, w, p in ((n, "preview", "s"), (k, "fix", "es")) if c]
        return "\n".join([x for x in (self._part_info()["text"], "Includes " + " and ".join(L) if L else "") if x])

    renderHint = Property(str, _render_hint, notify=previewsChanged)

    def _label(self, size):
        """what tells this preview from the others: its AI size and the settings that differ from automatic"""
        own = [f"{HELP[k][0]}: {next(n for x, n in CHOICES[k] if x == self.value(k))}" for k in PREVIEW_KEYS if self.value(k) != AUTO[k]]
        return ", ".join(["%dx%d" % tuple(size)] + own)

    @Slot(int)
    def preview(self, seconds):
        """0 = the frame under the playhead"""
        if self.job or self.render.busy() or self.fixer.p or self.fixer.state or not self.canPreview: return
        if self.index.pts is None: self.notice("engine", "Still reading the file. Try again in a moment."); return
        self._preview(self.player.target, 1 if seconds == 0 else round(seconds * float(self.info["fps"])))

    def _preview(self, start, n, then=None, asked=None):
        """frames [start, start + n); then(ok): called when it is finished, was cancelled or failed; asked: other settings than today's"""
        st = dict(asked or self._signature()); sizes = [tuple(st["size"])]
        while len(sizes) < 4 and (s := S.step_down(*sizes[-1], self.info["w"], self.info["h"])): sizes.append(s)
        k = self.project["count"] = self.project.get("count", 0) + 1
        name = f"preview_{k:04d}.mp4"
        self._begin_job(sizes[0], then, file=name, label=self._label(sizes[0]), asked=dict(st)); st.pop("size")
        self.engine.send(cmd="preview", id=self.job["id"], file=self.src, index=str(self.dir / "index.npy"), cuts=self.cuts, start=start, frames=n,
                         memory_gb=S.hard_cap(self.gpu["name"], self.gpu["total"], self.limit()),
                         sizes=sizes, settings=st, crf=10, work=str(self.dir / "work"), out=str(self.dir / name), learned=self.learned())

    def _engine_job(self, m, size, then):
        """another command for the engine; then(ok, its last message)"""
        self._begin_job(tuple(size), then)
        self.engine.send(id=self.job["id"], learned=self.learned(), memory_gb=S.hard_cap(self.gpu["name"], self.gpu["total"], self.limit()), **m)

    def _begin_job(self, size, then, **kw):
        """the job on screen, and an engine that is ready for it"""
        self.dismiss("engine"); self.player.pause(); self.unload_timer.stop(); self.jobs = getattr(self, "jobs", 0) + 1
        self.job = dict(kw, id=f"{self.serial}.{self.jobs}", stage="starting", done=0, total=0, serial=self.serial, opt=False,
                        cold=self.engine is None or self.build is not None, build=None, src=self.source(), then=then)
        swapped = False
        if self.build:                                                # the preview goes first; kernels that are done stay done
            b, self.build = self.build, None; self.buildChanged.emit(); self.build_timer.stop()
            if tuple(b["key"][1]) == size: self.job["build"] = b["id"]; self.engine.send(cmd="cancel", id=b["id"])
            else: self.engine.close(now=True); self.engine, self.loaded, swapped = None, False, True
        if self.engine is None:
            g = read_gpu(); need = self.peak(size); swapped = swapped or bool(self.old_engine and self.old_engine.p.poll() is None)      # our own, still closing
            if need > g["free"] + 0.8 and not swapped:       # (Windows can move the desktop's own memory aside, not a game's)
                self.notice("engine", f"Other programs are using {g['total'] - g['free']:.1f} GB of {'' if MAC else 'GPU '}memory. Close some if this preview is slow.")
            self._start_engine()
        self.jobChanged.emit(); self.engineChanged.emit()

    @Slot()
    def cancel(self):
        if self.job and self.engine: self.job["stage"] = "cancelling"; self.engine.send(cmd="cancel", id=self.job["id"]); self.jobChanged.emit()

    STAGES = dict(starting="Loading model...", looking="Finding the start of this scene...", faces="Looking for faces...", upscaling="Upscaling...",
                  optimizing="Optimizing for your hardware...", versions="Making the versions...", upright="Fixing faces...", cancelling="Canceling...")

    def _job(self):
        j = self.job
        if not j: return dict(busy=False, text="", small="", part=-1.0)
        opt = j["opt"] and j["stage"] in ("starting", "upscaling")
        part = j["opt_part"] if opt else j["done"] / j["total"] if j["stage"] in ("upscaling", "versions") and j["total"] else -1.0
        return dict(busy=True, text=self.STAGES["optimizing" if opt else j["stage"]],
                    small="This only happens once per video size" if opt else "", part=float(part))

    jobInfo = Property("QVariantMap", _job, notify=jobChanged)
    engineLoaded = Property(bool, lambda s: s.loaded and s.engine is not None, notify=engineChanged)

    def _engine(self, p, m):
        if p is not self.engine: return
        e, j = m["event"], self.job
        if e == "ended":
            self.engine, self.loaded = None, False
            if self.build: self.build_skip.add(str(self.build["key"])); self.build = None; self.buildChanged.emit()
            if j and j["serial"] == self.serial: self.notice("engine", f"The model stopped unexpectedly. Try again. Details are in {DATA / 'engine.log'}.")
            if j: self._end_job()
            self.engineChanged.emit(); return
        if e == "note" and m["kind"] == "no_neural":                                # a Mac: once per window
            if not self.told: self.told = True; self.notice("no_neural", NO_NEURAL)
            return
        if self.build and m.get("id") == self.build["id"]: self._build_event(m); return
        if j and j["build"] and m.get("id") == j["build"]:
            if e == "progress" and m["stage"] == "optimizing": m["id"] = j["id"]
            else: return
        if j is None or m.get("id") != j["id"]: return
        if e == "progress":
            if m["stage"] == "optimizing": j.update(opt=True, opt_part=m["done"] / m["total"], opt_t=time.time())
            elif j["stage"] != "cancelling":
                if j["opt"] and m["done"] > 24 and time.time() - j["opt_t"] > 3: j["opt"] = False
                j.update(stage=m["stage"], done=m["done"], total=m["total"])
                if m["stage"] != "starting" and not self.loaded: self.loaded = True; self.engineChanged.emit()
            self.jobChanged.emit()
        elif e == "note" and j["serial"] == self.serial:                               # (not of a video that was open before)
            if m["kind"] == "stepped_down": self.notice("engine", "{}x{} is over the memory limit, so this preview is {}x{}.".format(*m["size"], *m["next"]))
            elif m["kind"] == "no_span": self.notice("engine", "The SPAN model is missing, so small faces are only enlarged.")
        elif e == "preview_done":
            self._learn(m)
            if j["serial"] == self.serial:
                label = ", ".join(["%dx%d" % tuple(m["size"])] + j["label"].split(", ")[1:])
                self.project["previews"].append(dict(file=j["file"], first=m["first"], lo=m["lo"], hi=m["hi"], fps=m["fps"], size=m["size"], asked=j["asked"], label=label,
                                                     peak_gb=m["peak_gb"], made=int(time.time())))
                self._pick(j["file"]); self.save()
                if not m["certain"]: self.notice("engine", "This scene is long, so the full render may differ slightly here.")
            self._end_job(True); self.settingsChanged.emit(); self.player.refresh()
        elif e == "fix_done": self._end_job(True, m)
        elif e in ("error", "cancelled"):
            if e == "error" and j["serial"] == self.serial: self.notice("engine", m["text"] if m["kind"] == "problem" else f"Something went wrong. Details are in {DATA / 'engine.log'}.")
            self._end_job()

    def _end_job(self, ok=False, *a):
        j, self.job = self.job, None; self.unload_timer.start(); self.jobChanged.emit()
        if j["then"] and j["serial"] == self.serial: j["then"](ok, *a)

    def _learn(self, m):
        """peak memory and speed of everything that ran, per card, kept on this PC only"""
        j_src = self.job["src"]; L = self.learned_all.setdefault(m["gpu"], []); r = S.record(m, src=j_src, full=False, frames=m["rendered"])
        # (the first run after loading is slower, one with kept frames quicker; on a Mac every preview is: a full render does two pieces at a time)
        if not MAC and not m.get("kept") and not m["optimized"] and not self.job["cold"] and m["rendered"] >= 60:
            r["ms_per_frame"] = m["ms_per_frame"]
        L.append(r); del L[:-200]; self.keep_learned()

    def keep_learned(self):
        self._sizes = None, []
        try: write_json(DATA / "measurements.json", self.learned_all)
        except OSError as e: print("measurements:", repr(e), file=sys.stderr)      # (only estimates: no reason to lose the preview)

    @Slot()
    def unload(self):
        """end the engine process: all its memory is free again"""
        self.unload_timer.stop()
        if self.build: self.build_skip.add(str(self.build["key"])); self.build = None; self.buildChanged.emit()
        if self.engine:
            p, self.engine, self.loaded = self.engine, None, False; self.unloaded = time.time(); p.send(cmd="quit"); p.close()
            self.old_engine = p; self.engineChanged.emit()
        if self.job: self._end_job()
