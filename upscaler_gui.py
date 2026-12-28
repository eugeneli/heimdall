"""The upscaler's window:  python -I -X utf8 upscaler_gui.py [VIDEO]"""
import json, os, sys
from pathlib import Path

HERE = Path(os.path.abspath(__file__)).parent; sys.dont_write_bytecode = True     # (not resolve(): keeps the launcher's short path)
LOCAL = HERE / "gui_local.json"                                  # this PC's model folders: {"RECAVSR_MODELS_DIR": "...", ...}
if (HERE / "portable").exists():                                 # the release folder: everything stays inside it (first_run.py)
    sys.path.insert(0, str(HERE))
    if sys.platform == "darwin": sys.path.insert(0, str(HERE / "mac")); import setup_mac as first_run
    else: import first_run
    first_run.portable_env()
    STARTED = False                                              # pythonw has no console: errors go to data/app.log

    def crashed(kind, e, tb):
        import traceback, time
        try:
            with open(first_run.DATA / "app.log", "a", encoding="utf8") as f: f.write(f"\n--- {time.ctime()}\n"); traceback.print_exception(kind, e, tb, file=f)
        except OSError: pass
        if not STARTED:
            if sys.platform == "darwin": import subprocess; subprocess.run(["/usr/bin/osascript", "-e", f'display alert "Heimdall could not start." message "Details are in {first_run.DATA / "app.log"}."']); return
            import ctypes; ctypes.windll.user32.MessageBoxW(None, "Heimdall couldn't start. Details are in data\\app.log.", "Heimdall", 0x10)
    sys.excepthook = crashed
if LOCAL.exists():
    for k, v in json.loads(LOCAL.read_text(encoding="utf8")).items(): os.environ.setdefault(k, v)
sys.path[:0] = [os.environ.get("UPSCALER_GUI_DEPS", str(HERE / ".gui_deps")), str(HERE / "gui")]
os.environ.setdefault("QSG_RENDER_LOOP", "basic")               # one thread draws: Python items can't deadlock with a render thread
os.environ.setdefault("QT_D3D_NO_VBLANK_THREAD", "1")           # Qt's vblank thread never fires on some PCs (virtual monitors): no picture at all
from PySide6.QtCore import QEvent, QTimer, QUrl
from PySide6.QtGui import QGuiApplication, QIcon
from PySide6.QtQml import QQmlApplicationEngine, qmlRegisterType
from PySide6.QtQuick import QQuickItem


class MacApp(QGuiApplication):
    """macOS hands over a video dropped on the Dock icon, or opened with Heimdall, as an event"""
    def event(self, e):
        if e.type() == QEvent.FileOpen and e.file(): QTimer.singleShot(0, lambda f=e.file(): self.open(f)); return True
        return super().event(e)


def build(argv):
    """the application, its App object, the QML engine and the window"""
    import app as A, player
    import ctypes
    try: ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("Heimdall")      # the taskbar shows our icon, not Python's
    except (AttributeError, OSError): pass
    if A.MAC:                                                            # else macOS sends the command line's words as files to open
        from Foundation import NSUserDefaults; NSUserDefaults.standardUserDefaults().registerDefaults_({"NSTreatUnknownArgumentsAsOpen": "NO"})
    ui = (MacApp if A.MAC else QGuiApplication)(argv); ui.setApplicationName("Heimdall")
    if not (A.MAC and (HERE / "portable").exists()): ui.setWindowIcon(QIcon(str(HERE / "gui" / "icons" / "heimdall.ico")))      # (Heimdall.app has its own)
    qmlRegisterType(player.VideoPane, "Upscaler", 1, 0, "VideoPane"); qmlRegisterType(player.Backdrop, "Upscaler", 1, 0, "Backdrop")
    a = A.App(); ui.open = a.open; e = QQmlApplicationEngine(); c = e.rootContext(); c.setContextProperty("App", a); c.setContextProperty("Player", a.player)
    c.setContextProperty("Render", a.render)
    c.setContextProperty("Fixer", a.fixer); c.setContextProperty("Loop", a.fixer.loop)
    e.load(QUrl.fromLocalFile(str(HERE / "gui" / "qml" / "Main.qml")))            # (loadData deadlocks with Python types)
    if not e.rootObjects(): raise RuntimeError("the window could not be built")
    w = e.rootObjects()[0]; a.render.window = w; P = a.player
    if A.MAC:
        from AppKit import NSAppearance, NSApplication; mac = NSApplication.sharedApplication(); mac.setAppearance_(NSAppearance.appearanceNamed_("NSAppearanceNameDarkAqua"))      # (the title bar)
        # not under a question about the open video ("Delete work" would mean the new one) or while a panel asks for a file: right after that
        wait, todo = QTimer(a), []; wait.setInterval(200)

        def look():
            if w.property("asking") or mac.modalWindow(): return wait.start()
            wait.stop(); f = todo[-1:]; todo.clear()
            if f: a.open(f[0])
        wait.timeout.connect(look); ui.open = lambda f: (todo.append(f), look())
    sides = ((P.left, w.findChild(QQuickItem, "paneLeft")), (P.right, w.findChild(QQuickItem, "paneRight")))
    for s, p in sides: s.pane = p
    P.back = w.findChild(QQuickItem, "backdrop")

    def fit():
        """decode at the size on screen (zoom included), never above the file's own size"""
        if not a.info: return
        r, new = w.devicePixelRatio(), False
        own = (a.info["raw_w"], a.info["raw_h"]), max([x["asked"]["output"] for x in a.project["previews"]] + [a.value("output") or [1920, 1080]])
        for (s, p), (ow, oh) in zip(sides, own):
            x, y = p.width() * r, p.height() * r
            if x >= 8 and y >= 8: new |= P.set_size(s, (max(8, round(min(x, ow) / 2) * 2), max(8, round(min(y, oh) / 2) * 2)))
        if new: P._restart(P.target) if P.playing else P.refresh()
    t = QTimer(a); t.setSingleShot(True); t.setInterval(60); t.timeout.connect(fit)
    for _, p in sides: p.widthChanged.connect(t.start); p.heightChanged.connect(t.start)
    a.changed.connect(t.start); a.previewsChanged.connect(t.start); w.screenChanged.connect(lambda *_: t.start())
    if ui.platformName() == "windows":                                   # our header is the title bar
        import frame; a.frame = frame.Frame(w); ui.installNativeEventFilter(a.frame)
    ui.aboutToQuit.connect(a.quit)
    return ui, a, e, w


def first():
    """one window per data folder: a second one would share its project files and the GPU. Shows the first one instead"""
    import ctypes, hashlib, app as A
    if A.MAC: global ONE; ONE = A.PM.lock(A.DATA / "window.lock"); return ONE is not None        # (macOS itself brings an open app to the front)
    U, K = ctypes.windll.user32, ctypes.WinDLL("kernel32", use_last_error=True)
    name = "Local\\upscaler_window_" + hashlib.sha1(str(A.DATA.resolve()).lower().encode()).hexdigest()[:12]
    K.CreateMutexW(None, 0, name)
    if ctypes.get_last_error() != 183: return True
    F = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)

    def look(h, _):
        b = ctypes.create_unicode_buffer(300); U.GetWindowTextW(ctypes.c_void_p(h), b, 300); c = ctypes.create_unicode_buffer(80)
        U.GetClassNameW(ctypes.c_void_p(h), c, 80)
        if c.value.startswith("Qt") and (b.value == "Heimdall" or b.value.endswith(" - Heimdall")):
            U.ShowWindow(ctypes.c_void_p(h), 9 if U.IsIconic(ctypes.c_void_p(h)) else 5); U.SetForegroundWindow(ctypes.c_void_p(h))
            return False
        return True
    U.EnumWindows(F(look), None); return False


def main():
    if not first(): return 0
    ui, a, e, w = build(sys.argv)
    import render
    # a render goes on without a window: show it
    last = a.prefs.get("last_video"); going = last and os.path.exists(last) and render.alive(a.where(last)[0])
    if len(sys.argv) > 1 or going: QTimer.singleShot(0, lambda: a.open(last if going else sys.argv[1]))
    global STARTED; STARTED = True                               # the window is up: later errors only go to the log
    return ui.exec()


if __name__ == "__main__":
    r = main(); os._exit(r)                 # everything is saved and closed by App.quit()
