"""The first start on a Mac: first_run.py with other packages, other checks, and one more step (the Neural Engine's models are built and
compiled for this Mac). The launcher (launcher/Heimdall.m) has copied the app's code and Python to ~/Library/Application Support/Heimdall
and runs this there:

    python/bin/python3 -I -X utf8 app/mac/setup_mac.py plan | run        the same messages as first_run.py, and {"ev": "share", "done", "total"}
"""
import fcntl, http.client, importlib.metadata, json, os, platform, shutil, subprocess, sys, sysconfig, types, urllib.error, urllib.request      # noqa: F401  (before msvcrt "exists")
from pathlib import Path

sys.path.insert(0, str(Path(os.path.abspath(__file__)).parents[1])); sys.dont_write_bytecode = True
sys.modules["msvcrt"] = types.SimpleNamespace(LK_NBLCK=1, locking=lambda fd, how, n: fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB))
import first_run as F
del sys.modules["msvcrt"]
from first_run import APP, DATA, MODELS, ROOT, Stop

F.PACKAGES = [("torch", "2.16.0"), ("torchvision", "0.29.2"), ("comfy-kitchen", "0.2.42"), ("av", "19.0.2"), ("numpy", "2.5.4"), ("scipy", "1.18.1"), ("safetensors", "0.8.0"),
              ("spandrel", "0.4.2"), ("opencv-python-headless", "5.1.0.95"), ("pillow", "13.0.0"), ("packaging", "26.3"), ("PySide6-Essentials", "6.12.1"), ("coremltools", "9.0"),
              *((f"pyobjc-framework-{k}", "13.1") for k in ("Cocoa", "CoreML", "Quartz", "Vision"))]
PROFILE, NEURAL_GB = MODELS / "ane" / "profile.json", 6          # what it writes last | 4 stay, the rest is needed for a moment
F.PACKAGES_GB, F.PACKAGES_ROOM, F.TORCH_INDEX = 0.35, 5, "https://pypi.org/simple"
MIN_GB, MIN_MACOS = 24, 15


def popen(*a, creationflags=0, **k): return subprocess.Popen(*a, **k)


def free_gb():
    """room as the Finder shows it: with what macOS clears away when it's needed. (No package for that is there yet, so its script tool is asked)"""
    free = shutil.disk_usage(ROOT).free / 1e9
    ask = ('ObjC.import("Foundation"); function run(a) { const r = Ref(); $.NSURL.fileURLWithPath(a[0]).getResourceValueForKeyError(r, '
           '"NSURLVolumeAvailableCapacityForImportantUsageKey", null); return r[0].js }')
    try: return max(free, int(subprocess.run(["/usr/bin/osascript", "-l", "JavaScript", "-e", ask, str(ROOT)], capture_output=True, text=True, timeout=20).stdout) / 1e9)
    except (OSError, ValueError, subprocess.SubprocessError): return free


F.free_gb = free_gb
F.subprocess = types.SimpleNamespace(**{**vars(subprocess), "Popen": popen})
tell = F.say


def say(ev, **k):
    if "text" in k: k["text"] = k["text"].replace("this PC", "this Mac").replace("data\\setup.log", str(DATA / "setup.log"))
    if ev == "ready" and not PROFILE.exists():
        if sys.argv[1:] != ["run"]: return tell("need", gb=0, packages=0, files=[], check=True)      # nothing to download: it goes on by itself
        neural()
    tell(ev, **k)


def check_mac():
    if platform.machine() != "arm64": raise Stop("Heimdall needs a Mac with an Apple chip (M1 or newer).")
    v = platform.mac_ver()[0]
    if int(v.split(".")[0]) < MIN_MACOS: raise Stop(f"Heimdall needs macOS {MIN_MACOS} or newer. This Mac has macOS {v}.")
    gb = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2 ** 30
    if gb < MIN_GB - .5: raise Stop(f"This Mac has {gb:.0f} GB of memory. Heimdall needs at least {MIN_GB} GB.")
    # room for every step that is left, the last one too: else it would stop after all the downloads
    need = (F.PACKAGES_GB * F.PACKAGES_ROOM if F.missing_packages() else 0) + sum(map(F.left, F.missing_files())) / 1e9 + (0 if PROFILE.exists() else NEURAL_GB)
    if need and F.free_gb() < need + 1: raise Stop(f"Not enough free space on this Mac: {F.free_gb():.0f} GB free, about {need + 1:.0f} GB needed.")


def neural():
    """a process of its own: it needs torch, and gives all its memory back"""
    tell("step", n=4, text="Preparing the Neural Engine"); tell("text", text="Only once, about 3 minutes")
    if F.free_gb() < NEURAL_GB: raise Stop(f"Not enough free space: {F.free_gb():.0f} GB free, about {NEURAL_GB} GB needed.")
    with open(DATA / "setup.log", "a", encoding="utf8") as log:
        p = subprocess.Popen([sys.executable, "-I", "-X", "utf8", str(APP / "mac" / "calibrate.py")], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=log, text=True)
        for l in p.stdout:
            try: tell("share", done=json.loads(l)["share"], total=1)
            except (ValueError, KeyError, TypeError): log.write(l); log.flush()
    if p.wait() == 3: raise Stop("Heimdall doesn't work on this Mac's chip yet.")
    if p.returncode or not PROFILE.exists(): raise Stop(f"Preparing the Neural Engine failed. Details are in {DATA / 'setup.log'}.")


def awake():
    """no idle sleep until this process ends. (Its output must not be ours: the launcher reads that until everyone has closed it)"""
    try: return subprocess.Popen(["/usr/bin/caffeinate", "-i", "-w", str(os.getpid())], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError: pass


F.say, F.check_pc = say, check_mac


def portable_env():
    F.portable_env(); os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    for k in ("TMP", "TEMP"): os.environ.pop(k, None)              # (macOS's own temporary folder does: nothing there depends on its name)


if __name__ == "__main__":
    try: os.setpgrp()                                               # the launcher ends pip and all with one signal
    except OSError: pass
    portable_env()
    if sys.argv[1:] == ["run"]:
        awake()
        try: from pip._vendor import truststore; truststore.inject_into_ssl()      # certificates from the keychain too, as pip does (company networks)
        except Exception: pass
    {"plan": F.plan, "run": F.run}[sys.argv[1] if len(sys.argv) > 1 else "plan"]()
