"""The release folder's own setup: run by Heimdall.exe before the window, with the folder's own Python.

    python -I -X utf8 app/first_run.py plan     what is missing: one JSON line, {"ev": "ready"} or {"ev": "need", ...}
    python -I -X utf8 app/first_run.py run      gets it: JSON lines of progress, ending in {"ev": "ready"} or {"ev": "error"}

Only the standard library: it runs before anything else is installed. Everything goes inside the folder (portable_env());
the packages are the versions in requirements.txt, the models are checked against their published SHA-256.
"""
import hashlib, http.client, importlib.metadata as MD, json, msvcrt, os, re, shutil, subprocess, sys, sysconfig, threading, time, urllib.error, urllib.request
from pathlib import Path

APP = Path(os.path.abspath(__file__)).parent; ROOT = APP.parent       # (not resolve(): it would undo the launcher's short path, see ascii_root)
DATA, MODELS = ROOT / "data", ROOT / "models"
PACKAGES_ROOM = 3.2                            # x PACKAGES_GB: the downloads in data/tmp plus the unpacked packages
DRIVER_MIN, CC_MIN = 580, 12.0                 # CUDA 13.0 needs driver 580; NVFP4 needs an RTX 50 card (compute 12.0)

TORCH_INDEX = "https://download.pytorch.org/whl/cu130"
PACKAGES = [("torch", "2.14.1+cu130"), ("torchvision", "0.29.1+cu130"), ("triton-windows", "3.9.0.post30"), ("comfy-kitchen", "0.2.42"),
            ("av", "19.0.2"), ("numpy", "2.5.4"), ("scipy", "1.18.1"), ("safetensors", "0.8.0"), ("spandrel", "0.4.2"),
            ("opencv-python-headless", "5.1.0.95"), ("pillow", "13.0.0"), ("packaging", "26.3"), ("PySide6-Essentials", "6.12.1")]
PACKAGES_GB = 2.4                              # what pip downloads for them

HF = "https://huggingface.co/{}/resolve/{}/{}"
FILES = [   # (shown as, where in the folder, address, size, SHA-256)
    ("ReCaVSR model", "models/recavsr/transformer_int8_convrot.safetensors",
     HF.format("PedroMarinhoDev/ReCaVSR-ComfyUI", "2fffebd4413433ad4b8be7aec44b7fb60c897d6a", "recavsr/transformer_int8_convrot.safetensors"),
     6266935048, "70f77ac653a29dcab8cb8d5f5300acf27d9a3a45e9baf273fa4526fa43f66c9d"),
    ("ReCaVSR decoder", "models/recavsr/flashdecoder.safetensors",
     HF.format("kopper/ReCaVSR", "9c874580eedeea516f31ee1f7c562a311dbf9cf7", "flashdecoder.safetensors"),
     228723776, "f4feb3e7b0b65f98e15bb709a1ba28dfaada7c06bf7fc0ce4cdbcb58803034e8"),
    ("ReCaVSR prompt", "models/recavsr/prompt.safetensors",
     HF.format("kopper/ReCaVSR", "9c874580eedeea516f31ee1f7c562a311dbf9cf7", "prompt.safetensors"),
     4194392, "325ee3b5ec7d8bd43bc7ab186be5272dec0877c04e7c01a46fd0893260c9c6a5"),
    ("small-face model", "models/2xNomosUni_span_multijpg.safetensors",
     "https://github.com/Phhofm/models/releases/download/2xNomosUni_span_multijpg/2xNomosUni_span_multijpg.safetensors",
     4461056, "bee2a9c082f2b8f6e7f5db504b36593c24a1a959511f587114c399ca58b9c92c"),
    ("head finder", "models/torch/hub/checkpoints/keypointrcnn_resnet50_fpn_coco-fc266e95.pth",
     "https://download.pytorch.org/models/keypointrcnn_resnet50_fpn_coco-fc266e95.pth",
     237034793, "fc266e953d2b302cdcbb9ae66f71f6b0d4649928bf02dc573961e361e4918926"),
]
RECORD = DATA / "setup.json"                   # files already checked: {path: [size, mtime_ns]}, so a start doesn't hash 6 GB


def portable_env():
    """point every cache, temporary file and model path into the folder (inherited by all helper processes)"""
    env = {"UPSCALER_DATA_DIR": DATA, "RECAVSR_MODELS_DIR": MODELS / "recavsr", "SPAN_MODEL": MODELS / "2xNomosUni_span_multijpg.safetensors",
           "TORCH_HOME": MODELS / "torch", "TRITON_CACHE_DIR": DATA / "kernels", "TRITON_HOME": DATA / "triton",
           "CUDA_CACHE_PATH": DATA / "nvidia", "QML_DISK_CACHE_PATH": DATA / "qml", "PIP_CONFIG_FILE": os.devnull,
           "TMP": DATA / "tmp", "TEMP": DATA / "tmp",                                  # Triton compiles its helpers in the temporary folder
           "QSG_RHI_DISABLE_DISK_CACHE": "1"}                                        # Qt's pipeline cache would go to AppData (it only saves a moment at start)
    for k, v in env.items(): os.environ[k] = str(v)
    try: (DATA / "tmp").mkdir(parents=True, exist_ok=True); (DATA / "qml").mkdir(exist_ok=True)
    except OSError: pass                                                             # a read-only folder: setup says so (check_pc)
    try: os.environ.setdefault("CUDA_VISIBLE_DEVICES", json.loads((DATA / "gpu.json").read_text(encoding="utf8"))["uuid"])
    except (OSError, ValueError, KeyError): pass                                     # only written on PCs with more than one card


def ascii_root():
    """Triton's bundled compiler can't open paths with characters outside Windows' code page (e.g. a folder named in another
    alphabet). The launcher starts Python through the folder's short 8.3 name then; this says whether the paths are usable"""
    try: str(ROOT).encode("mbcs"); return True
    except UnicodeEncodeError: return False


SAY = threading.Lock()
def say(ev, **k):
    with SAY: print(json.dumps(dict(ev=ev, **k)), flush=True)


class Stop(Exception):
    """a problem the user can do something about: shown as is"""


def smi(fields):
    r = subprocess.run(["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30,
                       creationflags=0x08000000)
    return [[x.strip() for x in l.split(",")] for l in r.stdout.strip().splitlines() if l.strip()] if r.returncode == 0 else []


def gpus():
    """the NVIDIA cards: [name, memory GB, driver, compute capability or None (a driver too old to say), uuid]; None: no driver"""
    try:
        cards = smi("name,memory.total,driver_version,uuid")
        if not cards: return None
        cc = smi("compute_cap")                                  # older drivers don't know this field
        return [[n, float(m) / 1024, d, float(cc[i][0]) if len(cc) == len(cards) else None, u] for i, (n, m, d, u) in enumerate(cards)]
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def check_pc():
    """the card (the best one if there are several), its driver, and a folder Heimdall can write to"""
    g = gpus()
    if not g: raise Stop("No NVIDIA graphics card was found. Heimdall needs an NVIDIA GeForce RTX 50-series card with a current driver.")
    name, mem, drv, cc, uuid = max(g, key=lambda c: (c[3] or 0, c[1]))
    if cc is None or float(drv.split(".")[0]) < DRIVER_MIN:
        raise Stop(f"The NVIDIA driver is too old ({drv}). Install the latest driver from nvidia.com, then try again.")
    if cc < CC_MIN: raise Stop(f"Heimdall needs an NVIDIA GeForce RTX 50-series card. This PC's card is the {name}.")
    if mem < 7.5: raise Stop(f"The {name} has {mem:.0f} GB of memory. Heimdall needs at least 8 GB.")
    if len(g) > 1: (DATA / "gpu.json").write_text(json.dumps({"name": name, "uuid": uuid}), encoding="utf8")
    else: (DATA / "gpu.json").unlink(missing_ok=True)
    if not ascii_root():
        raise Stop(f"Heimdall can't run from this folder because of the characters in its name ({ROOT}). "
                   "Move it to a folder such as C:\\Heimdall and start it again.")


def cap(s): return s[:1].upper() + s[1:]


def norm(n): return re.sub(r"[-_.]+", "-", n).lower()


def missing_packages():
    # (~...: what pip had moved aside when it was stopped in the middle of an update)
    have = {norm(d.metadata["Name"]): d.version for d in MD.distributions() if d.metadata["Name"] and not getattr(d, "_path", Path()).name.startswith("~")}
    return [(n, v) for n, v in PACKAGES if have.get(norm(n)) != v]


def record():
    try: return json.loads(RECORD.read_text(encoding="utf8"))
    except (OSError, ValueError): return {}


def missing_files():
    seen, out = record(), []
    for f in FILES:
        p = ROOT / f[1]
        try: st = p.stat()
        except OSError: out.append(f); continue
        if seen.get(f[1]) != [st.st_size, st.st_mtime_ns]: out.append(f)
    return out


def plan():
    pk, fs = missing_packages(), missing_files()
    if not pk and not fs: return say("ready")
    more = sum(left(f) for f in fs)                              # nothing: files that came from another folder, only to be checked
    say("need", gb=round((PACKAGES_GB if pk else 0) + more / 1e9, 1), packages=len(pk), files=[cap(f[0]) for f in fs], check=not pk and not more)


def left(f):
    """bytes still to download for a file: a part from an earlier try counts, and a whole file only has to be checked"""
    p = ROOT / f[1]; size = lambda x: x.stat().st_size if x.exists() else 0
    return 0 if size(p) == f[3] else max(0, f[3] - size(p.with_name(p.name + ".part")))


def free_gb(): return shutil.disk_usage(ROOT).free / 1e9


def pip(todo, log, after):
    """installs the missing packages, reporting each download (after: bytes still to come once they are in)"""
    tmp = DATA / "tmp" / "pip"; shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir(parents=True)
    for x in Path(sysconfig.get_paths()["purelib"]).glob("~*"): shutil.rmtree(x, ignore_errors=True)      # left by an update that was stopped
    env = dict(os.environ, TMP=str(tmp), TEMP=str(tmp), PIP_CONFIG_FILE=os.devnull, PYTHONUTF8="1")
    cmd = [sys.executable, "-I", "-m", "pip", "install", "--isolated", "--no-cache-dir", "--disable-pip-version-check", "--no-warn-script-location",
           "--progress-bar", "raw", "--index-url", "https://pypi.org/simple", "--extra-index-url", TORCH_INDEX] + [f"{n}=={v}" for n, v in todo]
    log.write(" ".join(cmd) + "\n"); log.flush()
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf8", errors="replace", env=env,
                         creationflags=0x08000000)
    last, what, n, stop, w = 0., "", 0, threading.Event(), None
    for line in p.stdout:
        log.write(line); line = line.strip()
        m = re.match(r"Downloading (\S+)", line)
        if m:
            n += 1; what = m.group(1).rsplit("/", 1)[-1].split("-")[0]; say("text", text=f"Downloading {what}"); continue
        m = re.match(r"Progress (\d+) of (\d+)", line)
        if m and time.time() - last > .25:
            last = time.time(); say("bytes", done=int(m.group(1)), total=int(m.group(2)), after=after); continue
        if line.startswith("Installing collected packages"):
            names = [x.strip() for x in line.split(":", 1)[1].split(",") if x.strip()]
            w = threading.Thread(target=watch, args=(names, stop), daemon=True); w.start()
    p.wait(); stop.set(); w and w.join(); log.flush(); shutil.rmtree(tmp, ignore_errors=True)
    if p.returncode:
        tail = " ".join(l for l in (DATA / "setup.log").read_text(encoding="utf8", errors="replace").splitlines()[-6:]).lower()
        if any(x in tail for x in ("no space left", "not enough space", "errno 28", "winerror 112")): raise Stop(FULL)
        net = any(x in tail for x in ("connection", "timed out", "getaddrinfo", "resolve", "ssl", "proxy"))
        raise Stop("Downloading the components failed. Check the internet connection and try again." if net else
                   "Installing the components failed. Details are in data\\setup.log.")


FULL = "The drive is full. Free up some space and try again."


def full(e): return getattr(e, "winerror", None) in (39, 112) or getattr(e, "errno", None) == 28


def watch(names, stop):
    """pip says only once what it installs: name each package as its turn comes (pip installs them in that order, and each
    finished one leaves a new .dist-info folder)"""
    norm = lambda n: re.sub(r"[-_.]+", "_", n).lower()
    site = Path(sysconfig.get_paths()["purelib"]); start = time.time(); shown = None
    while not stop.wait(.5):
        try: done = {norm(d.name.split("-")[0]) for d in site.glob("*.dist-info") if d.stat().st_mtime >= start - 1}
        except OSError: continue                                 # a folder pip is just replacing
        k = next((i for i, n in enumerate(names) if norm(n) not in done), len(names) - 1)
        if k != shown and not stop.is_set(): shown = k; say("text", text=f"Installing {names[k]} ({k + 1} of {len(names)})", busy=True)


def fetch(name, rel, url, size, sha, after=0):
    """downloads one file, resuming a part left by an earlier try, and checks it (after: bytes still to come once it is in)"""
    p = ROOT / rel; part = p.with_name(p.name + ".part"); p.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256(); have = part.stat().st_size if part.exists() else 0
    if have > size: part.unlink(); have = 0
    if have:
        with open(part, "rb") as f:
            for b in iter(lambda: f.read(1 << 22), b""): h.update(b)
    last, idle = 0., 0
    lost = lambda why: Stop(f"Downloading the {name} failed ({why}). Check the internet connection and try again; it continues where it stopped.")
    while have < size:
        q = urllib.request.Request(url, headers={"User-Agent": "Heimdall-setup", **({"Range": f"bytes={have}-"} if have else {})})
        before = have
        try:
            with urllib.request.urlopen(q, timeout=60) as r:
                there = r.headers.get("Content-Range") or ""; rest = r.status == 206 and there.startswith(f"bytes {have}-")
                total = there.rsplit("/", 1)[-1] if r.status == 206 else r.headers.get("Content-Length")
                if (total or "").isdigit() and int(total) != size or (r.headers.get("Content-Type") or "").startswith("text/"):
                    raise lost("something else came back, maybe a login page")        # (the part stays as it is)
                if have and not rest:
                    have = 0; h = hashlib.sha256()                                    # the server ignored the resume: start over
                with open(part, "ab" if have else "wb") as f:
                    for b in iter(lambda: r.read(1 << 20), b""):
                        if have + len(b) > size: raise Stop(f"The {name} arrived damaged. Try again.")
                        try: f.write(b)
                        except OSError as e:
                            if full(e): raise Stop(FULL)
                            raise
                        h.update(b); have += len(b)
                        if time.time() - last > .25: last = time.time(); say("bytes", done=have, total=size, after=after)
        except urllib.error.HTTPError as e:
            raise Stop(f"The {name} couldn't be downloaded: its server answered {e.code}. Try again later.")
        except (urllib.error.URLError, http.client.HTTPException, TimeoutError) as e:
            raise lost(getattr(e, "reason", None) or type(e).__name__)
        except OSError as e:
            if full(e): raise Stop(FULL)
            raise lost(e.strerror or type(e).__name__)
        idle = 0 if have > before else idle + 1                  # the server ended early: ask again from there, but not forever
        if idle >= 3 and have < size: raise lost("the server stopped sending")
    say("bytes", done=size, total=size, after=after)
    if have != size or part.stat().st_size != size or h.hexdigest() != sha:
        part.unlink(missing_ok=True); raise Stop(f"The {name} arrived damaged. Try again.")
    os.replace(part, p)


def run():
    try: DATA.mkdir(exist_ok=True); log = open(DATA / "setup.log", "a", encoding="utf8"); lock = open(DATA / "setup.lock", "w")
    except OSError:
        return say("error", text=f"Heimdall can't write to its folder ({ROOT}). Move the folder somewhere like Documents and start it again.")
    with log, lock:
        try: msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)              # Windows lets go of it when this process ends, however that happens
        except OSError: return say("error", text="Heimdall is already being set up in another window.")
        log.write(f"\n--- {time.ctime()}\n")
        try:
            say("step", n=1, text="Checking this PC"); check_pc()
            pk, fs = missing_packages(), missing_files()
            need = (PACKAGES_GB * PACKAGES_ROOM if pk else 0) + sum(left(f) for f in fs) / 1e9
            if free_gb() < need + 1:
                raise Stop(f"Not enough free space on {ROOT.drive or 'this drive'}: {free_gb():.0f} GB free, about {need + 1:.0f} GB needed.")
            if pk: say("step", n=2, text="Installing components"); pip(pk, log, sum(left(f) for f in fs))
            seen = record()
            for k, f in enumerate(fs):
                p = ROOT / f[1]
                if not (p.exists() and p.stat().st_size == f[3] and sha_of(p, f[0]) == f[4]):
                    say("step", n=3, text=f"Downloading models ({k + 1} of {len(fs)})"); say("text", text=cap(f[0]))
                    fetch(*f, after=sum(left(g) for g in fs[k + 1:]))
                st = p.stat(); seen[f[1]] = [st.st_size, st.st_mtime_ns]; RECORD.write_text(json.dumps(seen, indent=1), encoding="utf8")
            if missing_packages(): raise Stop("Installing the components failed. Details are in data\\setup.log.")
            say("ready")
        except Stop as e:
            log.write(f"stopped: {e}\n"); say("error", text=str(e))
        except Exception as e:
            import traceback; traceback.print_exc(file=log)
            if isinstance(e, OSError) and full(e): say("error", text=FULL)
            else: say("error", text=f"Setup failed ({type(e).__name__}). Details are in data\\setup.log.")


def sha_of(p, name):
    """an earlier download of the same file (a moved folder, a copied model): checked, not fetched again"""
    say("text", text=f"Checking the {name}"); h = hashlib.sha256(); size = p.stat().st_size; done, last = 0, 0.
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b); done += len(b)
            if time.time() - last > .25: last = time.time(); say("bytes", done=done, total=size)
    return h.hexdigest()


if __name__ == "__main__":
    portable_env()
    {"plan": plan, "run": run}[sys.argv[1] if len(sys.argv) > 1 else "plan"]()
