"""What the window and its helper processes ask macOS for: the counterparts of the Windows calls in app.py, render.py, full.py, live.py and media.py.
No torch, no Qt."""
import ctypes, fcntl, functools, hashlib, mmap, os, shutil, signal, subprocess, sys, threading, time
from pathlib import Path

import numpy as np

GB = 2 ** 30
DATA = Path.home() / "Library" / "Application Support" / "Heimdall" / "data"


# ============================================================================================== the Mac
@functools.lru_cache(None)
def _chip(): return subprocess.run(["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()


def gpu():
    """as app.read_gpu(): the memory is the Mac's own, shared by everything. free: what programs could get without swapping"""
    total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"); page, n = os.sysconf("SC_PAGE_SIZE"), {}
    for l in subprocess.run(["/usr/bin/vm_stat"], capture_output=True, text=True).stdout.splitlines()[1:]:
        k, _, v = l.partition(":"); v = v.strip().rstrip("."); n[k.strip('" ')] = int(v) if v.isdigit() else 0
    free = sum(n.get(k, 0) for k in ("Pages free", "Pages inactive", "Pages speculative", "Pages purgeable")) * page
    return dict(name=_chip() if os.uname().machine == "arm64" else "", total=total / GB, free=min(total, free) / GB)


# ============================================================================================== processes
class Group:
    """a helper process and all its children (it leads a process group of its own). The engine ends when its stdin closes with the window; a render goes on, and the next window finds it"""
    def __init__(self, pid): self.pid = pid
    def release(self): self.pid = None                                        # they outlive this window

    def end(self):
        p, self.pid = self.pid, None
        if p:
            try: os.killpg(p, signal.SIGKILL)
            except (ProcessLookupError, PermissionError): pass


def lock(path, wait=0):
    """an open file if nobody else holds this lock, else None. It is free again when the process ends, however it ends. wait: seconds to go on
    trying, because locked() holds it for a moment too"""
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True); f = open(path, "a"); end = time.time() + wait
    while True:
        try: fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB); return f
        except OSError:
            if time.time() >= end: f.close(); return None
            time.sleep(.02)


def render_lock(folder): return Path(folder) / "render.lock"


def locked(path):
    if not Path(path).exists(): return False
    f = lock(path)
    if f: f.close()
    return f is None


class Awake:
    """no idle sleep while on; ends with this process"""
    p = None

    def __call__(self, on):
        if on and self.p is None: self.p = subprocess.Popen(["/usr/bin/caffeinate", "-i", "-w", str(os.getpid())], stdin=subprocess.DEVNULL)
        elif not on and self.p: self.p.kill(); self.p.wait(); self.p = None


def _memory_name(name): return "/heimdall_" + hashlib.sha1(name.encode()).hexdigest()[:16]      # (macOS allows 31 characters)


def shared_memory(name, size):
    """the same memory for every process that asks for this name, never on the disk. It stays until forget_memory(), also when nobody uses it"""
    import _posixshmem
    for _ in range(100):
        fd = _posixshmem.shm_open(_memory_name(name), os.O_RDWR | os.O_CREAT, 0o600)
        try:
            if not os.fstat(fd).st_size:
                try: os.ftruncate(fd, size)                                   # works once
                except OSError: time.sleep(.01); continue                     # another process is doing it right now
            if os.fstat(fd).st_size >= size: return mmap.mmap(fd, size)
        finally: os.close(fd)
        forget_memory(name)                                                   # left over from a version with smaller pictures
    raise OSError("no shared memory")


def forget_memory(name):
    """gone once nobody has it open any more"""
    import _posixshmem
    try: _posixshmem.shm_unlink(_memory_name(name))
    except OSError: pass


# ============================================================================================== files
def volume(path):
    """the name of the disk a file or folder is on"""
    p = Path(path).resolve()
    while not os.path.ismount(p): p = p.parent
    return p.name or "the Mac's disk"


def free_gb(path):
    """room for new files, as the Finder shows it: with what macOS clears away when it's needed (caches, local snapshots)"""
    from Foundation import NSURL
    free = shutil.disk_usage(path).free; ok, n, _ = NSURL.fileURLWithPath_(str(path)).getResourceValue_forKey_error_(None, "NSURLVolumeAvailableCapacityForImportantUsageKey", None)
    return max(free, int(n) if ok and n else 0) / GB                          # (other disks may say 0)


def show_file(path): subprocess.Popen(["/usr/bin/open", "-R", str(path)])


@functools.lru_cache(None)
def _no_replacing():
    from AppKit import NSAlert
    from Foundation import NSError, NSLocalizedDescriptionKey, NSObject
    taken = "That file exists already. Choose another name."

    class HeimdallSavePanel(NSObject):
        """we never replace a file, so the panel must not offer it"""
        def panel_userEnteredFilename_confirmed_(self, panel, name, ok):
            """asked first when Save is clicked, before the panel's own question. None: the panel stays open"""
            if not os.path.exists(os.path.join(panel.directoryURL().path(), name if name.lower().endswith(".mp4") else name + ".mp4")): return name
            m = NSAlert.alloc().init(); m.setMessageText_(taken); m.beginSheetModalForWindow_completionHandler_(panel, None)

        def panel_validateURL_error_(self, panel, url, error):
            """asked last"""
            if not os.path.exists(url.path()): return True, None
            return False, NSError.errorWithDomain_code_userInfo_("Heimdall", 1, {NSLocalizedDescriptionKey: taken})
    return HeimdallSavePanel.alloc().init()


def dialog(title, save, kinds):
    """the system's open panel, or with a suggested path the one for saving"""
    from AppKit import NSApp, NSModalResponseOK, NSOpenPanel, NSSavePanel
    from Foundation import NSURL
    NSApp.activateIgnoringOtherApps_(True)
    if save:
        stem, k = save.stem, 2                                                # a free name: the panel would offer to replace the file, and we never do
        while save.exists(): save = save.with_name(f"{stem} ({k}){save.suffix}"); k += 1
        p = NSSavePanel.savePanel(); p.setNameFieldStringValue_(save.name); p.setDirectoryURL_(NSURL.fileURLWithPath_(str(save.parent)))
        p.setAllowedFileTypes_(["mp4"]); p.setDelegate_(_no_replacing())
    else: p = NSOpenPanel.openPanel(); p.setCanChooseDirectories_(False); p.setAllowsMultipleSelection_(False); p.setAllowedFileTypes_([k.split(".")[-1] for k in kinds]); p.setAllowsOtherFileTypes_(True)
    p.setMessage_(title)
    return str(p.URL().path()) if p.runModal() == NSModalResponseOK else None


# ============================================================================================== sound
class _Format(ctypes.Structure):
    _fields_ = [("rate", ctypes.c_double)] + [(k, ctypes.c_uint32) for k in ("id", "flags", "packet", "frames", "frame", "channels", "bits", "zero")]


class _Buffer(ctypes.Structure):
    _fields_ = [("capacity", ctypes.c_uint32), ("data", ctypes.c_void_p), ("size", ctypes.c_uint32), ("user", ctypes.c_void_p), ("pcap", ctypes.c_uint32), ("pdesc", ctypes.c_void_p), ("pcount", ctypes.c_uint32)]


class _Time(ctypes.Structure):
    _fields_ = [("sample", ctypes.c_double), ("host", ctypes.c_uint64), ("scalar", ctypes.c_double), ("clock", ctypes.c_uint64), ("smpte", ctypes.c_byte * 24), ("flags", ctypes.c_uint32), ("zero", ctypes.c_uint32)]


_DONE = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(_Buffer))


@functools.lru_cache(None)
def _audio():
    A = ctypes.CDLL("/System/Library/Frameworks/AudioToolbox.framework/AudioToolbox"); P, B = ctypes.c_void_p, ctypes.POINTER(_Buffer)
    for name, *args in (("AudioQueueNewOutput", P, _DONE, P, P, P, ctypes.c_uint32, P), ("AudioQueueAllocateBuffer", P, ctypes.c_uint32, P), ("AudioQueueEnqueueBuffer", P, B, ctypes.c_uint32, P),
                        ("AudioQueueStart", P, P), ("AudioQueueDispose", P, ctypes.c_ubyte), ("AudioQueueGetCurrentTime", P, P, P, P)):
        getattr(A, name).argtypes = args; getattr(A, name).restype = ctypes.c_int32
    return A


class Speaker:
    """16-bit stereo blocks to the sound device. write() waits while all blocks are still to be played"""

    def __init__(self, rate, block, blocks):
        self.A, self.size = _audio(), block * 4; self.free, self.stop = threading.Semaphore(0), threading.Event(); self.idle, self.n, self.going = [], blocks, False
        f = _Format(rate, 0x6C70636D, 0xC, 4, 1, 4, 2, 16, 0); q = ctypes.c_void_p()                    # linear PCM, signed, packed

        def done(_, __, b): self.idle.append(b.contents.data); self.at[b.contents.data] = b; self.free.release()
        self.done, self.at = _DONE(done), {}                                  # (kept: the system calls it from a thread of its own)
        if self.A.AudioQueueNewOutput(ctypes.byref(f), self.done, None, None, None, 0, ctypes.byref(q)): raise OSError("no sound device")
        self.q = q
        for _ in range(blocks):
            b = ctypes.POINTER(_Buffer)()
            if self.A.AudioQueueAllocateBuffer(q, self.size, ctypes.byref(b)): self.close(); raise OSError("no memory for sound")
            self.at[b.contents.data] = b; self.idle.append(b.contents.data); self.free.release()

    def write(self, y, stopped):
        """y: (block, 2) int16. False if stopped() says so first"""
        while not self.free.acquire(timeout=.02):
            if stopped(): return False
        b = self.at[self.idle.pop(0)]; ctypes.memmove(b.contents.data, y.ctypes.data, self.size); b.contents.size = self.size
        if self.A.AudioQueueEnqueueBuffer(self.q, b, 0, None): raise OSError("sound stopped")
        if not self.going: self.going = not self.A.AudioQueueStart(self.q, None)
        return True

    def seconds(self, rate):
        t = _Time()
        return t.sample / rate if self.going and not self.A.AudioQueueGetCurrentTime(self.q, None, ctypes.byref(t), None) and t.flags & 1 and t.sample > 0 else None

    def played(self): return len(self.idle) == self.n

    def close(self): self.A.AudioQueueDispose(self.q, 1)


class Ready:
    """The sound device can need two seconds after a rest. After every use of the player it gets silence for a while, so that it's
    ready when Play is pressed. Not forever: a running sound keeps the Mac from going to sleep."""
    LASTS = 120; AGAIN = 60                       # seconds; the second: until the next try without a sound device

    def __init__(self): self.until, self.th, self.lock, self.failed = 0.0, None, threading.Lock(), 0.0

    def __call__(self):
        with self.lock:
            self.until = time.time() + self.LASTS
            if not self.th and time.time() > self.failed + self.AGAIN: self.th = threading.Thread(target=self._run, daemon=True); self.th.start()

    def _run(self):
        s = None
        try:
            s = Speaker(48000, 4800, 3); y = np.zeros((4800, 2), np.int16)
            while True:
                with self.lock:
                    if time.time() > self.until: self.th = None; break
                s.write(y, lambda: time.time() > self.until)
        except Exception as e:                                                # (no sound device: a later use tries again)
            if not self.failed: print("sound:", repr(e), file=sys.stderr)
            with self.lock: self.th, self.failed = None, time.time()
        finally:
            if s: s.close()


def sound(Sound):
    """media.Sound on Core Audio"""
    class MacSound(Sound):
        born = None; wake = Ready()

        def waking(self):
            """the sound device can need two seconds after a rest: the picture waits for it (not forever)"""
            self.born = self.born or time.time(); return not self.over and self.seconds() is None and time.time() - self.born < 4

        def seconds(self):
            with self.lock: return None if not self.h or self.over else self.h.seconds(self.RATE)

        def _run(self):
            import av
            c = s = None; stopped = self.stop_.is_set
            try:
                c = av.open(self.path)
                if not c.streams.audio: return
                a = c.streams.audio[0]; c.seek(int(max(0, self.t + self.start_time - 0.5) * av.time_base), backward=True)
                s = Speaker(self.RATE, self.BLOCK, self.BLOCKS); rest, L, end = np.zeros((0, 2), np.int16), self._pcm(c, a), False
                while not stopped() and not end:
                    while len(rest) < self.BLOCK:
                        x = next(L, None)
                        if x is None: end = True; break
                        rest = np.concatenate([rest, x]) if len(rest) else x
                    y = rest[:self.BLOCK]; rest = rest[self.BLOCK:]
                    if len(y) < self.BLOCK: y = np.concatenate([y, np.zeros((self.BLOCK - len(y), 2), np.int16)])
                    if not s.write(self._loud(y), stopped): break
                    with self.lock: self.h = s
                while not stopped() and not s.played(): time.sleep(.02)
            except Exception as e: print("sound:", repr(e), file=sys.stderr)
            finally:
                with self.lock: self.over = True; self.h = None
                if s: s.close()
                if c: c.close()
    return MacSound
