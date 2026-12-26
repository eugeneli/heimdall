"""Runs most of the transformer on the Neural Engine, next to the GPU (models: ane_build.py): one model per block with all that
comes after the self-attention, from its output projection to the QKV projection of the next block. The GPU keeps the attention and
the hidden states.
One hand-off per block matters more than which chip multiplies faster: every return to the GPU waits behind the other stream there.

A worker thread waits until the GPU has written the input, copies it from the tensor's shared memory into an IOSurface, runs
the model, copies the result back and sets a flag. Python's lock is free all that time. The models take and return
[tokens, channels] as the GPU has it and turn it into the Neural Engine's own order themselves: that costs nothing there, on
the GPU it was 7% of the run."""
import collections
import ctypes
import functools
import json
import os
import platform
import queue
import re
import shutil
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import torch

# next to the models it is made from; one folder per Mac, 4 GB
DIR = Path(os.environ.get("RECAVSR_MODELS_DIR") or Path(__file__).resolve().parent.parent / "models" / "recavsr").parent / "ane"
PROFILE = DIR / "profile.json"
TOKENS = 608            # per call, always: larger windows take several. The Neural Engine pins 0.19 GB per block that way; 0.5 with 15 sizes up to 4096 in
                        # each model, which left no room for 1920x1080 on a Mac with 32 GB. Costs about a tenth of its speed (padding, more calls)
log = collections.deque(maxlen=20000)            # (start, end) of the last Neural Engine calls, for profiling
BLOCKS, DIM = 30, 3072
def path(block): return DIR / f"block{block:02d}-{TOKENS}.mlmodelc"
channels = lambda block: DIM if block == BLOCKS - 1 else 4 * DIM      # what the block adds to the hidden states | the next block's q, k, v


def available(n=None):
    """the first n blocks (None = all), or none of them if a model is missing"""
    try:
        import CoreML  # noqa: F401
    except ImportError:
        return []
    use = range(BLOCKS if n is None else n)
    return use if all(path(i).exists() for i in use) else []


@functools.lru_cache(None)
def chip():
    """what the timings depend on: chip, GPU cores, macOS version"""
    run = lambda *a: subprocess.run(a, capture_output=True, text=True).stdout
    cores = re.search(r'"gpu-core-count" = (\d+)', run("ioreg", "-r", "-d", "1", "-c", "IOAccelerator"))
    return f"{run('sysctl', '-n', 'machdep.cpu.brand_string').strip()}, {cores[1] if cores else '?'} GPU cores, macOS {platform.mac_ver()[0]}, torch {torch.__version__}"


def saved():
    """what calibrate.py wrote last, if that was on this Mac as it is now"""
    try: p = json.loads(PROFILE.read_text())
    except (OSError, ValueError): return {}
    return p if p.get("chip") == chip() and p.get("tokens") == TOKENS and "blocks" in p else {}


def profile():
    """what calibrate.py measured on this Mac, or None. If the Neural Engine failed then, it gets two more tries, after that one a day"""
    p = saved(); k = int(p.get("failed") or 0)
    return p if p and (not k or k >= 3 and time.time() - PROFILE.stat().st_mtime < 86400) else None


@functools.lru_cache(None)
def model(block):
    import CoreML, Foundation
    cfg = CoreML.MLModelConfiguration.alloc().init()
    cfg.setComputeUnits_(CoreML.MLComputeUnitsCPUAndNeuralEngine)
    url = Foundation.NSURL.fileURLWithPath_(str(path(block)))
    m, err = CoreML.MLModel.modelWithContentsOfURL_configuration_error_(url, cfg, None)
    if m is None:
        raise RuntimeError(f"Core ML: {err}")
    return m


def load_all(blocks, on=lambda done: None):
    """macOS compiles a model when it is loaded for the first time and keeps the result: minutes then, a second later. One that doesn't load is
    deleted, so that ane_build.py makes it again"""
    import CoreML, Foundation                                                # noqa: F401  (not first in several threads at once)
    with ThreadPoolExecutor(4) as p:
        jobs = {p.submit(model, i): i for i in blocks}
        bad = [f for k, f in enumerate(as_completed(jobs)) if on(k + 1) or f.exception()]
    for f in bad: shutil.rmtree(path(jobs[f]), ignore_errors=True)
    if bad: raise bad[0].exception()


def ready():
    """has this Mac been measured, and are the models there that it then got? If not: calibrate.run()"""
    p = profile()
    if not p or not p["blocks"]: return bool(p)                               # (GPU only: nothing to load, maybe not even Core ML's package)
    try: load_all(range(p["blocks"])); return True
    except Exception as e: print("Neural Engine model:", repr(e), flush=True); model.cache_clear(); return False      # (the measurement needs the memory)


class Surface:
    """[1, 1, tokens, channels] half in an IOSurface: the Neural Engine reads and writes it in place. With any other memory
    Core ML makes surfaces of its own, a set per model and size (4 GB for this transformer)."""

    def __init__(self, channels, tokens):
        import CoreML, Quartz
        err, self.pb = Quartz.CVPixelBufferCreate(None, channels, tokens, Quartz.kCVPixelFormatType_OneComponent16Half,
                                                  {Quartz.kCVPixelBufferIOSurfacePropertiesKey: {}}, None)
        if err: raise RuntimeError(f"CVPixelBufferCreate: {err}")
        self.a = CoreML.MLMultiArray.alloc().initWithPixelBuffer_shape_(self.pb, [1, 1, tokens, channels])
        self.row, self.stride, self.tokens = channels * 2, Quartz.CVPixelBufferGetBytesPerRow(self.pb), tokens
        self.Q = Quartz

    def copy(self, ptr, n, write):
        """the first n rows from (write) or to the packed memory at ptr"""
        Q, flags = self.Q, 0 if write else 1                                 # 1: read only
        Q.CVPixelBufferLockBaseAddress(self.pb, flags)
        base = Q.CVPixelBufferGetBaseAddress(self.pb)
        base = ctypes.addressof(ctypes.c_char.from_buffer(base.as_buffer(self.stride * self.tokens)))
        rows = [(0, self.row * n, 0)] if self.stride == self.row else [(i * self.stride, self.row, i * self.row) for i in range(n)]
        for at, size, off in rows:
            ctypes.memmove(*((base + at, ptr + off) if write else (ptr + off, base + at)), size)
        Q.CVPixelBufferUnlockBaseAddress(self.pb, flags)


def _host(t):
    """address of an MPS tensor's shared memory"""
    s = torch._C._mps_host_alias_storage(t.untyped_storage())
    return s.data_ptr() + t.storage_offset() * t.element_size()


_local = threading.local()                        # surfaces per worker thread: (channels, tokens) -> ...


def _surfaces(channels, tokens):
    import CoreML
    c = _local.__dict__.setdefault("io", {})
    if (channels, tokens) not in c:
        i = c.get(("in", tokens)) or (Surface(DIM, tokens), Surface(DIM, tokens)); c["in", tokens] = i
        o = Surface(channels, tokens)
        opt = CoreML.MLPredictionOptions.alloc().init(); opt.setOutputBackings_({"y": o.a})
        fp, err = CoreML.MLDictionaryFeatureProvider.alloc().initWithDictionary_error_({"x": i[0].a, "o": i[1].a}, None)
        c[channels, tokens] = i, o, opt, fp
    return c[channels, tokens]


class Port:
    """One stream's output memory. One job at a time per port, and its result must be used (on the GPU: queued) before the next."""

    def __init__(self):
        self.bufs = {}

    def submit(self, workers, block, x, o):
        """x (hidden states), o (attention output) [tokens, DIM] half -> Job; y after job.done: [tokens, channels]. x and o
        must not be written to until then."""
        assert all(t.is_contiguous() and t.dtype == torch.float16 for t in (x, o))
        c = channels(block)
        if c not in self.bufs or self.bufs[c].shape[0] < x.shape[0]:
            self.bufs[c] = torch.zeros((x.shape[0], c), dtype=torch.float16, device="mps")
        ev = torch.mps.Event(); ev.record()
        return workers.put(Job(model(block), (x, o), self.bufs[c][:x.shape[0]], ev))


class Job:
    def __init__(self, model, x, y, event):
        self.model, self.x, self.y, self.event, self.done, self.error = model, x, y, event, False, None

    def run(self):
        import objc
        self.event.synchronize()
        n, channels = self.y.shape
        si, so, opt, fp = _surfaces(channels, TOKENS)
        px, py = [_host(t) for t in self.x], _host(self.y)
        for at in range(0, n, TOKENS):
            k = min(TOKENS, n - at)
            with objc.autorelease_pool():                                     # else every call leaves a few hundred bytes behind
                for f, p in zip(si, px): f.copy(p + at * DIM * 2, k, True)
                t = time.perf_counter()
                r, err = self.model.predictionFromFeatures_options_error_(fp, opt, None)
                if r is None: raise RuntimeError(f"Core ML: {err}")
                log.append((t, time.perf_counter())); r = None
                so.copy(py + at * channels * 2, k, False)


class GpuMark(Job):
    """Done when the GPU has finished everything queued so far."""

    def __init__(self):
        self.event, self.done, self.error = torch.mps.Event(), False, None
        self.event.record()

    def run(self):
        self.event.synchronize()


class Workers:
    """Two threads for the Neural Engine (one runs, one has the next job ready), more for GPU marks."""

    def __init__(self, ane=2, marks=4):
        self.cv, self.ane, self.marks = threading.Condition(), queue.SimpleQueue(), queue.SimpleQueue()
        for q, n in ((self.ane, ane), (self.marks, marks)):
            for _ in range(n): threading.Thread(target=self._loop, args=(q,), daemon=True).start()

    def _loop(self, q):
        while True:
            job = q.get()
            try: job.run()
            except Exception as e: job.error = e
            with self.cv: job.done = True; self.cv.notify_all()
            job = None                                                       # (its tensors would stay until the next one)

    def put(self, job):
        (self.marks if isinstance(job, GpuMark) else self.ane).put(job)
        return job


@functools.lru_cache(None)
def workers():
    """one set of threads for all engines"""
    return Workers()
