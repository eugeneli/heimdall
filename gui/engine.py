"""The GPU engine: a separate, long-lived process. It holds the model and runs one job at a time with the pipeline's own render
code (hybrid_recavsr.render_segment), so a preview is what the full render would show.

  python -I -X utf8 gui/engine.py DATA_DIR        started by the window; messages are one JSON object per line

It ends when its stdin closes. Everything the pipeline prints goes to stderr (engine.log).
"""
import collections, json, os, sys, threading, time
from pathlib import Path

ROOT, DATA = Path(__file__).resolve().parents[1], Path(sys.argv[1])
sys.dont_write_bytecode = True; sys.path[:0] = [str(ROOT), str(ROOT / "gui")]
from messages import IN, send
os.environ["TRITON_DEFAULT_FP_FUSION"] = "1"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
KERNELS = Path(os.environ.setdefault("TRITON_CACHE_DIR", str(DATA / "kernels")))
import sizing
from live import file_count
# files in the kernel cache after a first preview; files another AI size adds (only for the progress bar)
KERNEL_FILES, MORE_FILES, SKIP_FILES = 530, 175, 128
MAC = sys.platform == "darwin"
BACK, OV = 3000, 8                          # frames searched backwards for the start of the shot; overlap of two pieces
RUN_UP = 48, 80                             # Mac: at most about this many frames before a preview, without and with skipped frames. The picture is
                                            # then very close to the full render's, not the same; with fewer it gets softer


class Cancelled(Exception): pass

NO_ROOM = "Not enough memory." if MAC else "Not enough GPU memory."
BROKEN = f"The model gave a broken picture on this {'Mac' if MAC else 'GPU'}, so it isn't supported yet."


class Problem(Exception):
    """a failure with a sentence for the user"""


def skips(S): return S.get("skip", "off") == "on"                             # no key: from before the setting existed


def pipeline_args(H, src, out, size, S, worker, crf, extra=()):
    """the window's settings as the arguments of hybrid_recavsr.py"""
    import hybrid_span
    argv = ["x", src, str(out), "--engine-wh", "%dx%d" % tuple(size), "--out-wh", "%dx%d" % tuple(S["output"]), "--crf", str(crf), "--mc-lock", S["steady"], "--tone-anchor", str(S["match"]),
            "--keep-detail", S["detail"], "--grain", S["grain"],
            "--tilted", "upright" if S["tilted"] == "on" else "off", "--worker", str(worker), *extra]
    if S["small_faces"] == "span" and hybrid_span.MODEL.exists(): argv.append("--span")
    if not S["deblock"]: argv.append("--no-deblock")
    if skips(S): argv.append("--skip-frames")
    old, sys.argv = sys.argv, argv
    try: return H.get_args()
    finally: sys.argv = old


def pictures_ok(mean, src, pts):
    """brightness and contrast near the source's? mean: [(frame, mean, deviation)] of finished 10-bit luma"""
    import av, numpy as np, deinterlace
    want = {k: (float(m), float(s)) for k, m, s in mean}; c = av.open(src); v = c.streams.video[0]; off = []
    try:
        for f in deinterlace.frames_at(c, v, int(pts[max(0, min(want) - 30)]), int(pts[min(want)])) if want else ():
            i = int(np.searchsorted(pts, f.pts)) if f.pts is not None else -1
            if i in want:
                y = f.reformat(width=320, height=240, format="rgb24").to_ndarray().astype(np.float32) @ np.array([.2126, .7152, .0722], np.float32)
                m, s = want.pop(i)
                off.append((abs((m - 64) / 876 * 255 - float(y.mean())), ((s / 876 * 255) + 4) / (float(y.std()) + 4)))
            if not want: break
    finally: c.close()
    print("check", [(round(float(a), 2), round(float(b), 2)) for a, b in off], flush=True)
    return not off or (np.median([x[0] for x in off]) <= 20 and .5 < np.median([x[1] for x in off]) < 2)


def free_ram():
    """bytes of normal memory that no program uses"""
    import ctypes
    class M(ctypes.Structure): _fields_ = [("size", ctypes.c_uint32), ("load", ctypes.c_uint32)] + [(k, ctypes.c_uint64) for k in ("phys", "phys_free", "page", "page_free", "virt", "virt_free", "x")]
    m = M(); m.size = ctypes.sizeof(m); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)); return min(m.phys_free, m.page_free)


class RamKept:
    """NVIDIA: what the model made in the last previews, in normal memory (a Mac: mac_render.py). Another grain, detail or output size
    then needs no new run of the model. The oldest go first"""
    MOST = 5 * 2 ** 30

    def __init__(self): self.d, self.most, self.bytes, self.tag = collections.OrderedDict(), 0, 0, None
    def limit(self, most): self.most = most; self._fit(0)

    def _fit(self, n):
        while self.d and self.bytes + n > self.most: self.bytes -= self.d.popitem(last=False)[1][1]

    def get(self, k):
        if (self.tag, k) in self.d: self.d.move_to_end((self.tag, k)); return self.d[self.tag, k][0]

    def room(self, n):
        """makes room for n bytes, if they fit at all"""
        if n > self.most: return False
        self._fit(n); return True

    def add(self, k, L, n):
        if (self.tag, k) not in self.d and self.room(n): self.d[self.tag, k] = L, n; self.bytes += n

    def clear(self): self.d.clear(); self.bytes = 0


class Engine:
    def __init__(self):
        self.rt = None; self.lean, self.tight, self.learned, self.skip = False, set(), (), False; self.cancel = threading.Event()
        self.id = None; self.before = self.compiled = 0; self.kept = None; self.slow = False

    # ---- progress
    def kernels(self):
        return file_count(KERNELS)

    def say(self, stage, done=0, total=0):
        if self.cancel.is_set(): raise Cancelled
        send("progress", id=self.id, stage=stage, done=done, total=total)

    def watch(self, stop):
        """kernels being compiled show up as new files in their cache: that is 'Optimizing for your hardware'"""
        last = self.before; base, total = (0, KERNEL_FILES) if last < 300 else (last, MORE_FILES); total += SKIP_FILES * self.skip
        while not stop.wait(0.7):
            n = self.kernels()
            if n > last + 2: self.compiled += n - last; send("progress", id=self.id, stage="optimizing", done=min(n - base, total - 1), total=total)
            last = n

    def index_for(self, src, index):
        """the window knows every timestamp already"""
        import numpy as np, fast_recavsr as R
        R.PTS.clear(); R.PTS[str(src)] = np.load(index, mmap_mode="r")

    # ---- model
    def load(self):
        if self.rt: return
        self.say("starting")
        import fast_recavsr as R
        need = [R.MODELS / f for f in ("transformer_int8_convrot.safetensors", "flashdecoder.safetensors", "prompt.safetensors")]
        miss = [p.name for p in need if not p.exists()]
        if miss: raise Problem(f"Model files are missing in {R.MODELS}: {', '.join(miss)}")
        import torch
        if MAC: self.fit_to_mac(need); from mac_torch import TORCH as torch
        if not torch.cuda.is_available(): raise Problem("This Mac's GPU can't be used." if MAC else "No NVIDIA GPU with a working driver was found.")
        self.rt = R.Runtime(); self.torch = torch
        if MAC: self.rt.check = self.check
        import hybrid_recavsr, hybrid_facefix, hybrid_faces
        if hybrid_faces.CV not in sys.path: sys.path.append(hybrid_faces.CV)
        self.H, self.FX, self.R = hybrid_recavsr, hybrid_facefix, R
        self.writer_class, self.reader_class = R.Writer, hybrid_recavsr.Reader

    def check(self):
        if self.cancel.is_set(): raise Cancelled

    def fit_to_mac(self, files):
        """Apple Silicon: once per Mac, and again after an update of macOS, the Neural Engine's part of the model is made (some minutes). Also when a
        piece of it is missing or damaged"""
        import metal_ane, calibrate
        if not metal_ane.ready():
            try: calibrate.run(files, lambda x, _: (self.check(), send("progress", id=self.id, stage="optimizing", done=round(1000 * x), total=1000)))
            except calibrate.Unsupported as e: print(e, flush=True); raise Problem(BROKEN)
        self.slow = bool(metal_ane.saved().get("failed"))
        if self.slow: send("note", id=self.id, kind="no_neural")

    def heads(self, src, a, b, d):
        """the search for heads the face detector missed, as before a full render, so that a preview has the same faces"""
        import subprocess, hybrid_pose as HP, recavsr_util as U, torch
        if HP.ensure(src, a, b, gpu=False) is not None or not (Path(torch.hub.get_dir()) / "checkpoints" / "keypointrcnn_resnet50_fpn_coco-fc266e95.pth").exists(): return
        if not MAC:                                                            # it has the card while the model waits; on a small one the model makes room
            free = lambda: self.clean() or torch.cuda.mem_get_info()[0] / sizing.GB
            if free() < self.HEADS_GB: self.aside()
            if free() < self.HEADS_GB: return
        p = subprocess.Popen([sys.executable, "-I", "-X", "utf8", str(ROOT / "hybrid_pose.py"), src, str(d / f"pose_{U.source_key(src)}_{a}_{b}.json"), "--start", str(a), "--end", str(b)],
                             cwd=str(ROOT), stdin=subprocess.DEVNULL)
        try:
            while p.poll() is None: self.check(); time.sleep(.05)
        except Cancelled: p.kill(); p.wait(); raise

    HEADS_GB = 3.7                                 # what that search needs
    WHOLE = 300                                    # frames: a longer shot is only searched for faces around the preview

    def shot_faces(self, src, n, a, b, s, cuts, plan, width, small, work, run):
        """faces are tracked over the whole shot (a long one: 100 frames around the preview, at least 50; 25 are too few), as in the full render: a face found later is
        followed back, one that is there already keeps its track. Returns (weights, [first, end) of the shot that was looked at)"""
        import numpy as np, recavsr_util as U; from concurrent.futures import ThreadPoolExecutor
        self.say("faces"); FX = self.FX; limit = FX.LO if small else 0; e = min([c for c in cuts if c >= b] + [n]); skip = np.zeros(n, bool)
        near = lambda m, g=1: (max(s, (a - m) // g * g), min(e, -(-(b + m) // g) * g)) if e - s > self.WHOLE else (s, e)
        old = [tuple(map(int, x.name.split("_")[1:3])) for x in work.glob(f"shot_*_{limit}") if list(x.glob("dense_*.json"))]; p, q = near(50)
        lo, hi = next((x for x in old if s <= x[0] <= p and q <= x[1] <= e), near(100))      # a preview nearby has looked at it already
        for p, q, k in plan: skip[p:q] = k == "T"
        d = work / f"shot_{lo}_{hi}_{limit}"; d.mkdir(exist_ok=True); U.drop_broken(d)
        with ThreadPoolExecutor(1) as ex:                                      # both at once: one needs the CPU, the other the GPU
            scan = ex.submit(FX._scan_dense, src, n, skip, lo, hi, d)
            if small: self.heads(src, *near(200, 250), work.parent)            # (this one mostly takes time to start, so it goes further)
            scan.result()
        W = FX.segment_weights(src, n, skip, lo, hi, [c for c in cuts if lo < c < hi], width, d, False)
        T = [t for t in json.loads((d / f"tilted_{lo}_{hi}.json").read_text()) if t[0] - 8 < b and t[1] + 8 >= a]
        (run / f"tilted_{a}_{b}.json").write_text(json.dumps(T)); return {k: v for k, v in W.items() if a <= k < b}, (lo, hi)

    def whole_shots(self, src, wh, a, s, cuts, n):
        """the steadiness threshold of a shot comes from its first 256 frames, as in the full render, also where the preview has only a part of them"""
        old, H, torch = self.R.sl_median, self.H, self.torch

        def median(rt, store, lo, hi):
            x = s if not lo else a + lo; k = min([c for c in cuts if c > x] + [n]) - x; k = min(k, 256)
            if (x, k) == (a + lo, hi - lo): return old(rt, store, lo, hi)
            r = H.Reader(src, x, k, wh, torch)
            try: L = [r.get() for _ in range(k)]
            finally: self.end_threads([r], None)
            class Shot: gpu = staticmethod(lambda p, q, keep=False: torch.stack(L[p:q]).to(rt.device))
            return old(rt, Shot, 0, k)
        return median

    # ---- the shot around a frame
    def measure(self, src, pts, a, b, work):
        """luma and histogram differences of frames [a, b), by the pipeline's own scan worker"""
        import subprocess, numpy as np
        f = work / "shot.npz"; end = int(pts[b]) if b < len(pts) else -1
        if subprocess.run([sys.executable, "-I", str(ROOT / "scan_worker.py"), src, str(int(pts[a])), str(end), str(f)], cwd=str(ROOT),
                          stdin=subprocess.DEVNULL).returncode:
            raise Problem("This part of the video could not be read.")
        with np.load(f) as z: d, h = z["d"], z["h"]
        if len(d) != b - a: raise Problem(f"The video is damaged here: {len(d)} of {b - a} frames can be read.")
        return d, h

    def shot(self, src, pts, f0, f1, cuts, work):
        """(start of the shot of f0, cuts after it up to where f1's piece needs to know them, start is certain)"""
        import recavsr_util as U
        n = len(pts)
        if cuts is not None:
            s = max([0] + [c for c in cuts if c <= f0]); return s, [c for c in cuts if c > s], True
        hi = min(n, f1 + 245 + 96 + 20); span = 400
        while True:
            lo = max(0, f0 - span); self.say("looking", min(span, f0), max(1, f0))
            d, h = self.measure(src, pts, lo, hi, work); C = [lo + c for c in U.find_cuts(d, h)]
            back = [c for c in C if lo + 16 <= c <= f0]                        # cuts near the edge lack the frames around them
            if back or lo == 0: s = max(back, default=0); return s, [c for c in C if c > s], True
            if span >= BACK: return lo, [c for c in C if c > lo], False
            span = min(BACK, span * 3)

    # ---- one preview
    def preview(self, m):
        S = m["settings"]; self.skip = skips(S); sizes = [tuple(s) for s in m["sizes"]]; t0 = time.time(); stop = threading.Event()
        self.before = self.kernels(); self.compiled = 0; threading.Thread(target=self.watch, args=(stop,), daemon=True).start()
        try:
            self.load()
            # Windows moves what doesn't fit into normal memory instead of failing, which is ~50x slower: make it fail at the user's
            # limit, so that the next smaller size is tried
            total = self.torch.cuda.get_device_properties(0).total_memory / sizing.GB
            self.torch.cuda.set_per_process_memory_fraction(min(1.0, max(0.05, m["memory_gb"] / total)))
            import recavsr_util as U
            i = U.probe(m["file"]); wh = (i["width"], i["height"]); self.learned = m.get("learned", ())
            # each size once more with all of the model waiting in normal memory
            tries = [(s, lean) for s in sizes for lean in (False, True) if not lean or self.resident(s, wh, m["memory_gb"]) >= 0]
            if MAC:
                from mac_render import Kept
                self.kept = self.rt.kept = self.kept or Kept()                 # another grain, detail or output size needs no new run of the model
            elif m["cmd"] != "build":
                self.kept = self.rt.kept = self.kept or RamKept(); self.kept.limit(min(RamKept.MOST, self.kept.bytes + free_ram() // 3))
            for k, (size, self.lean) in enumerate(tries):
                r = None
                if MAC:
                    left = sizing.room_to_keep(*size, m["memory_gb"] - sizing.spare(self.torch.cuda.get_device_name()), self.learned, wh, self.skip, self.resident(size, wh, m["memory_gb"]) < 0)
                    self.kept.limit(int(left * sizing.GB)); self.kept.top = self.kept.bytes
                try: r = self.render(m, S, size)
                except self.torch.OutOfMemoryError: self.settle()
                if MAC and not r and self.kept.top:                      # those frames take memory too: once more without them
                    self.kept.clear(); self.kept.limit(0); self.clean()
                    try: r = self.render(m, S, size)
                    except self.torch.OutOfMemoryError: self.settle()
                if r:
                    if self.lean: self.tight.add((size, wh, self.skip, m["memory_gb"]))
                    break
                self.clean()                                                   # (only now nothing holds on to the broken-off render any more)
                if k == len(tries) - 1: raise Problem(NO_ROOM + " Close other programs or raise the memory limit under More.")
                if tries[k + 1][0] != size: send("note", id=self.id, kind="stepped_down", size=list(size), next=list(tries[k + 1][0]))
            if m["cmd"] == "build": Path(m["out"]).unlink(missing_ok=True); send("built", id=self.id, kernels=self.kernels())
            else: send("preview_done", id=self.id, seconds=round(time.time() - t0, 2), optimized=self.compiled > 20, **r)
        except Problem:
            if self.kept: self.kept.clear()
            raise
        finally:
            stop.set(); self.lean = False
            if self.rt: self.rt.kept = None                            # (only for previews)

    def build(self, m):
        """compile everything a preview of this source, AI and output size needs, by making one of a small moving test picture"""
        import av, numpy as np
        work = Path(m["work"]); work.mkdir(parents=True, exist_ok=True); w, h = m["source"]; src = work / f"test_{w}x{h}.mp4"; n = 96
        if not src.exists():
            y, x = np.mgrid[0:h, 0:w].astype(np.float32); part = work / "test.part.mp4"
            with av.open(str(part), "w") as c:
                s = c.add_stream("libx264", rate=25); s.width, s.height, s.pix_fmt = w, h, "yuv420p"; s.options = {"crf": "20", "preset": "fast"}
                for i in range(n):
                    a = np.stack([128 + 70 * np.sin((x + 2 * i) / 23 + y / (31 + 9 * k)) * np.cos(y / 17 + k) for k in range(3)], -1)
                    for p in s.encode(av.VideoFrame.from_ndarray(a.astype(np.uint8), format="rgb24")): c.mux(p)
                for p in s.encode(None): c.mux(p)
            os.replace(part, src)
        # one per size: the build before still has its own mapped, and Windows can't overwrite that
        index = work / f"test_{w}x{h}.npy"; part = work / "test.part.npy"
        if not index.exists():
            with av.open(str(src)) as c: np.save(part, np.sort([p.pts for p in c.demux(video=0) if p.pts is not None]))
            os.replace(part, index)
        self.preview(dict(m, file=str(src), index=str(index), cuts=[], start=0, frames=60, out=str(work / "test_out.mp4")))

    def resident(self, size, src, memory_gb):
        """how much of the model stays on the card (blocks of 30); the rest waits in normal memory"""
        card = self.torch.cuda.get_device_name()
        if self.lean or (tuple(size), tuple(src), self.skip, memory_gb) in self.tight: return -1
        return sizing.resident(*size, memory_gb - sizing.spare(card), self.learned, src, self.skip)

    def settle(self):
        """let copies that are under way end before anything frees the memory they write to"""
        try: self.torch.cuda.synchronize()
        except Exception as e: print("settle:", repr(e), flush=True)

    def clean(self):
        import gc
        self.settle()
        for _ in range(2): gc.collect()
        self.torch.cuda.empty_cache()

    def end_threads(self, readers, w):
        """after a render was broken off: let its reader and writer threads end"""
        for r in readers:
            r.stop = True
            while r.th.is_alive():
                try: r.q.get(timeout=.2)
                except Exception: pass
        if w: w.stage = None; w.q_in.put(None); w.t_conv.join(60); w.t_enc.join(60)

    def render(self, m, S, size):
        import numpy as np, recavsr_util as U, hybrid_faces as HF, hybrid_motion as HM
        H, FX, torch = self.H, self.FX, self.torch; src = m["file"]; self.index_for(src, m["index"]); pts = np.load(m["index"], mmap_mode="r"); n = len(pts)
        f0 = min(max(0, m["start"]), n - 1); f1 = min(n, f0 + m["frames"]); work = Path(m["work"]); work.mkdir(parents=True, exist_ok=True)
        import hybrid_pose; hybrid_pose.DIR = work.parent                      # missed heads, if a full render has looked for them
        self.aside = lambda: H.setup_engine(self.rt, pipeline_args(H, src, m["out"], size, S, work / "job.json", 14, ("--resident=-1",)))      # the model waits in normal memory
        info = U.probe(src); s, cuts, sure = self.shot(src, pts, f0, f1, m.get("cuts"), work)
        # restart points as hybrid_faces.pieces sets them: every PIECE frames from the shot's start
        a = s + (f0 - s) // HF.PIECE * HF.PIECE
        e = min([c for c in cuts if c > f0] + [n])
        if a > s and (f0 - a < OV or e - a < 96): a -= HF.PIECE                # still inside the crossfade / last piece joined to the one before
        late = max(0, f0 - a - RUN_UP[self.skip]) // 8 * 8 if MAC else 0; a += late      # Mac: start later in the piece, on its grid of 8 frames
        last = min([c for c in cuts if c >= f1] + [n])
        la = 11                                                                # more frames: StaticLock looks 7 ahead, the moving lock 4
        b = min(last, a + 21 + -(-max(0, f1 + la - a - 21) // 8) * 8); more = 0
        # the frames shown are chosen, made and rendered as in the full render: that depends on a few after them
        if self.skip:
            import hybrid_skip as SK; more = SK.TAIL; r = max([s] + [c for c in cuts if c < f1 + la]); r += (f1 + la - 1 - r) // HF.PIECE * HF.PIECE
            b = min(last, max(max(a, r) + SK.FIRST, f1 + la + more))
        if last - b < 4: b = last
        inner = [c for c in cuts if a < c < b]
        FX.LO, FX.HI = S["face_limit"]; small = S["small_faces"] != "ai"; faces = work / f"faces_{a}_{b}"; faces.mkdir(exist_ok=True); U.drop_broken(faces)
        W, plan, skip = {}, None, np.zeros(n, bool); a_s = [x for x in [s] + [c for c in cuts if c > s] if x < b]; ends = [c for c in cuts if c >= b][:1] or [n]
        edges = a_s + ends
        known = HF.cache_file(work.parent, src); upright = None
        if (small or S["tilted"] == "on") and m.get("cuts") is not None and known.exists():
            plan = HF.pieces([0] + m["cuts"] + [n], json.loads(known.read_text()), FX.LO - 2 if small else 0); run = work / f"run_{a}_{b}"; run.mkdir(exist_ok=True)
            W, upright = self.shot_faces(src, n, a, b, s, m["cuts"], plan, info["width"], small, work, run)
        elif small or S["tilted"] == "on":
            self.say("faces"); run = work / f"run_{a}_{b}"; run.mkdir(exist_ok=True)
            idx, F, th = FX._scan_dense(src, n, skip, a, b, faces)
            if small:
                import cv2
                d = dict(idx=list(idx), faces=F, thumb=[cv2.resize(np.asarray(t), (32, 18), interpolation=cv2.INTER_AREA).ravel().tolist() for t in th])
                known = HF.cache_file(work.parent, src)                        # the look at the whole video is there: route as the full render does
                # 50 for the default limit of 52, as --small-face
                if m.get("cuts") is not None and known.exists():
                    plan = HF.pieces([0] + m["cuts"] + [n], json.loads(known.read_text()), FX.LO - 2)
                else: plan = HF.pieces(edges, d, FX.LO - 2)
                for p, q, k in plan: skip[p:q] = k == "T"
            for f in ("json", "npy"):                                          # the same scan, read again by segment_weights
                (run / f"dense_{a}_{b}.{f}").write_bytes((faces / f"dense_{a}_{b}.{f}").read_bytes())
            W = FX.segment_weights(src, n, skip, a, b, inner, info["width"], run, False)
        else: run = work / f"run_{a}_{b}"; run.mkdir(exist_ok=True)
        if plan is None: plan = HF.pieces(edges, dict(idx=[a], faces=[[]], thumb=[list(range(576))]), 0)
        plan = [(max(p, a), min(q, b), k) for p, q, k in plan if q > a and p < b]
        (run / f"fw_{a}_{b}.json").write_text(json.dumps(W if small else {}))
        # camera motion per shot, measured on the whole shot like the render does (its first 1500 frames if it is longer)
        if S["steady"] == "auto":
            mo = {}
            for x, y in zip([a] + inner, inner + [b]):
                y2 = min([c for c in cuts if c > x] + [n]); x0 = s if x == a else x; y2 = min(y2, max(y, x0 + 1500))
                mo[x] = HM.shot_motion(src, x0, y2, [])[x0]
            (run / f"mo_{a}_{b}.json").write_text(json.dumps(mo))
        out = Path(m["out"]); args = pipeline_args(H, src, out, size, S, run / "job.json", m.get("crf", 14))
        if S["small_faces"] == "span" and not args.span: send("note", id=self.id, kind="no_span")
        args.resident = self.resident(size, (info["width"], info["height"]), m["memory_gb"]); args.face_dir = run; args.upright, args.late, args.seen = upright, late, max(a, f0 - 16); me = self; live = {}
        total = b - a; mean = []

        class Writer(self.writer_class):
            """the pipeline's writer + progress, cancel, a keyframe every 24 frames (quick scrubbing), a brightness check"""
            def __init__(w, *x, **k):
                super().__init__(*x, **k); live["writer"] = w; w.s.codec_context.gop_size = 24; w.n_seen = 0
                w.s.options = {**w.s.options, "x264-params": w.s.options["x264-params"] + ":keyint=24"}

            def commit(w):
                if w.n_seen % 16 == 0: p = w.stage[w.sn][:w.h].to(torch.int32).float(); mean.append((w.n_seen, p.mean(), p.std()))
                w.n_seen += 1; super().commit()
                if w.n_seen % 4 == 0 or w.n_seen == total: me.say("upscaling", w.n_seen, total)

        class Reader(self.reader_class):
            def __init__(r, *x, **k): super().__init__(*x, **k); live.setdefault("readers", []).append(r)

        self.R.Writer, H.Reader = Writer, Reader; self.say("upscaling", 0, total); stats = run / "stats.json"; t = time.time()
        part = Path(str(out) + ".part.mp4"); median = self.R.sl_median
        self.R.sl_median = self.whole_shots(src, (info["width"], info["height"]), a, s, cuts, n)
        try:
            H.render_segment(self.rt, args, info, self.R.settings(), dict(cuts=inner, frames=n), plan, a, b, out, stats)
        except BaseException:
            self.end_threads(live.get("readers", []), live.get("writer")); live.clear(); part.unlink(missing_ok=True); raise
        finally: self.R.Writer, H.Reader = self.writer_class, self.reader_class; self.R.sl_median = median
        st = json.loads(stats.read_text()); live.clear()
        if st["nan_count"] or not pictures_ok([(a + k, x, y) for k, x, y in mean], src, pts):
            out.unlink(missing_ok=True); raise Problem(BROKEN)
        self.clean(); peak = torch.cuda.own / sizing.GB if MAC else st["peak_reserved_gb"]      # (what is kept is no need of the render's)
        # shown is only what was asked for: the frames before it are the model's run-up, those after it what the last steps look ahead at
        return dict(file=str(out), first=a, lo=f0, hi=f1, size=list(size), output=list(S["output"]), peak_gb=round(peak, 2), resident=args.resident, skip=self.skip, nan=st["nan_count"], kept=bool(st.get("kept_frames")),
                    retries=st["alloc_retries"], render_s=round(time.time() - t, 2), rendered=total, certain=sure,
                    ms_per_frame=round(1000 * sum(st["sec"].values()) / total, 1), gpu=torch.cuda.get_device_name(), fps=[info["fps"].numerator, info["fps"].denominator])

    # ---- every version of a fixed area
    def upright(self, m, S, lo, hi, P, wh, cuts):
        """(hook that turns the tilted face inside the box upright or None, the pictures have that already)"""
        import numpy as np, hybrid_faces as HF, hybrid_upright as HU, av
        H, FX, torch, rt, src = self.H, self.FX, self.torch, self.rt, m["file"]; d = Path(m["work"]) / "fixfaces"
        d.mkdir(parents=True, exist_ok=True); FX.U.drop_broken(d); self.say("faces")
        with av.open(src) as c: wc, hc = c.streams.video[0].width, c.streams.video[0].height
        n = m["total"]; idx, F, th = FX._scan_dense(src, n, np.zeros(n, bool), lo, hi, d); r = wh[0] / wc; keep, auto = [], False
        for f0, f1, z, t, c, pa, *q in FX.tilted(idx, F, FX.track(idx, F, th, [lo, hi], wc), 24, 400, 20, wh=(wc, hc)):
            pa = [[i, x * r, y, s] for i, x, y, s in pa]; x = np.array(pa); k = x[:, 0].astype(int) - lo
            if np.mean((np.abs(x[:, 1] - P[k, 0]) < P[k, 2] / 2) & (np.abs(x[:, 2] - P[k, 1]) < P[k, 3] / 2)) < .5: continue
            if S["tilted"] == "on" and S["face_limit"][1] <= z <= 130 and t >= 35 and q[1] < .25: auto = True; continue
            keep.append((f0, f1, z, t, [c[0] * r, c[1], c[2] * r, c[3]], pa, *q))
        ew, eh = m["size"]; FC = rt.FC; a = pipeline_args(H, src, m["out"], m["size"], S, d / "job.json", 14)
        a.resident = self.resident(m["size"], wh, m["memory_gb"])
        if not keep:
            if a.resident < sizing.BLOCKS: a.resident = min(a.resident, 0); H.setup_engine(rt, a); self.clean()      # the model isn't needed: out of the way
            return None, auto
        self.say("upright"); H.setup_engine(rt, a)

        def read(f0, k):
            x = H.Reader(src, f0, k, wh, torch)
            try:
                for _ in range(k): self.say("upright"); yield x.get()
            finally: self.end_threads([x], None)
        with torch.inference_mode(), torch.cuda.device(rt.device):
            hook = HU.build(rt, FC, keep, read, lo, hi, cuts, wh, (m["output"][1], m["output"][0]), HF.PIECE, H.OV, H.WARM, print, eh * ew, 1000, 9)
        self.clean(); return hook, auto

    def fix(self, m):
        if MAC and self.kept: self.kept.clear()                                # room for the fix
        try: return self.guarded(m)
        except self.oom(): self.settle()
        self.clean(); self.lean = True                                         # once more with all of the model waiting in normal memory
        try: return self.guarded(m)
        finally: self.lean = False

    def guarded(self, m):
        if not MAC: return self.versions(m)
        self.load(); from mac_torch import out_of_memory
        with out_of_memory(): return self.versions(m)                          # (Metal has no error of its own for that)

    def oom(self):
        return self.torch.OutOfMemoryError if self.rt else ()

    def versions(self, m):
        """the area of m["path"] (a box per frame, source pixels) as it is now and in every version that fits, as clips: raw_* (what gets
        blended in), view_* (zoomed in, following the box, for the comparison), full_* (the whole picture with the fix)"""
        import numpy as np, recavsr_util as U, hybrid_span, fixes as X
        t0 = time.time(); self.learned, self.skip = m.get("learned", ()), False; self.load()
        H, FX, R, torch = self.H, self.FX, self.R, self.torch; self.index_for(m["file"], m["index"]); S = m["settings"]
        src, lo, hi, n = m["file"], m["lo"], m["hi"], m["hi"] - m["lo"]
        torch.cuda.set_per_process_memory_fraction(min(1.0, max(.05, m["memory_gb"] / (torch.cuda.get_device_properties(0).total_memory / sizing.GB))))
        info = U.probe(src); wh = (info["width"], info["height"]); ow, oh = m["output"]; fps = info["fps"]; out = Path(m["out"])
        out.mkdir(parents=True, exist_ok=True)
        P = np.array(m["path"], np.float32); whole = m["whole"]; Q = P * np.array([ow / wh[0], oh / wh[1]] * 2, np.float32)
        f = X.feather_of(Q, whole); rg = X.region_of(Q, f, (ow, oh))
        (out / "fix.json").write_text(json.dumps(dict(lo=lo, hi=hi, out=[ow, oh], region=rg, feather=f, whole=whole,
                                                      fade=[lo not in m["edges"], hi not in m["edges"]], path=np.round(Q, 2).tolist())),
                                      encoding="utf8")
        H.Reader.deblock = bool(S["deblock"]); hook, auto = self.upright(m, S, lo, hi, P, wh, []); span = hybrid_span.MODEL.exists()
        names = ["current"] + ["upright"] * bool(hook) + ["span"] * span + ["bicubic"]
        # the zoomed view: the picture's shape, the box in its middle, moving smoothly with it
        bw, bh = Q[:, 2].max(), Q[:, 3].max(); vh = max(1.7 * bh, 1.7 * bw * oh / ow, 200); vw = vh * ow / oh
        if whole or vh >= oh: vw, vh = ow, oh
        vw, vh = int(vw) // 2 * 2, int(vh) // 2 * 2; k = np.hanning(19)[1:-1]; k /= k.sum()
        V = np.stack([np.convolve(np.pad(Q[:, j], 8, mode="edge"), k, "valid") for j in (0, 1)], 1)
        V = np.stack([np.clip(V[:, 0] - vw / 2, 0, ow - vw), np.clip(V[:, 1] - vh / 2, 0, oh - vh)], 1).astype(int) // 2 * 2
        dev, F, M = self.rt.device, self.rt.F, (876., 896.); lw = torch.tensor([.2126, .7152, .0722], device=dev).view(3, 1, 1); W, readers = {}, []

        def planes(x):                                                         # (3, H, W) in 0..1 -> I420 10 bit, as hybrid_facefix.Mixer
            Y = (x * lw).sum(0); B = F.avg_pool2d(torch.stack([(x[2] - Y) / 1.8556, (x[0] - Y) / 1.5748])[None], 2)[0]
            return torch.cat([64 + M[0] * Y, (512 + M[1] * B).reshape(oh // 2, ow)])

        def rgb8(I):
            Y = (I[:oh] - 64) / M[0]
            B = F.interpolate((I[oh:].reshape(1, 2, oh // 2, ow // 2) - 512) / M[1], size=(oh, ow), mode="bilinear")[0]
            r, b = Y + 1.5748 * B[1], Y + 1.8556 * B[0]
            return (torch.stack([r, (Y - .2126 * r - .0722 * b) / .7152, b], -1).clamp(0, 1) * 255).round().to(torch.uint8)

        def turned(I, i):                                                      # only what the upright run changes
            c = rgb8(I); a = planes(c.permute(2, 0, 1).float() / 255); hook(i, c); return I + planes(c.permute(2, 0, 1).float() / 255) - a
        big = lambda s: F.interpolate(s.to(dev).permute(2, 0, 1)[None].float(), size=(oh, ow), mode="bicubic").clamp(0, 255)[0] / 255
        host = lambda I: I.add(.5).clamp(0, 1023).to(torch.int32).cpu().numpy().astype(np.uint16)
        self.say("versions", 0, n); mix = FX.Mixer(torch, F, dev, H.Fixer, wh, (ow, oh), {}, None, span)
        base = X.Clip(m["base"]["file"], m["base"]["first"]); masks = X.Patch(out, "current")
        try:
            for v in names: W["raw_" + v] = X.Out(out / f"raw_{v}.mp4", rg[2], rg[3], fps, 4); W["view_" + v] = X.Out(out / f"view_{v}.mp4", vw, vh, fps, 12)
            for v in names[1:]: W["full_" + v] = X.Out(out / f"full_{v}.mp4", ow, oh, fps, 14)
            W["view_original"] = X.Out(out / "view_original.mp4", vw, vh, fps, 12)
            readers += [H.Reader(src, lo, n, wh, torch), R.Reader(src, lo, n, wh, torch)]
            with torch.inference_mode():
                for i in range(n):
                    if i % 4 == 0: self.say("versions", i, n)
                    s, o = readers[0].get(), readers[1].get(); b = base.get(lo + i); cx, cy, w, h = map(float, P[i])
                    z = (*map(int, V[i]), vw, vh); mk = masks.mask(lo + i)
                    W["raw_current"].add(X.cut_out(b, *rg)); W["view_current"].add(X.cut_out(b, *z))
                    W["view_original"].add(X.cut_out(host(planes(big(o))), *z))
                    for v in names[1:]:
                        if v == "bicubic": I = planes(big(s))
                        elif v == "span": I = planes(mix._face(i, s, [(cx, cy, max(w, h) / 2, 1.)])[0])
                        else: I = turned(torch.from_numpy(b.astype(np.int32)).to(dev).float(), i)
                        raw = X.cut_out(host(I), *rg); y = b.copy(); X.put_in(y, raw, mk, rg)
                        W["raw_" + v].add(raw); W["full_" + v].add(y); W["view_" + v].add(X.cut_out(y, *z))
        finally:
            self.end_threads(readers, None); base.close()
            for w in W.values(): w.close()
        self.clean()
        send("fix_done", id=self.id, versions=names, upright_already=auto, size=[vw, vh], seconds=round(time.time() - t0, 2),
             peak_gb=round(torch.cuda.max_memory_reserved() / 2 ** 30, 2))

    # ---- main loop
    def run(self):
        import queue
        Q, off = queue.Queue(), set()

        def listen():
            for line in IN:
                try: m = json.loads(line)
                except ValueError: continue
                if m.get("cmd") == "cancel":
                    off.add(m.get("id"))                                       # (it may still be waiting for its turn)
                    if m.get("id") in (None, self.id): self.cancel.set()
                elif m.get("cmd") == "quit": break
                else: Q.put(m)
            os._exit(0)                                                        # the window is gone or wants the memory back
        threading.Thread(target=listen, daemon=True).start(); send("ready", version=1)
        while True:
            m = Q.get(); self.cancel.clear(); self.id = m.get("id")
            try:
                if self.id is not None and self.id in off: raise Cancelled
                if m.get("cmd") == "preview": self.preview(m)
                elif m.get("cmd") == "build": self.build(m)
                else: self.fix(m)
            except Cancelled: self.clean_safe(); send("cancelled", id=self.id)
            except Problem as e: self.clean_safe(); send("error", id=self.id, kind="problem", text=str(e))
            except Exception as e:
                import traceback; traceback.print_exc(); sys.stderr.flush(); text = f"{type(e).__name__}: {e}"
                full = type(e).__name__ == "OutOfMemoryError"; del e; self.clean_safe()
                send("error", id=self.id, **(dict(kind="problem",
                                                  text=NO_ROOM + " Close other programs or raise the memory limit under More.")
                                             if full else dict(kind="crash", text=text[:300])))
            self.id = None

    def clean_safe(self):
        if self.rt: self.clean()


if __name__ == "__main__":
    Engine().run()
