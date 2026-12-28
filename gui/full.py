"""The full render, in a process of its own, so that it can go on when the window is closed.

  python -I -X utf8 gui/full.py DATA_DIR PROJECT_DIR

Runs the steps of hybrid_recavsr.main() with the same code. What differs is how the video is stored on the way: in parts of about a
minute (c_<first>_<end>.mp4), so a pause, a crash or a reboot loses little even in a shot of an hour. To go on in the middle of a
shot, it starts again at an earlier restart point and drops those frames: the picture is the same as without the pause.

PROJECT_DIR/render.json         what to render (written by the window)
PROJECT_DIR/render_status.json  how far it is (written here, twice a second)
PROJECT_DIR/render_stop         appears: finish the part at once and end
PROJECT_DIR/render_sleep        there: the PC may sleep (else it is kept awake while this runs)
"""
import collections, ctypes, json, os, subprocess, sys, threading, time
from pathlib import Path

sys.dont_write_bytecode = True; sys.path.insert(0, str(Path(__file__).resolve().parent))
import engine as EN                                # sets up the output, the kernel cache and the import path; loads no torch
import fixes, live, sizing
from engine import BROKEN, NO_ROOM, Problem, ROOT
from live import lock_name, read_json

MAC = sys.platform == "darwin"
if MAC: import platform_mac as PM
PART_MIN, PART_MAX = 1000, 2000                    # frames per part: ends at the first cut after PART_MIN, else at PART_MAX
SEG = 3000                                         # the pipeline's segments: shorter than its 6000, so the first picture comes sooner
WARM = 64                                          # frames a restart in mid-shot needs before its first kept frame
POSE = 20000                                       # frames per run of the search for missed heads
KEEP_FREE_GB = 1.0


class Stop(Exception): pass


class Full:
    def __init__(self, d):
        self.d, self.spec, self.E = d, read_json(d / "render.json"), EN.Engine(); self.status = {}; self.lock = threading.RLock(); self.wrote = 0.0
        self.stop_seen, self.looked, self.bad, self.sender = False, 0.0, None, None
        self.fresh, self.clock, self.marks, self.tested = 0, collections.deque(maxlen=1500), {}, False; self.made, self.flow = 0, collections.deque(maxlen=1500)
        self.put(state="running", stage="starting", done=0, total=0, fps=0.0, text="", now=True)
        EN.send = self.heard                       # the engine's messages are for a window; here they go into the status

    # ---- telling the window
    def put(self, now=False, **kw):
        with self.lock:
            if "prep" in kw: kw["prep"] = max(kw["prep"], self.status.get("prep", 0))      # (later parts of the video are searched too)
            self.status.update(kw)
            if not now and time.time() - self.wrote < 0.5: return
            self.wrote = time.time(); f = self.d / "render_status.json"; tmp = f.with_suffix(".tmp"); tmp.write_text(json.dumps(self.status), encoding="utf8")
            for _ in range(20 if now else 2):
                try: os.replace(tmp, f); break
                except PermissionError: time.sleep(.02)        # the window is reading it

    def heard(self, event, **kw):
        if event == "progress" and kw.get("stage") == "optimizing": self.put(opt=[kw["done"], kw["total"]], prep=.85 + .15 * kw["done"] / max(1, kw["total"]))

    def stopping(self):
        if not self.stop_seen and time.time() - self.looked > .25: self.looked = time.time(); self.stop_seen = (self.d / "render_stop").exists()
        return self.stop_seen

    def checkpoint(self):
        if self.bad: raise Problem(self.bad)
        if self.stopping(): raise Stop

    def wait(self, ready):
        while not ready(): self.checkpoint(); time.sleep(.1)

    # ---- everything before the first frame
    def prepare(self):
        self.put(stage="scanning", now=True)
        import hybrid_recavsr as H, hybrid_facefix as FX, hybrid_faces as HF, hybrid_pose as HP, recavsr_util as U, segments as RR
        self.H, self.FX, self.HF, self.HP, self.U = H, FX, HF, HP, U; m, S = self.spec, self.spec["settings"]
        if HF.CV not in sys.path: sys.path.append(HF.CV)
        HP.DIR = self.d; self.E.index_for(m["file"], self.d / "index.npy"); FX.LO, FX.HI = S["face_limit"]; self.src = m["file"]; self.info = U.probe(self.src)
        if S["format"] != "x264": os.environ["RENDER_CODEC"], os.environ["SVT_CRF"] = S["format"], str(S["crf"])
        extra = ["--seg", str(SEG), "--small-face", str(0 if S["small_faces"] == "ai" else FX.LO - 2), "--start", str(m.get("start", 0)),
                 "--frames", str(m.get("frames", 0))]
        extra += ["--codec", S["format"]] + (["--av1-crf", str(S["crf"])] if S["format"] == "av1" else [])
        self.blend = S["small_faces"] != "ai"
        self.a = a = EN.pipeline_args(H, self.src, m["out"], m["size"], S, self.d / "x" / "jobs.json",
                                      S["crf"] if S["format"] != "av1" else 14, extra)
        notes = ["no_span"] if S["small_faces"] == "span" and not a.span else []
        a.no_face_blend = not self.blend and a.tilted == "off"
        if self.blend and not a.no_pose:
            import torch
            # never download by itself
            if not (Path(torch.hub.get_dir()) / "checkpoints" / "keypointrcnn_resnet50_fpn_coco-fc266e95.pth").exists():
                a.no_pose = a.no_pose_model = True; notes.append("no_pose")
        if not self.blend: a.no_pose = True
        self.put(notes=notes)
        self.scan, self.total, self.A, self.B, self.plan, self.segs, self.work = H.prepare(a, self.info, self.d, self.d)
        self.work.mkdir(exist_ok=True); (self.work / "plan.json").write_text(json.dumps(self.plan)); (self.work / "scan.json").write_text(json.dumps(self.scan))
        self.fixes = [fixes.Patch(**p).within(self.A, self.B) for p in m.get("fixes", [])]
        self.fixed = read_json(self.work / "fixes_done.json", {})                      # part -> ids of the fixes that are in it
        self.job = RR.Job(self.work, self.segs); self.med = {int(k): v for k, v in read_json(self.work / "medians.json", {}).items()}
        for f in [*self.work.glob("*.part.mp4"), *self.work.glob("last.mp4")]: f.unlink()
        for s in self.segs:                                                # parts that are whole; anything after a gap is of no use
            L = self.chain(s); x = L[-1][1] if L else s["a"]
            for p in self.parts():
                if s["a"] <= p[0] < s["b"] and p not in L: self.remove(p[2])
            if x == s["b"]: self.job.ok_file(s).write_text("{}")
            else: self.job.ok_file(s).unlink(missing_ok=True)
        self.put(work=self.work.name, total=self.B - self.A, done=self.done_frames(), prep=.1, now=True); self.checkpoint()

    def parts(self):
        return sorted((int(f.stem.split("_")[1]), int(f.stem.split("_")[2]), f) for f in self.work.glob("c_*_*.mp4"))

    def chain(self, s):
        """the finished parts from s.a on, without a gap; one that can't be read is thrown away. (They got their names after they were counted:
        what the file's own table says is enough here, reading them all would take minutes after hours of render.)"""
        x, L = s["a"], []
        for a, b, f in self.parts():
            if a != x or b > s["b"]: continue
            if self.length(f) != b - a: self.remove(f); break
            x = b; L.append((a, b, f))
        return L

    def covered(self, s):
        """frames [s.a, x) are finished"""
        L = self.chain(s); return L[-1][1] if L else s["a"]

    def remove(self, f): self.when_free(lambda: f.unlink(missing_ok=True))       # a part that is of no use

    def when_free(self, act):
        """act() on a finished part. The window may be showing it: it lets go when it sees the stage 'fixing'"""
        for k in range(150):
            try: act(); return
            except PermissionError:
                if k == 149: raise Problem("A finished part is in use by another program. Close it there, then resume.")
                self.put(stage="fixing", work=self.work.name, now=not k); self.checkpoint(); time.sleep(.2)

    @staticmethod
    def length(f):
        import av
        try:
            with av.open(str(f)) as c: return c.streams.video[0].frames
        except Exception: return -1

    def done_frames(self): return sum(b - a for a, b, _ in self.parts())

    # ---- the search for heads the face detector missed: a process of its own, before the frames that need it
    def pose(self, g):
        a, b = self.groups[g]
        if self.HP.ensure(self.src, a, b, gpu=False) is None:
            self.put(stage="heads", heads=0, now=True); out = self.d / f"pose_{self.U.source_key(self.src)}_{a}_{b}.json"
            p = subprocess.Popen([sys.executable, "-I", "-X", "utf8", str(ROOT / "hybrid_pose.py"), self.src, str(out), "--start", str(a),
                                  "--end", str(b)], cwd=str(ROOT), stdin=subprocess.DEVNULL)
            def ended():
                try: x = min(1., int(out.with_suffix(".count").read_text()) / max(1, b - a)); self.put(heads=x, prep=.1 + .4 * x)
                except (OSError, ValueError): pass
                return p.poll() is not None
            try: self.wait(ended)
            except BaseException: p.kill(); p.wait(); raise
            if p.returncode: raise Problem(f"The search for faces failed. Details are in {self.d / 'render.log'}.")
        self.posed[g].set()

    def group_of(self, s): return next(i for i, (a, b) in enumerate(self.groups) if a <= s["a"] < b)

    # ---- one stretch of the video
    def warm_start(self, s, x):
        """the restart point from which frames from x on come out as if nothing had happened"""
        c = max([s["a"]] + [k for k in self.scan["cuts"] if s["a"] < k <= x])
        if c == x: return x
        lo = max(c, x - WARM); T = read_json(self.work / f"tilted_{s['a']}_{s['b']}.json", []) if self.a.tilted == "upright" else []
        # upright faces are redone from where they appear
        while (t := min((max(c, t[0] - 8) for t in T if t[0] - 8 < lo <= t[1] + 8), default=lo)) < lo:
            lo = t
        return max(p[0] for p in self.plan if c <= p[0] <= lo)

    def derive(self, s, a1):
        """the segment's face and motion files, cut to start at a1"""
        r, W, (a, b) = self.work / "resume", self.work, (s["a"], s["b"]); r.mkdir(exist_ok=True)
        if not self.a.no_face_blend:
            w = read_json(W / f"fw_{a}_{b}.json"); (r / f"fw_{a1}_{b}.json").write_text(json.dumps({k: v for k, v in w.items() if int(k) >= a1}))
            (r / f"tilted_{a1}_{b}.json").write_text(json.dumps([t for t in read_json(W / f"tilted_{a}_{b}.json", []) if t[1] >= a1]))
        if self.a.mc_lock == "auto":
            mo = {int(k): v for k, v in json.loads((W / f"mo_{a}_{b}.json").read_text()).items()}; c = max(k for k in mo if k <= a1)
            (r / f"mo_{a1}_{b}.json").write_text(json.dumps({a1: mo[c], **{k: v for k, v in mo.items() if k > a1}}))
        return r

    def stretch(self, s, x):
        """render frames [x, s.b): everything that gets finished is kept, however this ends"""
        E, H, R, a, W = self.E, self.H, self.E.R, self.a, self.work; A1, B = self.warm_start(s, x), s["b"]; n = B - A1; me = self; seen = {}
        before = self.done_frames()
        if not a.no_face_blend:
            f, err = W / f"fw_{s['a']}_{B}.json", W / "fw_error.txt"
            if not f.exists(): self.put(stage="faces", prep=.7, now=True)
            def ready():
                if err.exists(): raise Problem(f"The face check failed. Details are in {self.d / 'render.log'}.")
                return f.exists()
            self.wait(ready)
        run = W
        if A1 != s["a"]:
            if a.mc_lock == "auto": import hybrid_motion; hybrid_motion.segment_motion(self.src, s["a"], B, self.scan["cuts"], W)
            run = self.derive(s, A1)
        a.worker = str(run / "jobs.json"); a.face_dir = None if a.no_face_blend else run
        cuts = self.scan["cuts"]; self.clock.clear(); self.put(stage="upscaling" if A1 == x else "catching_up", prep=.85, now=True)

        if MAC: self.began = getattr(self, "began", None) or time.time(); self.flow.clear()

        def median(rt, store, lo, hi):
            """steadiness threshold of a shot: from its first frames, also when we start later"""
            k = max([s["a"]] + [c for c in cuts if c <= A1 + lo])
            if k not in me.med: me.med[k] = old_median(rt, store, lo, hi); (W / "medians.json").write_text(json.dumps(me.med))
            return me.med[k]

        class Post(R.Post):
            def __init__(p, *q, **k): seen["post"] = p; super().__init__(*q, **k)

        class Writer(E.writer_class):
            """the pipeline's writer, but into parts; knows when to stop; hands copies to the live view"""
            def __init__(w, rt, path, *q, **k):
                w.part, w.k, w.first, w.dropped, w.c, w.s, w.last = path, 0, A1, 0, None, None, (0, 0); super().__init__(rt, path, *q, **k); seen["writer"] = w

            def open(w, path): pass                                        # opened with the first frame that is kept

            def commit(w):
                if w.err: raise w.err
                if w.n + w.sn == 0 and me.fixes:                               # fixed areas go in after everything else, before the only encode
                    own = w.hook

                    def hook(k, plane):
                        if own: own(k, plane)
                        for f in me.fixes:
                            if A1 + k >= x and not f.undo and f.lo <= A1 + k < f.hi: f.blend_gpu(E.torch, A1 + k, plane, me.info["fps"])
                    w.hook = hook
                me.checkpoint(); p, i = w.stage[w.sn], A1 + w.n + w.sn; super().commit(); me.frame(i, p, w.w, w.h, i >= x, before + i + 1 - x)

            def _enc(w):
                fr = 0
                try:
                    while (fr := w.q_enc.get()) is not None:
                        i = A1 + w.k; w.k += 1; t = time.perf_counter()
                        if i < x: continue
                        if w.c is None: super().open(w.part); w.first = i
                        fr.pts = i - w.first
                        for p in w.s.encode(fr): w.c.mux(p)
                        m = i + 1 - w.first
                        if i + 1 < B and (m >= PART_MAX or (m >= PART_MIN and i + 1 in cutset)): w.finish()
                        w.enc_busy += time.perf_counter() - t
                    if w.c is not None: w.finish(keep=w.k == n)
                except BaseException as e:
                    w.err = w.err or e
                    while fr is not None and w.q_enc.get() is not None: pass

            def finish(w, keep=False):
                """close this part and give it its name; keep: the last one of the stretch, which render_segment checks itself"""
                for p in w.s.encode(): w.c.mux(p)
                w.c.close(); w.c = None; e = A1 + w.k; w.last = (w.first, e); w.dropped = n - (e - w.first)
                if int(seen["post"].nan): Path(w.part).unlink(); raise RuntimeError("NaN in the picture")
                if not keep: me.store(Path(w.part), w.first, e)

        class Reader(E.reader_class):
            def __init__(r, *q, **k): super().__init__(*q, **k); seen.setdefault("readers", []).append(r)

            def get(r):
                me.checkpoint(); return super().get()
        cutset = set(cuts); old_median, old_post = R.sl_median, R.Post; out, stats = W / "last.mp4", W / "last.json"
        R.Writer, R.Post, R.sl_median, H.Reader = Writer, Post, median, Reader
        try: H.render_segment(E.rt, a, self.info, R.settings(), self.scan, self.plan, A1, B, out, stats)
        except BaseException:
            E.end_threads(seen.get("readers", []), seen.get("writer")); raise
        finally:
            R.Writer, R.Post, R.sl_median, H.Reader = E.writer_class, old_post, old_median, E.reader_class
            for f in self.fixes:
                f.close()
                if not f.undo: fixes.accept(f.folder)
            first = seen["writer"].last[0] if "writer" in seen else x; seen.clear()
        st = json.loads(stats.read_text())
        if st["nan_count"]: out.unlink(); raise RuntimeError("NaN in the picture")
        self.store(out, first, B)
        self.put(stats=dict(peak_gb=round(max(st["peak_reserved_gb"], self.status.get("stats", {}).get("peak_gb", 0)), 2), nan=0,
                            retries=self.status.get("stats", {}).get("retries", 0) + st["alloc_retries"]))
        self.measured()

    def store(self, f, a, b):
        got = self.U.packets(f)
        if got != b - a: f.unlink(missing_ok=True); raise RuntimeError(f"part [{a}, {b}) has {got} frames")
        with open(f, "r+b") as h: os.fsync(h.fileno())
        name = f"c_{a:08d}_{b:08d}.mp4"; self.note_fixes(name, [p.id for p in self.fixes if not p.undo and p.lo < b and p.hi > a])
        os.replace(f, self.work / name); import shutil
        if (PM.free_gb(self.work) if MAC else shutil.disk_usage(self.work).free / 2 ** 30) < KEEP_FREE_GB: self.bad = "The disk is almost full. Free up some space, then resume."

    def note_fixes(self, name, ids):
        self.fixed[name] = ids; t = self.work / "fixes_done.tmp"; 
        with open(t, "w") as h: h.write(json.dumps(self.fixed)); h.flush(); os.fsync(h.fileno())
        os.replace(t, self.work / "fixes_done.json")

    def late_fixes(self):
        """fixes that were approved or taken back during a pause, when their part was finished already"""
        for a, b, f in self.parts():
            has = self.fixed.get(f.name, []); P = [p for p in self.fixes if p.lo < b and p.hi > a]
            undo = [p for p in P if p.undo and p.id in has]; new = [p for p in P if not p.undo and p.id not in has]
            if not undo and not new: continue
            out_patches = lambda L: [p if p.undo else fixes.Patch(p.folder, p.version, True, p.id, p.out).within(self.A, self.B) for p in L]
            top = [p for i, p in enumerate(P) if p.id in has and any(q in new and q.lo < p.hi and q.hi > p.lo for q in P[:i])]      # what lies on a new one
            self.put(stage="fixing", now=True); out, _ = fixes.unwind([p for p in P if p.id in has], undo + top); t = self.work / "fix.part.mp4"
            put = [p for p in P if p in new or p in out and p not in undo]
            fixes.splice(f, t, out_patches(out) + put, a, self.a.crf, self.a.preset, lambda d, n: self.checkpoint())
            if self.U.packets(t) != b - a: raise RuntimeError("a fixed part has the wrong length")
            with open(t, "r+b") as h: os.fsync(h.fileno())
            self.when_free(lambda: os.replace(t, f))
            for p in put: fixes.accept(p.folder)
            self.note_fixes(f.name, [i for i in has if i not in [p.id for p in undo]] + [p.id for p in new])

    # ---- every finished frame
    def frame(self, i, plane, w, h, kept, done):
        if MAC: self.made += 1; self.flow.append((time.time(), self.made + self.E.rt.waiting))
        if not kept: return
        t = time.time(); self.fresh += 1; self.clock.append(t)
        if self.sender is None and self.spec.get("live"): self.sender = live.Sender(self.E.torch, self.spec["live"])
        if self.sender: self.sender.frame(i, plane, w, h)
        if self.fresh < 240 and self.fresh % 16 == 1: p = plane[:h].to(self.E.torch.int32).float(); self.marks[i] = (p.mean(), p.std())
        if self.fresh == 240: threading.Thread(target=self.look, args=(dict(self.marks),), daemon=True).start()
        k = self.clock; fps = (len(k) - 1) / (k[-1] - k[0]) if len(k) > 60 and k[-1] > k[0] else 0.0
        if MAC and fps: a, b = self.flow[0], self.flow[-1]; fps = max(.01, (b[1] - a[1]) / (b[0] - a[0]))      # two pieces at a time: the second one's frames come out all at once
        self.put(stage="upscaling", done=done, frame=i, fps=round(fps, 2), fresh=self.fresh, opt=None if fps else self.status.get("opt"), **(dict(waiting=self.E.rt.waiting) if MAC else {}))
        if self.fresh == 500: self.measured()

    def look(self, marks):
        try:
            if not EN.pictures_ok([(k, m, s) for k, (m, s) in marks.items()], self.src, self.E.pts):
                self.bad = BROKEN
        except Exception as e: print("picture check:", repr(e), flush=True)

    def measured(self):
        """peak memory and speed so far, for better estimates (kept on this PC)"""
        t = self.E.torch; k = self.clock
        if len(k) < 300: return
        s, e = k[len(k) // 4], k[-1]; ms = 1000 * (e - s) / (len(k) - 1 - len(k) // 4)
        if MAC: ms = 1000 * (e - self.began) / (self.made + self.E.rt.waiting)      # with those made again after a pause, and those that wait for their turn
        self.put(measured=dict(run=self.spec["id"], gpu=t.cuda.get_device_name(), size=self.spec["size"], src=self.spec["source"], peak_gb=round(max(t.cuda.max_memory_reserved() / 2 ** 30, self.status.get("stats", {}).get("peak_gb", 0)), 2),
                               ms_per_frame=round(ms, 1), frames=self.fresh, resident=self.a.resident, skip=self.a.skip_frames), now=True)

    # ---- all of it
    def render(self):
        a, E = self.a, self.E; import numpy as np, torch
        if MAC: from mac_torch import TORCH as torch; E.check = self.checkpoint            # (asked much more often than frames are finished)
        self.groups, self.posed = [], []
        for s in self.segs:
            if self.groups and self.groups[-1][1] - self.groups[-1][0] < POSE: self.groups[-1][1] = s["b"]
            else: self.groups.append([s["a"], s["b"]])
        self.posed = [threading.Event() for _ in self.groups]; ready = threading.Event(); todo = [s for s in self.segs if not self.job.ok_file(s).exists()]
        if not todo: return
        if a.no_pose: [e.set() for e in self.posed]
        if not a.no_face_blend:
            self.H.scan_faces_ahead(a, self.info, self.scan, self.plan, self.segs, self.job, self.work, ready,
                                    lambda s: self.posed[self.group_of(s)].wait(), self.blend)
        def heads(k):
            for s in todo[k:k + 3]:
                g = self.group_of(s)
                if not self.posed[g].is_set(): self.pose(g)
        heads(0); ready.set(); self.put(stage="starting", prep=.5, now=True); E.before = E.kernels(); E.skip = a.skip_frames
        quiet = threading.Event(); threading.Thread(target=E.watch, args=(quiet,), daemon=True).start()
        E.load(); E.slow and self.put(notes=self.status.get("notes", []) + ["no_neural"]); total = torch.cuda.get_device_properties(0).total_memory / sizing.GB; E.pts = np.load(self.d / "index.npy", mmap_mode="r")
        E.learned = self.spec.get("learned", ()); a.resident = E.resident(self.spec["size"], (self.info["width"], self.info["height"]), self.spec["memory_gb"])
        torch.cuda.set_per_process_memory_fraction(min(1.0, max(.05, self.spec["memory_gb"] / total)))
        for k, s in enumerate(todo):
            fails = 0
            while (x := self.covered(s)) < s["b"]:
                heads(k); self.checkpoint(); err = None
                try: self.stretch(s, x)
                except (Stop, Problem): raise
                except Exception as e:
                    import traceback; traceback.print_exc(); sys.stderr.flush(); E.settle()
                    err = "memory" if isinstance(e, torch.OutOfMemoryError) else "disk" if getattr(e, "errno", 0) == 28 else f"{type(e).__name__}: {e}"
                    del e
                if err:
                    E.clean(); self.checkpoint(); fails = 1 if self.covered(s) - x > 200 else fails + 1
                    if err == "disk": raise Problem("The disk is full. Free up some space, then resume.")
                    if err == "memory" and a.resident >= 0: a.resident = -1; fails = 0; continue      # once more with all of the model waiting in normal memory
                    if fails >= 2: raise Problem(NO_ROOM + " Close other programs or raise the memory limit. Then resume." if err == "memory"
                                                 else f"The render stopped because of an error. Details are in {self.d / 'render.log'}.")
            self.job.ok_file(s).write_text("{}")
        quiet.set()

    def join(self):
        import av
        E = self.E; E.rt = None; self.late_fixes(); self.put(stage="joining", joined=0, done=self.B - self.A, now=True)
        out = Path(self.spec["out"]); k = 2; P = self.parts()
        assert P[0][0] == self.A and P[-1][1] == self.B and all(p[1] == q[0] for p, q in zip(P, P[1:])), P
        while out.exists(): out = Path(self.spec["out"]).with_stem(f"{Path(self.spec['out']).stem} ({k})"); k += 1

        def on(n): self.put(joined=n); self.checkpoint()
        try: mode = self.H.join(self.a, self.info, self.scan, self.A, self.B - self.A, [f for _, _, f in P], out, on)
        except BaseException as e:
            for f in (out.with_name(out.stem + ".video.part.mp4"), out.with_name(out.stem + ".part.mp4")): f.unlink(missing_ok=True)
            if isinstance(e, (SystemExit, OSError, av.error.FFmpegError)):
                raise Problem(f"The finished parts couldn't be joined: {e}. Resume to try again.")
            raise
        self.put(state="done", stage="done", out=str(out), audio=mode, fixes=[p.id for p in self.fixes if not p.undo], preset=self.a.preset,
                 finished=int(time.time()), now=True)
        for f in [f for _, _, f in P] + list(self.work.glob("dense_*")):
            try: f.unlink(missing_ok=True)
            except OSError: pass                                           # the window is showing it: it deletes the rest (Render._sweep)

    def keep_awake(self):
        """a thread of its own: Windows keeps the PC awake for as long as the thread that asked says so"""
        if MAC: awake = PM.Awake(); set_ = lambda x: awake(x == 0x80000001)
        else: set_ = ctypes.windll.kernel32.SetThreadExecutionState
        was = None
        while True:
            want = not (self.d / "render_sleep").exists()
            if want != was: set_(0x80000001 if want else 0x80000000); was = want
            time.sleep(1)

    def run(self):
        threading.Thread(target=self.keep_awake, daemon=True).start()
        try: self.prepare(); self.render(); self.join()
        except Stop: self.put(state="paused", text="", now=True)
        except (Problem, SystemExit) as e: self.put(state="failed", text=str(e), now=True)
        except BaseException as e:
            import traceback; traceback.print_exc(); sys.stderr.flush()
            self.put(state="failed", text=f"The render stopped because of an error ({type(e).__name__}). Details are in {self.d / 'render.log'}.", now=True)


if __name__ == "__main__":
    D = Path(sys.argv[2])
    if MAC:
        if mine := PM.lock(PM.render_lock(D), 1):                             # not free: one is running already
            F = Full(D); F.run(); PM.forget_memory(F.spec.get("live") or "")
        sys.stderr.flush(); os._exit(0)
    K = ctypes.WinDLL("kernel32", use_last_error=True); K.CreateMutexW.restype = ctypes.c_void_p
    mutex = K.CreateMutexW(None, 1, lock_name(D))
    if ctypes.get_last_error() != 183: Full(D).run()                       # 183: one is running already
    sys.stderr.flush(); os._exit(0)
