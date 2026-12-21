"""Background look at a newly opened video, in a low-priority process of its own:
  python -I -X utf8 gui/analyse.py VIDEO FOLDER
1. index.npy: the timestamp of every frame (exact frame numbers)   2. timing and interlacing   3. scene cuts (scan_<key>.json)
4. faces in about one frame per two seconds (faces_<key>.json): the spots to check, and what a full render needs first
Prints one JSON object per line: index, timing, interlaced, cuts, faces, scanned, failed. Ends with its stdin, so it never outlives the window."""
import json, os, sys, threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]; sys.dont_write_bytecode = True; sys.path.insert(0, str(ROOT))
OUT = os.fdopen(os.dup(1), "w", encoding="utf8", buffering=1); os.dup2(2, 1); sys.stdout = sys.stderr
IN = os.fdopen(os.dup(0), "r", encoding="utf8"); _nul = os.open(os.devnull, os.O_RDONLY); os.dup2(_nul, 0)   # on Windows a thread waiting on
#                                       stdin blocks every library and child process that only looks at that handle
import av, numpy as np
import deinterlace as D, recavsr_util as U


def send(event, **kw): OUT.write(json.dumps(dict(event=event, **kw)) + "\n"); OUT.flush()


def index(src, out):
    if out.exists(): return np.load(out, mmap_mode="r")
    import array
    with av.open(src) as c:
        a = array.array("q", (p.pts for p in c.demux(c.streams.video[0]) if p.pts is not None))
    P = np.sort(np.frombuffer(a, np.int64)); tmp = out.with_suffix(".tmp.npy"); np.save(tmp, P); os.replace(tmp, out); return P


def interlaced(src, P):
    """(share of frames ffmpeg's idet filter calls interlaced, over 10 spots of the video, or None if it can't tell; which half comes first)"""
    n = yes = top = 0
    with av.open(src) as c:
        v = c.streams.video[0]
        for k in range(10):
            g = av.filter.Graph(); b = s = None; seen = 0
            c.seek(int(P[len(P) * (2 * k + 1) // 20]), stream=v, backward=True)
            it = c.decode(v)
            while True:
                try: f = next(it, None)
                except av.error.InvalidDataError: break                  # damaged there: the other spots tell
                if f is None: break
                if b is None:
                    b = g.add_buffer(template=v); i = g.add("idet"); s = g.add("buffersink"); b.link_to(i); i.link_to(s); g.configure()
                b.push(f); seen += 1
                try: m = s.pull().metadata.get("lavfi.idet.multiple.current_frame")
                except (av.error.BlockingIOError, av.error.EOFError): m = None
                if m and m != "undetermined": n += 1; yes += m in ("tff", "bff"); top += m == "tff"
                if seen >= 40: break
    return (yes / n if n >= 20 else None), "tff" if 2 * top >= yes else "bff"


def main(src, folder):
    threading.Thread(target=lambda: (IN.read(), os._exit(0)), daemon=True).start()
    folder.mkdir(parents=True, exist_ok=True); P = index(src, folder / "index.npy"); send("index", frames=len(P))
    with av.open(src) as c: v = c.streams.video[0]; fps, tb = U.snap_fps(v), v.time_base; st = v.start_time or 0
    off = float(np.abs((P - P[0]) * float(tb * fps) - np.arange(len(P))).max()) if len(P) else 0
    g, holes = D.grid(P, tb, fps); odd = g is None; g = D.even(P, tb) if odd else g
    send("timing", grid=g, even=odd and g is not None, holes=holes, off=round(off, 3), late=round(float((P[0] - st) * tb * fps), 2))
    if not src.lower().endswith(".dei"):                           # (that one is being deinterlaced already)
        try: x, order = interlaced(src, P)
        except Exception as e: print("interlace check failed:", repr(e)); x, order = None, "tff"
        send("interlaced", share=x, order=order)
    try: scan = U.scan(src, folder, nproc=max(2, (os.cpu_count() or 4) // 3), on=lambda part: send("scanning", part=round(float(part), 3)))
    except SystemExit as e: send("failed", text=str(e)); return
    send("cuts", cuts=scan["cuts"]); faces(src, folder, scan); send("scanned")


def faces(src, folder, scan):
    """[frame, height in source pixels, tilt in degrees, detections] of every face found"""
    import hybrid_facefix as FX, hybrid_faces as HF
    if HF.CV not in sys.path: sys.path.append(HF.CV)
    lock, done = threading.Lock(), [0]

    def found(idx, F, total):
        L = [[i, round(s), None if t is None else round(t), n] for i, f in zip(idx, F) for _, _, s, n, t in FX.cluster(f)]
        with lock: done[0] += len(idx); send("faces", faces=L, done=done[0], total=total)
    f = HF.cache_file(folder, src); old = f.exists(); d = HF.scan_faces(src, scan, f, found)
    if old: found(d["idx"], d["faces"], len(d["idx"]))


if __name__ == "__main__":
    try: main(str(Path(sys.argv[1])), Path(sys.argv[2]))
    except Exception as e: import traceback; traceback.print_exc(); send("failed", text=f"{type(e).__name__}: {e}")
    os._exit(0)
