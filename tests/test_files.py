"""Awkward video files: reading from any frame, sound that changes, clocks that jump, very short shots, damaged results, a full disk.
CPU only, about half a minute:  python -I -X utf8 tests/test_files.py"""
import json, os, queue, subprocess, sys, tempfile, threading, time
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace as NS

ROOT = Path(__file__).resolve().parents[1]; sys.dont_write_bytecode = True; sys.path[:0] = [str(ROOT), str(ROOT / "gui")]
if (ROOT / "gui_local.json").exists(): [os.environ.setdefault(k, v) for k, v in json.loads((ROOT / "gui_local.json").read_text(encoding="utf8")).items()]
import numpy as np, av, torch
import deinterlace as D, recavsr_util as U, fast_recavsr as R, hybrid_facefix as FX, hybrid_motion as HM

checks, W, H = 0, 320, 240


def ok(x, what):
    global checks
    checks += 1; assert x, what


def number(a): return sum(1 << b for b in range(10) if a[130, 32 + 24 * b] > 120)


def film(f, n=300, codec="libx264", sound=None, first=0, **o):
    """the frame's number is in the picture. sound: [(codec, rate, layout, seconds)]"""
    with av.open(str(f), "w") as c:
        s = c.add_stream(codec, rate=30, options=o); s.width, s.height, s.pix_fmt = W, H, "yuv420p"; s.bit_rate = 2_000_000
        a = c.add_stream(sound[0], rate=sound[1]) if sound else None
        if a: a.layout = sound[2]
        for i in range(n):
            y = np.full((H * 3 // 2, W), 90, np.uint8); y[H:] = 128
            for b in range(10): y[110:150, 20 + 24 * b:44 + 24 * b] = 220 if (first + i) >> b & 1 else 20
            g = av.VideoFrame.from_ndarray(y, format="yuv420p"); g.pts = i
            for p in s.encode(g): c.mux(p)
        for p in s.encode(None): c.mux(p)
        if a:
            t, k = 0, a.codec_context.frame_size or 1152
            while t < n / 30 * sound[1]:
                x = np.sin((t + np.arange(k)) * 2 * np.pi * 440 / sound[1]).astype(np.float32) * .3; m = len(a.layout.channels)
                g = av.AudioFrame.from_ndarray(np.stack([x] * m), format="fltp", layout=sound[2]); g.sample_rate, g.pts = sound[1], t; t += k
                for p in a.encode(g): c.mux(p)
            for p in a.encode(None): c.mux(p)


class Plain:                                                                    # no GPU needed for pinned memory
    uint8 = torch.uint8
    @staticmethod
    def empty(*a, pin_memory=False, **k): return torch.empty(*a, **k)


def read(f, a, n):
    r = R.Reader(f, a, n, (W, H), Plain); L = []
    while (x := r.get()) is not None: L.append(number(x.numpy()[..., 0]))
    return L


def stamps(f):
    with av.open(str(f)) as c: return np.sort([p.pts for p in c.demux(c.streams.video[0]) if p.pts is not None])


def analyse(f, d):
    p = subprocess.Popen([sys.executable, "-I", "-X", "utf8", str(ROOT / "gui" / "analyse.py"), str(f), str(d)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    L = [json.loads(l) for l in p.stdout]; p.stdin.close(); p.wait(); return {m["event"]: m for m in L}


SAY = os.fdopen(os.dup(1), "w")                                                  # (the engine turns the output into messages)
with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as t:
    T = Path(t); sys.argv[1:] = [t]; import engine as EN, full
    # every frame can be reached, whatever a seek does in this kind of file
    for name, codec, o in (("a.ts", "libx264", dict(g="250", bf="2", sc_threshold="0")), ("b.ts", "libx264", dict(g="60", bf="0", sc_threshold="0")), ("c.m2ts", "libx264", dict(g="100", bf="2")),
                           ("d.mpg", "mpeg2video", dict(g="15", bf="2")), ("e.vob", "mpeg2video", dict(g="15", bf="2")), ("f.mkv", "libx264", dict(g="100", bf="2")), ("g.mp4", "libx264", dict(g="100", bf="2"))):
        f = T / name; film(f, codec=codec, **o)
        for a in (0, 5, 45, 100, 251, 299): ok(read(f, a, min(3, 300 - a)) == list(range(a, min(a + 3, 300))), (name, a))
        d = D.make(T / (name + ".dei"), f, "double", "tff"); P = stamps(d)
        with av.open(d) as c: whole = {x.pts: x.to_ndarray(format="gray") for x in c.decode(c.streams.video[0])}
        for a in (0, 90, 401):
            with av.open(d) as c: x = next(x for x in D.frames_at(c, c.streams.video[0], int(P[max(0, a - 30)]), int(P[a])) if x.pts >= P[a])
            ok(x.pts == P[a] and np.array_equal(x.to_ndarray(format="gray"), whole[x.pts]), (name, "fields", a))

    # a pause in the middle of a long shot doesn't wait for the rest of it
    f = T / "long.mp4"; film(f, 5000, preset="ultrafast"); r = R.Reader(f, 0, 5000, (W, H), Plain); r.get()
    t0 = time.time(); EN.Engine.end_threads(None, [r], None); ok(not r.th.is_alive() and r.q.qsize() + 302 < 5000 and time.time() - t0 < 1.5, ("stop", time.time() - t0))

    # shots of one to three frames
    for a, b in ((297, 300), (298, 300), (299, 300), (5, 8), (4, 8)):
        idx, F, th = FX._scan_dense(str(T / "g.mp4"), 300, np.zeros(300, bool), a, b, T); ok(idx == ([4] if a == 4 else [a]) and len(F) == len(th) == 1, ("short", a, b, idx))
        ok(a in HM.shot_motion(str(T / "g.mp4"), a, b, []), ("motion", a, b))

    # the disk is full just as the last part is closed
    class Full:
        def encode(s, f=None):
            if f is None: raise OSError(28, "No space left on device")
            return []
    w = R.Writer.__new__(R.Writer); w.q_enc, w.s, w.c, w.err, w.enc_busy = queue.Queue(), Full(), None, None, 0.0; w.q_enc.put(1); w.q_enc.put(None)
    th = threading.Thread(target=w._enc, daemon=True); th.start(); th.join(5); ok(not th.is_alive() and w.err.errno == 28, "full disk")

    # results damaged by a power cut are made again, whole ones stay
    d = T / "work"; d.mkdir(); good = dict(a=1); np.save(d / "dense_0_9.npy", np.zeros(9))
    for n in ("fw_0_9.json", "mo_0_9.json", "fw_9_20.json", "tilted_0_9.json", "project.json"): (d / n).write_text(json.dumps(good))
    for n in ("mo_9_20.json", "tilted_9_20.json", "dense_9_20.npy", "scan_x.json"): (d / n).write_bytes(bytes(500))
    U.drop_broken(d); ok({x.name for x in d.iterdir()} == {"dense_0_9.npy", "fw_0_9.json", "mo_0_9.json", "tilted_0_9.json", "project.json"}, sorted(x.name for x in d.iterdir()))

    # parts after a damaged one go: they would overlap with what is rendered now
    d = T / "parts"; d.mkdir(); F = full.Full.__new__(full.Full); F.work = d; s = dict(a=0, b=300)
    for a, b in ((0, 100), (100, 200), (200, 300)): film(d / f"c_{a:08d}_{b:08d}.mp4", 100)
    ok(F.covered(s) == 300, "whole"); (d / "c_00000100_00000200.mp4").write_bytes(bytes(1000)); L = F.chain(s); ok(L[-1][1] == 100 and len(F.parts()) == 2, "damaged part")

    # sound: 5.1 to stereo in the middle, MP3 below 16 kHz
    film(T / "s1.ts", 90, sound=("ac3", 48000, "5.1"), g="30"); film(T / "s2.ts", 90, sound=("ac3", 48000, "stereo"), g="30"); film(T / "v.mp4", 180)
    f = T / "mixed.ts"
    with av.open(str(f), "w") as o:                                              # one after the other, with times that go on
        v = a = None
        for k, n in enumerate(("s1.ts", "s2.ts")):
            with av.open(str(T / n)) as c:
                v = v or o.add_stream_from_template(c.streams.video[0]); a = a or o.add_stream_from_template(c.streams.audio[0]); q = 3 * k
                for p in c.demux():
                    if p.dts is None: continue
                    m = round(q / p.time_base); p.pts += m; p.dts += m; p.stream = v if p.stream.type == "video" else a; o.mux(p)
    film(T / "low.avi", 180, "mpeg4", sound=("libmp3lame", 11025, "mono"))
    for f in (f, T / "low.avi"):
        (T / "v2.mp4").write_bytes((T / "v.mp4").read_bytes()); out = T / (f.stem + "_out.mp4"); mode = U.add_audio(f, T / "v2.mp4", out, U.first_pts(f) * float(av.open(str(f)).streams.video[0].time_base), 6.0)
        with av.open(str(out)) as c: n = sum(x.samples for x in c.decode(c.streams.audio[0])) / 48000
        ok(mode == "aac-transcode" and abs(n - 6) < .15, (f.name, mode, n))

    # recordings joined end to end: said, not rendered; one after the other in proper time: nothing is said
    (T / "joined.ts").write_bytes((T / "s1.ts").read_bytes() + (T / "s2.ts").read_bytes()); m = analyse(T / "joined.ts", T / "p1")
    ok("jump" in m and abs(m["jump"]["at"] - 3) < .2 and "index" not in m, ("joined", m)); m = analyse(T / "mixed.ts", T / "p2"); ok("jump" not in m and m["index"]["frames"] == 180 and "scanned" in m, ("in order", m))
    for name, sound, want in (("leap.mkv", False, True), ("still.mkv", True, False)):
        with av.open(str(T / name), "w") as c:
            s = c.add_stream("libx264", rate=30); s.width, s.height, s.pix_fmt = W, H, "yuv420p"; s.codec_context.time_base = Fraction(1, 30); a = c.add_stream("aac", rate=48000, layout="stereo")
            for i in range(60):
                g = av.VideoFrame.from_ndarray(np.full((H * 3 // 2, W), 100, np.uint8), format="yuv420p"); g.pts, g.time_base = i + (3600 if i > 29 else 0), Fraction(1, 30)
                for p in s.encode(g): c.mux(p)
            for p in s.encode(None): c.mux(p)
            for i in range(0, 122 * 48000, 1024):
                if not sound and 48000 < i < 120 * 48000: continue
                g = av.AudioFrame.from_ndarray(np.zeros((2, 1024), np.float32), format="fltp", layout="stereo"); g.sample_rate, g.pts = 48000, i
                for p in a.encode(g): c.mux(p)
        ok(("jump" in analyse(T / name, T / name[:4])) == want, name)
    with av.open(str(T / "g.mp4")) as c, av.open(str(T / "wild.mkv"), "w") as o:      # one wild time in the middle is no jump
        v = o.add_stream_from_template(c.streams.video[0])
        for k, p in enumerate(p for p in c.demux(video=0) if p.dts is not None):
            if k == 60: p.pts += round(5 / p.time_base)
            p.stream = v; o.mux(p)
    m = analyse(T / "wild.mkv", T / "p5"); ok("jump" not in m and m["index"]["frames"] == 300, ("wild", m))
print(f"files: {checks} checks passed", file=SAY, flush=True); os._exit(0)
