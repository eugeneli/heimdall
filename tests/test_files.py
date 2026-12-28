"""Awkward video files: reading from any frame, sound that changes, clocks that jump, very short shots, damaged results, a full disk.
Colours, film, separate fields, cut files. CPU only, about half a minute:  python -I -X utf8 tests/test_files.py"""
import json, os, queue, subprocess, sys, tempfile, threading, time
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace as NS

ROOT = Path(__file__).resolve().parents[1]; sys.dont_write_bytecode = True; sys.path[:0] = [str(ROOT), str(ROOT / "gui")]
if (ROOT / "gui_local.json").exists(): [os.environ.setdefault(k, v) for k, v in json.loads((ROOT / "gui_local.json").read_text(encoding="utf8")).items()]
import numpy as np, av, torch
sys.path.append(str(ROOT / ".gui_deps")); import deinterlace as D, recavsr_util as U, fast_recavsr as R, hybrid_facefix as FX, hybrid_motion as HM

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
    p = subprocess.Popen([sys.executable, "-I", "-X", "utf8", str(ROOT / "gui" / "analyse.py"), str(f), str(d)], stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    L = [json.loads(l) for l in p.stdout]; p.stdin.close(); p.wait(); return {m["event"]: m for m in L}


def film_y(f):
    with av.open(str(f)) as c: return [x.to_ndarray(format="yuv420p")[:H] for x in c.decode(c.streams.video[0])]


def moving(f, n, first=0):
    """pictures that change a lot from frame to frame"""
    y = np.arange(H)[:, None]; x = np.arange(W)[None]
    with av.open(str(f), "w") as c:
        s = c.add_stream("libx264", rate=30, options=dict(g="40", bf="2")); s.width, s.height, s.pix_fmt = W, H, "yuv420p"
        for i in [*range(n), None]:
            g = None if i is None else av.VideoFrame.from_ndarray(np.concatenate([(120 + 80 * np.sin((x + 9 * (i + first)) / 23) * np.cos(y / 31)).astype(np.uint8), np.full((H // 2, W), 128, np.uint8)]), format="yuv420p")
            for p in s.encode(g): c.mux(p)


class Counted(R.Reader):
    made = 0
    def _convert(s, f): Counted.made += 1; return super()._convert(f)


class Broken:
    """an encoder on a full disk"""
    pix_fmt = "yuv420p10le"
    def encode(s, f=None): raise OSError(28, "No space left on device")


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
    f = T / "long.mp4"; film(f, 5000, preset="ultrafast"); r = Counted(f, 0, 5000, (W, H), Plain); r.get()
    t0 = time.time(); EN.Engine.end_threads(None, [r], None)
    ok(not r.th.is_alive() and Counted.made < 1000 and time.time() - t0 < 1.5, ("stop", time.time() - t0))

    # shots of one to three frames
    for a, b in ((297, 300), (298, 300), (299, 300), (5, 8), (4, 8)):
        idx, F, th = FX._scan_dense(str(T / "g.mp4"), 300, np.zeros(300, bool), a, b, T)
        ok(idx == ([4] if a == 4 else [a]) and len(F) == len(th) == 1, ("short", a, b, idx))
        ok(HM.shot_motion(str(T / "g.mp4"), a, b, [])[a] >= 0 and HM.shot_motion(str(T / "g.mp4"), a, a + 1, []) == {a: 0.}, ("motion", a, b))
    # a camera that moves 8 pixels per frame
    big = np.kron(np.random.default_rng(3).integers(40, 210, (H // 8, W // 4), np.uint8), np.ones((8, 8), np.uint8))
    with av.open(str(T / "pan.mp4"), "w") as c:
        s = c.add_stream("libx264", rate=30, options=dict(crf="10")); s.width, s.height, s.pix_fmt = W, H, "yuv420p"
        for i in [*range(12), None]:
            g = None if i is None else av.VideoFrame.from_ndarray(np.concatenate([big[:, 8 * i:8 * i + W],
                                                                                  np.full((H // 2, W), 128, np.uint8)]), format="yuv420p")
            for p in s.encode(g): c.mux(p)
    m = HM.shot_motion(str(T / "pan.mp4"), 5, 8, [])[5]; ok(abs(m - 8) < .3, ("pan", m))

    # the disk is full just as the last part is closed
    class Full:
        def encode(s, f=None):
            if f is None: raise OSError(28, "No space left on device")
            return []
    w = R.Writer.__new__(R.Writer); w.q_enc, w.s, w.c, w.err, w.enc_busy = queue.Queue(), Full(), None, None, 0.0; w.q_enc.put(1); w.q_enc.put(None)
    th = threading.Thread(target=w._enc, daemon=True); th.start(); th.join(5); ok(not th.is_alive() and w.err.errno == 28, "full disk")

    # a frame that can't be turned into an encoder frame: the render gets the error instead of waiting for a buffer
    w = R.Writer.__new__(R.Writer)
    w.pool, w.q_in, w.q_enc, w.err, w.conv_busy, w.fps, w.stall, w.stage, w.sn = queue.Queue(), queue.Queue(), queue.Queue(), None, 0.0, 30, 0., None, 0
    class Ev: synchronize = staticmethod(lambda: None)
    def bad(a): raise ValueError("broken frame")
    w._frame = bad; n = 8
    if sys.platform == "darwin": w.bshape = 6, 4; n = torch.zeros((8, 6, 4), dtype=torch.uint16, device="mps")          # (there the frames themselves are queued)
    [w.q_in.put((torch.zeros((8, 6, 4), dtype=torch.uint16), n, Ev)) for _ in range(6)]
    threading.Thread(target=w._conv, daemon=True).start(); got = []
    def upload():
        try: w._upload(torch.zeros((4, 6, 4), dtype=torch.uint16))
        except ValueError as e: got.append(str(e))
    th = threading.Thread(target=upload, daemon=True); th.start(); th.join(5); w.q_in.put(None)
    ok(got == ["broken frame"] and w.q_enc.get(timeout=5) is None, "converter")

    # the same for the moving-camera lock as a pass of its own
    if sys.platform != "darwin":                                                 # (Triton: the Mac's lock has no pass of its own)
        import mc_staticlock as MC
        e = MC.Encoder.__new__(MC.Encoder); e.W, e.H, e.so, e.err, e.q = 64, 48, Broken(), None, queue.Queue(4)
        e.th = threading.Thread(target=e._run, daemon=True); e.th.start()
        def feed(): [e.q.put((torch.zeros((48, 64), dtype=torch.int16), Ev, (np.zeros((24, 32), np.uint16),) * 2)) for _ in range(12)]
        th = threading.Thread(target=feed, daemon=True); th.start(); th.join(5); ok(not th.is_alive() and e.err.errno == 28, "lock encoder")

    # a new piece in a finished file fades out where it ends inside a shot
    film(T / "patch.mp4", 40); old = np.zeros((H * 3 // 2, W), np.uint16); P = [(100, 132, 140, str(T / "patch.mp4"))]
    L = [float(FX.patched(P, i, old, {100})[130, 40:56].mean()) for i in range(100, 140)]; new = [float(x[130, 40:56].mean()) for x in film_y(T / "patch.mp4")]
    q = [a / b for a, b in zip(L, new) if b > 100]
    ok(max(abs(x - 1) for x in q[:16]) < .02 and L[36] < new[36] * .9 + 1 and L[39] < new[39] * .3 + 1
       and FX.patched(P, 140, old, {100}) is None, ("fade", L[30:], new[30:]))

    # another file is compared by frame numbers, also if its clock starts elsewhere, and a short one doesn't crash
    import hybrid_recavsr as HR
    def ext(a, b, n): HR.check_external(NS(input=str(a), external=str(b)), n)
    film(T / "e1.mp4", 40, g="250"); film(T / "e1.ts", 40, g="250"); ext(T / "e1.mp4", T / "e1.ts", 40)
    moving(T / "m1.mp4", 90); moving(T / "m2.ts", 90, first=0); moving(T / "m3.ts", 90, first=1); ext(T / "m1.mp4", T / "m2.ts", 90)
    try: ext(T / "m1.mp4", T / "m3.ts", 90); ok(False, "one frame off")
    except SystemExit as x: ok("not frame-aligned" in str(x), x)

    # results damaged by a power cut are made again, whole ones stay
    d = T / "work"; d.mkdir(); good = dict(a=1); np.save(d / "dense_0_9.npy", np.zeros(9))
    for n in ("fw_0_9.json", "mo_0_9.json", "fw_9_20.json", "tilted_0_9.json", "project.json"): (d / n).write_text(json.dumps(good))
    for n in ("mo_9_20.json", "tilted_9_20.json", "dense_9_20.npy", "scan_x.json"): (d / n).write_bytes(bytes(500))
    U.drop_broken(d)
    ok({x.name for x in d.iterdir()} == {"dense_0_9.npy", "fw_0_9.json", "mo_0_9.json", "tilted_0_9.json", "project.json"},
       sorted(x.name for x in d.iterdir()))

    # parts after a damaged one go: they would overlap with what is rendered now
    d = T / "parts"; d.mkdir(); F = full.Full.__new__(full.Full); F.work = d; s = dict(a=0, b=300)
    for a, b in ((0, 100), (100, 200), (200, 300)): film(d / f"c_{a:08d}_{b:08d}.mp4", 100)
    ok(F.covered(s) == 300, "whole"); (d / "c_00000100_00000200.mp4").write_bytes(bytes(1000)); L = F.chain(s)
    ok(L[-1][1] == 100 and len(F.parts()) == 2, "damaged part")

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
        (T / "v2.mp4").write_bytes((T / "v.mp4").read_bytes()); out = T / (f.stem + "_out.mp4")
        mode = U.add_audio(f, T / "v2.mp4", out, U.first_pts(f) * float(av.open(str(f)).streams.video[0].time_base), 6.0)
        with av.open(str(out)) as c: n = sum(x.samples for x in c.decode(c.streams.audio[0])) / 48000
        ok(mode == "aac-transcode" and abs(n - 6) < .15, (f.name, mode, n))

    # recordings joined end to end: said, not rendered; one after the other in proper time: nothing is said
    (T / "joined.ts").write_bytes((T / "s1.ts").read_bytes() + (T / "s2.ts").read_bytes()); m = analyse(T / "joined.ts", T / "p1")
    ok("jump" in m and abs(m["jump"]["at"] - 3) < .2 and "index" not in m, ("joined", m)); m = analyse(T / "mixed.ts", T / "p2")
    ok("jump" not in m and m["index"]["frames"] == 180 and "scanned" in m, ("in order", m))
    for name, sound, want in (("leap.mkv", False, True), ("still.mkv", True, False)):
        with av.open(str(T / name), "w") as c:
            s = c.add_stream("libx264", rate=30); s.width, s.height, s.pix_fmt = W, H, "yuv420p"
            s.codec_context.time_base = Fraction(1, 30); a = c.add_stream("aac", rate=48000, layout="stereo")
            for i in range(60):
                g = av.VideoFrame.from_ndarray(np.full((H * 3 // 2, W), 100, np.uint8), format="yuv420p")
                g.pts, g.time_base = i + (3600 if i > 29 else 0), Fraction(1, 30)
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

    # HD that doesn't name its colour matrix is BT.709, SD is BT.601, a named one counts; HDR is noticed
    import media
    def patch(f, w, h, matrix, tag, trc=2):
        with av.open(str(f), "w") as c:
            s = c.add_stream("libx264", rate=30); s.width, s.height, s.pix_fmt = w, h, "yuv420p"
            s.codec_context.colorspace, s.codec_context.color_trc = tag, trc
            for _ in range(9):
                g = av.VideoFrame.from_ndarray(np.full((h, w, 3), (200, 60, 40), np.uint8), format="rgb24").reformat(format="yuv420p", dst_colorspace=matrix)
                g.colorspace, g.color_trc = tag, trc
                for p in s.encode(g): c.mux(p)
            for p in s.encode(None): c.mux(p)
    for name, w, h, matrix, tag in (("hd", 1280, 720, 1, 2), ("wide", 1280, 536, 1, 2), ("hd709", 1280, 720, 1, 1), ("hd601", 1280, 720, 5, 5), ("sd", 640, 480, 5, 2), ("sd709", 640, 480, 1, 1)):
        f = T / f"col_{name}.mp4"; patch(f, w, h, matrix, tag); r = R.Reader(f, 0, 9, (w, h), Plain)
        x = r.get().numpy()[h // 2, w // 2].astype(int); [r.get() for _ in range(9)]; ok(np.abs(x - (200, 60, 40)).max() <= 3, (name, x))
        with av.open(str(f)) as c:
            g = next(c.decode(c.streams.video[0]))
            im = media.Decoder._image(None, g, (None, None, media.VideoReformatter()), (64, 48)).pixelColor(30, 20)
        ok(max(abs(im.red() - 200), abs(im.green() - 60), abs(im.blue() - 40)) <= 3, (name, "window"))
        ok(U.probe(f)["untagged_hd"] == (name in ("hd", "wide")) and not media.probe(f)["hdr"], (name, "probe"))
    patch(T / "hdr.mp4", 1280, 720, 9, 9, 18); ok(media.probe(T / "hdr.mp4")["hdr"], "hdr")

    # film on a DVD: frames shown for 2 and 3 fields in turn, whichever comes first
    for n in (240, 1000, 1001, 50001):
        for first in (2, 3):
            P = np.concatenate([[0], np.cumsum(np.resize([first, 5 - first], n - 1))]) * 1501.5
            g = D.even(np.rint(P).astype(np.int64), Fraction(1, 90000)); ok((g["fps"], g["n"]) == ("24000/1001", n), (n, first, g))
    P = np.concatenate([np.arange(300) * 3000, 900000 + np.arange(300) * 6000]); g = D.even(P, Fraction(1, 90000))
    ok(g["fps"] == "30" and g["n"] == 899, ("two rates", g))

    # a file cut without encoding it again: the frames before the cut are no frames
    with av.open(str(T / "g.mp4")) as c, av.open(str(T / "cut.mp4"), "w") as o:
        v = o.add_stream_from_template(c.streams.video[0]); tb = c.streams.video[0].time_base; q = round(120 / 30 / tb)
        L = [p for p in c.demux(video=0) if p.dts is not None]; k = max(i for i, p in enumerate(L) if p.is_keyframe and p.pts <= q)
        for p in L[k:]: p.pts -= q; p.dts -= q; p.stream = v; o.mux(p)
    with av.open(str(T / "cut.mp4")) as c: n = sum(p.is_discard for p in c.demux(video=0)); ok(n == 20, ("discarded", n))
    m = analyse(T / "cut.mp4", T / "p6"); ok(m["index"]["frames"] == 180 and "scanned" in m and "failed" not in m, ("cut", m))
    ok(read(T / "cut.mp4", 0, 2) == [120, 121] and read(T / "cut.mp4", 100, 2) == [220, 221], "cut frames")
    f = D.make(T / "cut.dei", T / "cut.mp4", "same", "tff"); ok(len(stamps(f)) == 180 and U.first_pts(f) == stamps(f)[0], "cut, deinterlaced")

    # half-pictures stored one by one (H.264 fields), each with a time of its own: one frame for two of them
    def field(y, bottom, k):                                                     # raw macroblocks, so no encoder is needed
        b = []; u = lambda n, v: b.extend((v >> i) & 1 for i in range(n - 1, -1, -1))
        ue = lambda v: (u((v + 1).bit_length() - 1, 0), u((v + 1).bit_length(), v + 1)); data = bytearray()
        ue(0); ue(7); ue(0); u(4, 0); u(1, 1); u(1, bottom); bottom or ue(k & 1); u(8, bottom); u(1, 0) if bottom else u(2, 0); ue(0); ue(1)
        for m in range(160):
            ue(25); b += [0] * (-len(b) % 8); r, c = divmod(m, 20)
            data += np.packbits(np.array(b, np.uint8)).tobytes() + np.clip(y[r * 16:r * 16 + 16, c * 16:c * 16 + 16], 1,
                                                                           254).astype(np.uint8).tobytes() + bytes([128]) * 128
            b.clear()
        return nal(0x41 if bottom else 0x65, bytes(data) + b"\x80")
    def nal(h, p):
        o, z = bytearray(), 0
        for x in p:
            if z >= 2 and x <= 3: o.append(3); z = 0
            o.append(x); z = z + 1 if x == 0 else 0
        return b"\0\0\0\1" + bytes([h]) + bytes(o)
    def head(*L):
        b = []
        for n, v in L: v, n = (v + 1, 2 * (v + 1).bit_length() - 1) if n == 0 else (v, n); b += [(v >> i) & 1 for i in range(n - 1, -1, -1)]
        b.append(1); b += [0] * (-len(b) % 8); return np.packbits(np.array(b, np.uint8)).tobytes()
    sps = nal(0x67, head((8, 77), (8, 0), (8, 40), (0, 0), (0, 0), (0, 0), (0, 4), (0, 1), (1, 0), (0, 19), (0, 7), (4, 2), (3, 6), (4, 1),
                         (32, 1), (32, 50), (5, 0b10010)))
    pps = nal(0x68, head((0, 0), (0, 0), (2, 0), (0, 0), (0, 0), (0, 0), (3, 0), (0, 0), (0, 0), (0, 0), (3, 4)))
    def moving(i): y = np.full((256, 320), 60.); y[:, 4 * (i % 70):4 * (i % 70) + 40] = 200; return y
    film(T / "tmpl.ts", 3)
    for whole in (True, False):
        f = T / f"fields_{whole}.ts"
        with av.open(str(T / "tmpl.ts")) as a, av.open(str(f), "w") as c:
            s = c.add_stream_from_template(a.streams.video[0])
            for k in range(100):
                x, y = nal(9, b"\x10") + sps + pps + field(moving(2 * k)[0::2], 0, k), field(moving(2 * k + 1)[1::2], 1, k)
                for d, at in ((x + y, 0),) if whole else ((x, 0), (nal(9, b"\x10") + y, 1800)):
                    p = av.Packet(d); p.pts = p.dts = 90000 + 3600 * k + at; p.time_base = Fraction(1, 90000); p.is_keyframe = at == 0; p.stream = s; c.mux(p)
        ok((D.fields(f) is None) == whole, ("fields", whole, D.fields(f))); m = analyse(f, T / f"pf_{whole}"); g = m["timing"]["grid"]
        ok(m["index"]["frames"] == 100 and m["timing"]["fields"] != whole and g["n"] == 100 and g["fps"] == "25"
           and not m["timing"]["holes"], (whole, m["timing"]))
        d = D.make(T / f"fields_{whole}.dei", f, "double", "tff", None if whole else g); L = []
        with av.open(d) as c:
            for x in c.decode(c.streams.video[0]): L.append(int(np.argmax(x.to_ndarray(format="gray")[128] > 130)) // 4)
        ok(len(L) == 200 and L[10:60] == list(range(10, 60)), ("motion", whole, L[8:28])); ok(len(stamps(d)) == 200 and U.probe(d)["fps"] == 50, "deinterlaced")
    ok(all(D.fields(T / x) is None for x in ("a.ts", "f.mkv", "g.mp4", "mixed.ts", "cut.mp4")), "whole frames")

    # sound whose clock runs too fast doesn't get later and later
    f = T / "fast.mkv"; rate = 44100
    with av.open(str(f), "w") as c:
        s = c.add_stream("libx264", rate=30); s.width, s.height, s.pix_fmt = W, H, "yuv420p"
        a = c.add_stream("flac", rate=rate, layout="mono"); a.format = "s16"
        for i in range(1200):
            for p in s.encode(av.VideoFrame.from_ndarray(np.full((H * 3 // 2, W), 90, np.uint8), format="yuv420p")): c.mux(p)
        for p in s.encode(None): c.mux(p)
        for k in range(0, int(40 * rate / .98), 1152):                               # 2% more samples than time; a tone in every fifth second
            t = (k + np.arange(1152)) / rate * .98; x = (np.sin(t * 5000) * 9000 * (t % 5 < .5)).astype(np.int16)
            g = av.AudioFrame.from_ndarray(x[None], format="s16", layout="mono"); g.sample_rate, g.pts = rate, k
            for p in a.encode(g): p.pts = p.dts = round(p.pts * .98); c.mux(p)
        for p in a.encode(None): p.pts = p.dts = round(p.pts * .98); c.mux(p)
    film(T / "v3.mp4", 1200, preset="ultrafast"); U.add_audio(f, T / "v3.mp4", T / "fast_out.mp4", 0.0, 40.0)
    with av.open(str(T / "fast_out.mp4")) as c: y = np.concatenate([x.to_ndarray()[0] for x in c.decode(c.streams.audio[0])])
    on = np.abs(y[:len(y) // 480 * 480]).reshape(-1, 480).max(1) > .1
    at = [float(i / 100) for i in np.nonzero(on & ~np.r_[False, on[:-1]])[0]]
    late = [t - 5 * round(t / 5) for t in at if min(t % 5, 5 - t % 5) < .4]
    ok(len({round(t / 5) for t in at}) >= 8 and max(map(abs, late)) < .16 and abs(len(y) / 48000 - 40) < .15, ("fast sound", at, len(y) / 48000))

    # the face size limit counts for tilted faces too
    J = list(range(0, 80, 4)); face = [[[160., 120., 55., 70], [160., 120., 55., 35]] for _ in J]; tr = [(0, np.array([[160., 120., 55.]] * len(J)), 0, len(J))]
    was = FX.LO, FX.HI; FX.LO, FX.HI = 40, 48; ok(len(FX.tilted(J, face, tr)) == 1, "55 px, limit 48"); FX.LO, FX.HI = was
    ok(FX.tilted(J, face, tr) == [], "55 px, limit 60")

    # Cancel also reaches a job that is still waiting for its turn
    E, Q, said, ran = EN.Engine(), queue.Queue(), [], []; EN.IN = iter(Q.get, None); EN.send = lambda e, **k: said.append((e, k.get("id")))
    busy = threading.Event()
    def job(m): ran.append(m["id"]); busy.set(); [(E.say("x"), time.sleep(.02)) for _ in range(20)]
    E.preview = E.build = job; threading.Thread(target=E.run, daemon=True).start(); put = lambda **k: Q.put(json.dumps(k))
    put(cmd="build", id="b"); busy.wait(5); put(cmd="preview", id="1.1"); put(cmd="preview", id="1.2"); put(cmd="cancel", id="1.1")
    time.sleep(.1); ok(ran == ["b"], ran)
    e = time.time() + 10
    while ran[-1] != "1.2" and time.time() < e: time.sleep(.02)
    put(cmd="cancel", id="1.2"); time.sleep(.5); ok(ran == ["b", "1.2"] and ("cancelled", "1.1") in said and ("cancelled", "1.2") in said, (ran, said))

    # no memory for the versions of a fix: once more with the model out of the way
    class Full(Exception): pass
    # what is kept of the last previews: the oldest goes first, nothing for what is too large, another video or setting is something else
    K = EN.RamKept(); K.limit(100); K.tag = "a"; K.add(1, ["x"], 40); K.add(2, ["y"], 40); K.get(1); K.add(3, ["z"], 40); ok([K.get(k) for k in (1, 2, 3)] == [["x"], None, ["z"]] and K.bytes == 80, "the oldest")
    K.add(4, [], 101); ok(K.get(4) is None and K.bytes == 80 and not K.room(101), "too large"); K.tag = "b"; ok(K.get(1) is None, "another setting"); K.limit(50); ok(K.bytes == 40, "a lower limit")
    ok(EN.MAC or EN.free_ram() > 2 ** 28, "free memory")
    E = EN.Engine(); E.rt, E.torch, n = 1, NS(OutOfMemoryError=Full), []; E.settle = E.clean = lambda: None
    def versions(m):
        n.append(E.lean)
        if not E.lean: raise Full
    E.versions = versions; E.fix({}); ok(n == [False, True] and not E.lean, n)
# the sound reaches Windows as it was made, also when it is made quieter: the copy has to stay in memory until it was handed over
import ctypes, weakref, media
with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as T:
    f = Path(T) / "loud.mp4"; film(f, 60, sound=("aac", 48000, "stereo")); there, sent, made, last = [], [], [], [None]
    class MM:                                                                  # stands in for winmm: nothing is heard
        def waveOutOpen(s, h, *a): h._obj.value = 1; return 0
        def waveOutWrite(s, h, x, n): sent.append(ctypes.string_at(x._obj.data, x._obj.len)); x._obj.flags |= 1; return 0
        def __getattr__(s, k): return lambda *a: 0
    def move(*a): there.append(last[0]() is not None); return ctypes.memmove(*a)
    class S(media.Sound):
        def _loud(s, y): z = super()._loud(y).copy(); made.append(z.tobytes()); last[0] = weakref.ref(z); return z
    real, media.ctypes = media.ctypes, NS(**{**vars(ctypes), "windll": NS(winmm=MM()), "memmove": move})
    if sys.platform == "darwin":
        import platform_mac as PM
        class Speaker:                                                         # stands in for Core Audio
            def __init__(s, *a): pass
            def write(s, y, stopped): there.append(True); sent.append(y.tobytes()); return True
            def seconds(s, r): return None
            def played(s): return True
            def close(s): pass
        PM.Speaker = Speaker
    for gain in (.35, 1.0):
        for L in (there, sent, made): L.clear()
        s = S(f, 0., 0., gain); s.th.join(20); ok(len(sent) > 30 and all(there) and sent == made, ("sound blocks", gain, len(sent), there.count(False)))
    media.ctypes = real

    # a face scan that broke off after its last batch, in a video that ends with a very short shot
    import hybrid_faces as HF; T = Path(T)
    f = T / "scan.mp4"; film(f, 2403); E = [0, 2400, 2403]; X = sorted({int(a + (b - a) * (i + .5) / n) for a, b in zip(E, E[1:]) for n in [max(3, (b - a) // 60)] for i in range(n)})
    J = T / "faces_x.json"; J.with_suffix(".part").write_text("".join(json.dumps(dict(idx=X[k:k + 100], faces=[[]] * len(X[k:k + 100]), thumb=[[1.] * 576] * len(X[k:k + 100]))) + "\n" for k in range(0, len(X), 100)))
    ok(X[-1] == 2402 and HF.scan_faces(str(f), dict(frames=2403, cuts=[2400]), J)["idx"] == X and J.exists(), "face scan, all but the last file")
    from PySide6.QtCore import Qt
    # a playing file is let go of at once, whether its frames are taken or wait
    f = T / "c_play.mp4"; film(f, 600); i = media.probe(str(f)); clip = media.Clip(f, media.Index(i["t0"], i["tb"], i["fps"], 600)); other = media.Clip(T / "scan.mp4", media.Index(i["t0"], i["tb"], i["fps"], 2403))
    for playing in (clip, other):
        d = media.Decoder(); bad = []; d.failed.connect(bad.append, Qt.ConnectionType.DirectConnection)
        d.seek(clip, 5, (64, 48)); t = time.time()
        while not d.take() and time.time() - t < 5: time.sleep(.01)
        d.play(playing, 0, (64, 48), 599); time.sleep(.5); d.let_go(f); time.sleep(.5); g = f.with_name("moved.mp4"); os.replace(f, g); os.replace(g, f)
        L = d.take(); time.sleep(.3); ok(len(L) == 8 and bool(d.take()) == (playing is other) and not bad, ("let go while playing", playing is other)); d.close()
    # sound that is converted keeps its end
    f = T / "tail.mkv"; film(f, 30, sound=("pcm_s16le", 44100, "mono"))
    class Sink:
        n = 0
        def encode(s, g): s.n += g.samples if g else 0; return []
    s = Sink()
    with av.open(str(f)) as c: list(U._encoded(c, s, 0., 9.)); m = sum(x.samples for p in av.open(str(f)).demux(audio=0) for x in p.decode()) * 48000 / 44100
    ok(abs(s.n - m) <= 2, ("the end of the sound", s.n, m))
    # the command line's worker starts in the folder it was called from
    import segments; got = []; old = os.getcwd(); os.chdir(T)
    try: segments.run_child([sys.executable, "-I", "-c", "import os; print(os.path.exists('tail.mkv'))"], T / "child.log", got.append)
    finally: os.chdir(old)
    ok(got == ["True"], ("relative paths", got))
print(f"files: {checks} checks passed", file=SAY, flush=True); os._exit(0)
