"""Light helpers shared by all tools (only av / numpy: no torch).

  probe(src)            -> geometry / fps of a source
  scan(src, cache)      -> {"frames", "cuts", "t0"}: frame count + scene cuts, 16 parallel decoders (scan_worker.py)
  shots(a, b, cuts)     -> [(a0, b0), ...] shot ranges covering [a, b) exactly
  add_audio / assemble  -> a finished video (or its parts) together with the source audio
  concat(parts, out)    -> lossless packet concat at exact CFR
  packets(path)         -> number of video packets (frame count of an x264 bframes=0 file)
"""
import bisect, hashlib, itertools, json, os, shutil, subprocess, sys, time
from fractions import Fraction
from pathlib import Path

import av
import numpy as np

import deinterlace                                  # av.open() also reads interlaced videos as progressive ones (*.dei)

HERE = Path(__file__).resolve().parent
STD_FPS = [Fraction(24000, 1001), Fraction(24), Fraction(25), Fraction(30000, 1001), Fraction(30), Fraction(50),
           Fraction(60000, 1001), Fraction(60)]



def video_copy_stream(o, v):
    """an output stream for copying v's packets. AV1 (RENDER_CODEC=av1, 2026-12-18): PyAV looks for an encoder named
    after the decoder (libdav1d) and fails, so the stream is made without a codec (packets are copied anyway)."""
    try:
        return o.add_stream_from_template(v)
    except av.codec.codec.UnknownCodecError:
        return o.add_stream_from_template(v, opaque=True)

def say(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def hms(s):
    return f"{int(s // 3600)}:{int(s % 3600 // 60):02d}:{int(s % 60):02d}"


def snap_fps(v):
    """the stream's frame rate, snapped to a standard one. Frame numbers from timestamps must use this: millisecond-rounded
    timestamps make average_rate slightly off, which adds up to several frames over a movie."""
    rate = float(v.average_rate)
    best = min(STD_FPS, key=lambda f: abs(float(f) - rate))
    return best if abs(float(best) - rate) < 0.01 else Fraction(v.average_rate)


def probe(src):
    """LR size = display aspect at the native height (even), FPS snapped to a CFR rate."""
    c = av.open(str(src))
    v = c.streams.video[0]
    sar = v.sample_aspect_ratio or Fraction(1)
    h = v.height // 2 * 2
    w = int(round(v.width * float(sar) / 2)) * 2
    fps = snap_fps(v)
    has_audio = bool(c.streams.audio)
    rw, rh = v.width // 2 * 2, v.height // 2 * 2
    cc = v.codec_context; hd = deinterlace.matrix(cc) != cc.colorspace                   # HD that doesn't name its colour matrix
    c.close()
    return dict(untagged_hd=hd, width=w, height=h, raw_width=rw, raw_height=rh, fps=fps, has_audio=has_audio)


def first_pts(src):
    """timestamp of the first frame. Not always the stream's start_time: MPEG-4 AVIs with B-frames start one frame later"""
    with av.open(str(src)) as c:
        return min((p.pts for p in itertools.islice(deinterlace.shown(c, c.streams.video[0]), 64)), default=0)


def frames_from(c, v, fps, t0, a, early=30):
    """decoded frames from number a on (some before it come too: skip them). t0: timestamp of frame 0"""
    if not a: return c.decode(v)
    return deinterlace.frames_at(c, v, round(max(0, a - early) / fps / v.time_base) + t0, int((a + .49) / fps / v.time_base) + t0)


def source_key(src):
    st = os.stat(src)
    return hashlib.sha1(f"{src}|{st.st_size}|{st.st_mtime_ns}".encode()).hexdigest()[:10]


KEPT = ("index", "scan_", "faces_", "pose_", "dense_", "fw_", "tilted_", "risky_", "mo_", "medians")


def drop_broken(folder):
    """delete stored results that can't be read (the power went while they were written): they are made again"""
    for f in [f for f in Path(folder).glob("*.*") if f.suffix in (".json", ".npy") and f.name.startswith(KEPT) and f.name.count(".") == 1]:
        try: json.loads(f.read_bytes()) if f.suffix == ".json" else np.load(f, mmap_mode="r")
        except (ValueError, EOFError):
            say(f"{f.name} is damaged and will be made again"); f.unlink()
            if f.name.startswith(("tilted_", "risky_")): f.with_name("fw_" + f.name.split("_", 1)[1]).unlink(missing_ok=True)      # (made together)
        except OSError: pass


def save_npy(path, x):
    with open(path, "wb") as h: np.save(h, x); h.flush(); os.fsync(h.fileno())


def find_cuts(d, h):
    """scene cuts from the per-frame luma and histogram differences of scan_worker.py"""
    cuts = []
    for i in np.nonzero((d > 0.06) & (h > 0.15))[0]:
        i = int(i)
        nb = np.concatenate([d[max(1, i - 15):i], d[i + 1:i + 16]])
        if d[i] > 4 * (np.median(nb) if len(nb) else 0) + 0.02 and (not cuts or i - cuts[-1] > 2):
            cuts.append(i)
    return cuts


def scan(src, cache_dir=None, quiet=False, nproc=None, on=None):
    """Whole-video frame count and scene cuts, cached in scan_cache/. Workers that finished before a break are not run again.
    on(part): called about once a second with how much is done (0..1)"""
    src = str(Path(src).resolve())
    skey = source_key(src)
    cache_dir = Path(cache_dir or HERE / "scan_cache").resolve()
    cache_dir.mkdir(exist_ok=True)
    for cache in (cache_dir / f"scan_{skey}.json",):
        if cache.exists():
            return json.loads(cache.read_text())
    cache = cache_dir / f"scan_{skey}.json"
    nproc = nproc or max(1, min(os.cpu_count() or 1, 16))
    say(f"scanning source for frame count and scene cuts (once, {nproc} parallel decoders)...")
    c = av.open(src)
    v = c.streams.video[0]
    pk = sorted((p.pts, p.is_keyframe) for p in deinterlace.shown(c, v))   # packet scan, no decode
    tb = v.time_base
    c.close()
    n, t0 = len(pk), float(pk[0][0] * tb)
    keys = [i for i, (_, k) in enumerate(pk) if k]
    cut_at, m = [0], max(nproc, n // 20000)                # a long video: more pieces than workers, so that a break costs little
    for j in range(1, m):
        i = bisect.bisect_left(keys, n * j // m)
        if i < len(keys) and keys[i] > cut_at[-1]:
            cut_at.append(keys[i])
    bounds = [pk[i][0] for i in cut_at] + [-1]; del pk
    tmp = cache_dir / f"scan_{skey}_tmp"
    tmp.mkdir(exist_ok=True)
    files = [tmp / f"{a}_{b}.npz" for a, b in zip(bounds[:-1], bounds[1:])]; size = np.diff(cut_at + [n])
    todo, going, done = [k for k, f in enumerate(files) if not f.exists()], {}, 0

    def count(k):
        try: return min(int(files[k].with_suffix(".count").read_text() or 0), size[k])
        except (OSError, ValueError): return 0
    done = n - int(sum(size[k] for k in todo)); told = 0.
    while todo or going:
        while todo and len(going) < nproc:
            k = todo.pop(0); going[k] = subprocess.Popen([sys.executable, "-I", str(HERE / "scan_worker.py"), src, str(bounds[k]), str(bounds[k + 1]), str(files[k])], cwd=str(HERE), stdin=subprocess.DEVNULL)
        time.sleep(.1)
        for k, p in list(going.items()):
            if p.poll() is None: continue
            del going[k]; done += int(size[k])
            if p.returncode:
                [q.kill() for q in going.values()]; sys.exit("scan worker failed")
        if on and time.time() - told > 1: told = time.time(); on((done + sum(count(k) for k in going)) / n)
    try: parts = [np.load(f) for f in files]
    except Exception: shutil.rmtree(tmp, ignore_errors=True); raise
    d, h = [], []
    for k, z in enumerate(parts):
        dk, hk = z["d"].copy(), z["h"].copy()
        if k:
            dk[0] = float(np.abs(z["fy"] - parts[k - 1]["ly"]).mean())
            hk[0] = float(np.abs(z["fh"] - parts[k - 1]["lh"]).sum() / 2)
        d.append(dk); h.append(hk)
    d, h = np.concatenate(d), np.concatenate(h)
    if len(d) != n:
        [z.close() for z in parts]; shutil.rmtree(tmp, ignore_errors=True)
        sys.exit(f"scan decoded {len(d)} frames but the file has {n} packets")
    for z in parts:
        z.close()
    shutil.rmtree(tmp, ignore_errors=True)
    cuts = find_cuts(d, h)
    res = {"frames": n, "cuts": cuts, "t0": t0}
    half = cache.with_suffix(".new"); half.write_text(json.dumps(res)); os.replace(half, cache)
    return res


def shots(a, b, cuts):
    """Shot ranges covering [a, b) exactly (a cut c starts a new shot at c)."""
    edges = [a] + sorted(c for c in cuts if a < c < b) + [b]
    out = [(x, y) for x, y in zip(edges[:-1], edges[1:])]
    assert out and out[0][0] == a and out[-1][1] == b and all(x < y for x, y in out)
    assert sum(y - x for x, y in out) == b - a
    return out


def packets(path):
    try:
        c = av.open(str(path))
        n = sum(1 for p in c.demux(c.streams.video[0]) if p.dts is not None)
        c.close()
        return n
    except Exception:
        return -1


def audio_copied(src):
    """does add_audio copy this source's audio unchanged (MP3, AAC 48 kHz stereo)? MP4 has no MP3 below 16 kHz"""
    with av.open(str(src)) as c:
        a = c.streams.audio[0]
        return (a.codec_context.name in ("mp3", "mp3float") and a.rate >= 16000) or (a.codec_context.name == "aac" and a.rate == 48000 and a.layout.name == "stereo")


def _copied(s, t_from, duration):
    """the source's own audio packets in [t_from, t_from + duration), moved to start at 0"""
    a_in = s.streams.audio[0]; shift = int(round(t_from / a_in.time_base))
    s.seek(max(0, shift - int(2 / a_in.time_base)), stream=a_in, backward=True)
    late = 0
    for p in s.demux(a_in):
        if p.dts is None or p.pts is None: continue
        t = float(p.pts * a_in.time_base)
        if t < t_from: continue
        if t >= t_from + duration:
            late += 1
            if late > 50: return                             # (a few wild timestamps in the middle are not the end)
            continue
        late = 0
        p.pts -= shift; p.dts -= shift; yield p


def _encoded(s, ao, t_from, duration):
    """any other audio as AAC 48 kHz stereo. A hole in the source's sound (0.1 s or more), or a late start, stays one: silence is put
    there, else everything after it would come too early. Where there is more sound than time (0.1 s or more), the surplus is left out"""
    import collections
    bad = [0]; sought = t_from > 10

    def frames():
        late, begun = 0, not sought
        if sought: s.seek(int((t_from - 5) * av.time_base), backward=True)
        for pkt in s.demux(audio=0):
            if pkt.dts is None: continue
            try: L = pkt.decode()
            except av.error.FFmpegError: bad[0] += 1; continue
            for f in L:
                t = float(f.pts * f.time_base) if f.pts is not None else None
                if t is None and not begun or t is not None and t < t_from: continue
                if t is not None and t >= t_from + duration:
                    late += 1
                    if late > 50: return
                    continue
                late, begun = 0, True; yield f, t
    new = lambda: av.AudioResampler(format="fltp", layout="stereo", rate=48000); rs, n, kind, extra = new(), 0, None, 0; it = frames(); ahead = collections.deque(x for x in [next(it, None)] if x)

    def out(g):
        nonlocal n, extra
        if extra:
            k = min(extra, g.samples); extra -= k
            if k == g.samples: return []
            g = av.AudioFrame.from_ndarray(np.ascontiguousarray(g.to_ndarray()[:, k:]), format="fltp", layout="stereo"); g.sample_rate = 48000
        g.pts, g.time_base = n, Fraction(1, 48000); n += g.samples; return ao.encode(g)
    while ahead:
        f, t = ahead.popleft(); x = next(it, None)
        if x: ahead.append(x)
        k = f.format.name, f.layout.name, f.sample_rate
        if kind and k != kind:                                                    # TV recordings change between stereo and 5.1
            for g in rs.resample(None) or (): yield from out(g)
            rs = new()
        kind = k
        gap = 0 if t is None else round((t - t_from) * 48000) - n
        if gap < -4800 and not extra and x and x[1] is not None and abs(x[1] - t - f.samples / f.sample_rate) < .05: extra = -gap
        if gap > (4800 if n else 240) and (x is None or x[1] is None or 0 <= x[1] - t < 1):       # (a single wild timestamp is none)
            for g in rs.resample(None) or (): yield from out(g)
            rs = new(); gap = round((t - t_from) * 48000) - n
            while gap > 0:
                k = min(gap, 48000); g = av.AudioFrame.from_ndarray(np.zeros((2, k), np.float32), format="fltp", layout="stereo"); g.sample_rate = 48000; gap -= k; yield from out(g)
        for g in rs.resample(f): yield from out(g)
    if bad[0]: say(f"  audio: skipped {bad[0]} corrupt source audio packet(s) during AAC transcode")
    yield from ao.encode(None)


def assemble(src, video, template, out, t_from, duration):
    """video packets (an iterator; their stream looks like `template`) + the source's sound -> out, both in step, so that players don't
    have to jump around in a long file. MP3 and AAC 48 kHz stereo are copied bit-exact; any other audio is transcoded to AAC 48 kHz
    stereo. Returns "copy", "aac-transcode" or "none"."""
    s, o = av.open(str(src)), av.open(str(out), "w")
    try:
        vo = video_copy_stream(o, template); sound, ao, mode = iter(()), None, "none"
        if s.streams.audio and s.streams.audio[0].codec_context is not None:          # None: a format nobody here can decode
            if audio_copied(src): mode, ao = "copy", o.add_stream_from_template(s.streams.audio[0]); sound = _copied(s, t_from, duration)
            else: mode, ao = "aac-transcode", o.add_stream("aac", rate=48000, layout="stereo"); ao.bit_rate = 192000; sound = _encoded(s, ao, t_from, duration)
        video = iter(video); pv, pa = next(video, None), next(sound, None)
        while pv is not None or pa is not None:
            if pa is None or (pv is not None and pv.dts * pv.time_base <= pa.dts * pa.time_base): pv.stream = vo; o.mux(pv); pv = next(video, None)
            else: pa.stream = ao; o.mux(pa); pa = next(sound, None)
        return mode
    finally: o.close(); s.close()


def add_audio(src, video, out, t_from, duration):
    """the finished pictures (a file, removed afterwards) + the source's sound -> out: see assemble()"""
    with av.open(str(video)) as c: mode = assemble(src, (p for p in c.demux(c.streams.video[0]) if p.dts is not None), c.streams.video[0], out, t_from, duration)
    os.remove(video); return mode


def joined(parts, fps, on=None):
    """the packets of the parts one after another at exact CFR (segments: bframes=0, identical encoder settings => identical headers).
    on(n): called now and then with the number of frames so far; may raise"""
    extra, n = None, 0
    for p_ in parts:
        with av.open(str(p_)) as c:
            v = c.streams.video[0]; extra = extra or v.codec_context.extradata
            if v.codec_context.extradata != extra: raise RuntimeError(f"{p_} has different H.264 headers than {parts[0]}: delete it and re-run")
            for p in c.demux(v):
                if p.dts is None: continue
                p.pts = p.dts = round(Fraction(n) / fps / p.time_base); n += 1
                if on and n % 500 == 0: on(n)
                yield p


def concat(parts, out, fps):
    """Lossless packet concat"""
    with av.open(str(parts[0])) as first, av.open(str(out), "w") as o:
        vo = video_copy_stream(o, first.streams.video[0]); n = 0
        for p in joined(parts, fps): p.stream = vo; o.mux(p); n += 1
    return n
