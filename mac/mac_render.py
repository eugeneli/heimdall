"""hybrid_recavsr.render_segment for Apple Silicon: the same steps, settings and result files. Two pieces of video go through the model at a
time, so that the GPU and the Neural Engine both stay busy; their frames arrive interleaved and wait until it is their turn."""
import collections, gc, hashlib, json, os, sys, time
from pathlib import Path

import torch
import fast_recavsr as R, hybrid_detail as KD, hybrid_faces as HF, hybrid_facefix as FX, hybrid_grain as GR, hybrid_motion as HM, hybrid_recavsr as H
import metal_ane, metal_between as SK, metal_engine as C, metal_post as MP, recavsr_util as U
from mac_torch import TORCH, out_of_memory

sys.modules["hybrid_skip"] = SK                    # the shared code asks it for VERSION, TAIL and FIRST; the original is Triton
cuda = TORCH.cuda
RUN_UP = 48                                         # frames before a preview, as in gui/engine.py


class Kept:
    """what the model made of the pieces of the last previews, by what went in: with another setting for what comes after it, a preview needn't
    run it again. At most `most` bytes, frames of pieces that aren't finished included: room for a whole piece is set aside at its first frame. The oldest go first"""
    def __init__(self, most=0): self.d, self.most, self.bytes, self.open, self.top, self.held = collections.OrderedDict(), most, 0, 0, 0, 0

    def get(self, k):
        if k in self.d: self.d.move_to_end(k); return self.d[k][0]

    def limit(self, most): self.most = most; self._fit(0)

    def _fit(self, n):
        while self.d and self.bytes + n > self.most: _, m = self.d.popitem(last=False)[1]; self.bytes -= m; self.hold(-m)

    def reserve(self, n):
        """is there room for n bytes more? Nothing has to go for a piece that is too large anyway"""
        if self.open + n > self.most: return False
        self._fit(n); self.bytes += n; self.open += n; self.top = max(self.top, self.bytes); return True

    def add(self, k, L, n):
        self.open -= n
        if k in self.d: self.bytes -= n; self.hold(-n)                          # (the same pictures twice in one preview)
        else: self.d[k] = L, n

    def drop(self, n, there): self.open -= n; self.bytes -= n; self.hold(-there)      # a run that was stopped
    def hold(self, n): self.held += n; cuda.aside = self.held                 # (what is there is no need of the render's: mac_torch.py)
    def clear(self): self.d.clear(); self.bytes = self.open = 0; self.hold(-self.held)
    size = staticmethod(lambda y: y.shape[1] * (y.shape[2] + -y.shape[2] % 32) * (y.shape[3] + -y.shape[3] % 32) * y.element_size())      # (cut out of whole blocks of 32)


def through(rt, run, pieces, streams, how=()):
    """run(pieces, streams); in a preview (rt.kept) only for the pieces the model hasn't seen yet"""
    kept = getattr(rt, "kept", None); todo = []
    if kept is None: yield from run(pieces, streams); return

    def model(P, streams):
        got = {}                                                              # piece -> [its key, frames in all, its frames, bytes of one | 0: no room]
        try:
            for i, j, y in run(iter([p for p, _ in P]), streams):
                if i not in got: k, n = next((k, len(p[1])) for p, k in P if p[0] == i); b = kept.size(y); got[i] = [k, n, [], b if kept.reserve(n * b) else 0]
                k, n, L, b = got[i]
                if b:
                    L.append((j, y)); kept.hold(b)
                    if len(L) == n: kept.add(k, L, n * b); got[i][3] = 0
                yield i, j, y
        finally:
            for _, n, L, b in got.values(): b and kept.drop(n * b, len(L) * b)

    for p in pieces:
        if callable(p): assert p(); continue                                  # one piece at a time: the one before has left completely by now
        i, x, size, seed = p; x = torch.as_tensor(x); k = hashlib.sha1(x.cpu().contiguous().numpy()).digest(), tuple(x.shape), tuple(size), seed, str(rt.FC.options), how
        L = kept.get(k)
        if L is not None: yield from ((i, j, y) for j, y in L)
        elif streams == 1: yield from model([(p, k)], 1)
        else: todo.append((p, k))
    if todo: yield from model(todo, 1 if len(todo) == 1 else streams)


def setup_engine(rt, a):
    rt.lean = a.resident < 0                       # memory is tight: one piece at a time
    rt.FC.options = dict(mid_window=None if a.mid_win == "off" else tuple(int(v) for v in a.mid_win.split("x")), anchors=a.keep_anchor)


def engine(rt, size):
    e = C.Engine(rt.model, *rt.padded_size(*size), 42, **rt.FC.options); e.check = rt.check; return e


def engine_run(rt, FC, u8, esize, piece, ov, warm, sink):
    """hybrid_upright._engine_run: u8 (n,h,w,3) -> sink(j, (3,eh,ew) float) for every frame, not in order"""
    before, after = getattr(rt, "part", None) or (0, None); u8 = u8[:after]              # a preview: the first and the last frame that anybody sees
    n = u8.shape[0]; P = [(s, min(s + piece, n), min(s + piece + ov, n)) for s in range(0, n, piece)]; half = {}; e = None
    L = [i for i, (_, end, _) in enumerate(P) if end > before - ov]      # frames before a preview that nobody sees
    late = {i: max(0, before - P[i][0] - RUN_UP) // 8 * 8 for i in L[:1]}                                   # ... and only a short run-up of the rest
    try:
        e = engine(rt, esize); pieces = ((i, u8[s + late.get(i, 0):e2], esize, (42, late.get(i, 0) // 4)) for i, (s, _, e2) in enumerate(P) if i in L)
        for i, k, rgb in through(rt, e.run, pieces, 1 if len(L) == 1 or getattr(rt, "lean", False) else None):
            s, end, _ = P[i]; k += late.get(i, 0); g = s + k; x = rgb[0].float()
            if g >= end and i + 1 not in L: continue
            if g >= end or (s and k < ov and i - 1 in L):                                    # in two pieces: crossfade once both are there
                if g not in half: half[g] = i, x; continue
                j, y = half.pop(g); old, new, s2 = (y, x, s) if i > j else (x, y, P[j][0])
                x = torch.lerp(old, new, min(1., max(0., (g - s2 - (warm - 1)) / max(1, ov - warm))))
            sink(g, x)
        assert not half
    finally:
        torch.mps.synchronize()
        if e: e.release(keep_kv=False)


def render_segment(*q):
    try:
        with out_of_memory(): return _render(*q)
    finally: MP.forget()


def _render(rt, a, info, ra, info_scan, plan, A, B, out, stats):
    n = B - A; t0 = time.perf_counter(); ew, eh = (int(v) for v in a.engine_wh.split("x")); esize = (eh, ew)
    ow, oh = (int(v) for v in (a.out_wh or a.engine_wh).split("x")); size = (oh, ow); wh = (info["width"], info["height"]); cuts = info_scan["cuts"]
    setup_engine(rt, a); H.Reader.deblock = not a.no_deblock; gc.collect(); cuda.empty_cache(); cuda.reset_peak_memory_stats()
    rd0 = H.Reader(a.input, A, n, wh, TORCH, blocks=a.keep_detail != "off"); store = R.Store(rd0, rt, size)
    part = str(out) + ".part.mp4"; writer = R.Writer(rt, part, ow, oh, info["fps"], a.preset, a.crf, batch=2); mix = None
    shots = U.shots(A, B, cuts); cut = {x for x, _ in shots}; P = [p for p in plan if A <= p[0] < B]
    assert P[0][0] == A and P[-1][1] == B and all(x[1] == y[0] for x, y in zip(P, P[1:])), "plan does not cover the segment"
    # + where a piece ends with its overlap: the same as on Windows, never past a cut
    P = [(s, e, e if e == B or e in cut else min(e + H.OV, P[i + 1][1]), k) for i, (s, e, k) in enumerate(P)]
    if a.face_dir:
        W = H.wait_faces(a.face_dir, A, B)
        if W:
            mix = FX.Mixer(TORCH, rt.F, rt.device, H.Fixer, wh, (ow, oh), W, a.external, a.span)
            writer.hook = lambda k, pl: (A + k) in W and mix(A + k, store.lr[k], pl)
    if a.grain != "off":                                                      # last: swapped faces get it too
        gr = GR.Grain(TORCH, rt.F, H.Fixer(rt, wh[1], size, 0).blur, wh[::-1], size, rt.lw); face = writer.hook
        writer.hook = lambda k, pl: (face and face(k, pl), gr(store.lr[k].to(rt.device), pl, oh, 1023, A + k, A + k in cut))
    with torch.inference_mode():
        ra.mc_lock = a.mc_lock
        if a.mc_lock == "auto":
            mo = HM.segment_motion(a.input, A, B, cuts, Path(a.worker).parent); ra.mc_shots = {s for s, m in mo.items() if m >= a.mc_min_drift}
            H.say(f"  MC-StaticLock auto: {len(ra.mc_shots)} of {len(mo)} shots ({sum(e - s for s, e in shots if s in ra.mc_shots)} of {n} frames)")
        post = R.Post(rt, ra, store, shots, A, writer); fix = H.Fixer(rt, wh[1], size, a.tone_anchor)
        keep = None if a.keep_detail == "off" else KD.Detail(TORCH, rt.F, fix.blur, a.keep_detail, wh[::-1], rt.lw)
        tf = Path(a.face_dir) / f"tilted_{A}_{B}.json" if a.face_dir else None
        if a.tilted == "upright" and tf is not None and tf.exists() and json.loads(tf.read_text()):
            import hybrid_upright as HU

            x0, x1 = getattr(a, "upright", None) or (A, B)                     # a preview: faces that are there before and after it

            first = getattr(a, "seen", A)                                     # a preview: the first frame that is shown or that the static and the moving lock look back at

            def rd(f0, k):
                rt.part = max(0, first - f0), max(0, B - f0)
                r = H.Reader(a.input, f0, k, wh, TORCH)
                for _ in range(k): yield r.get()
            try: turn = HU.build(rt, rt.FC, json.loads(tf.read_text()), rd, x0, x1, cuts, wh, size, HF.PIECE, H.OV, H.WARM, H.say, eh * ew, a.tilted_max, a.tilted_zero)
            finally: rt.part = None                                            # (a region fix with the same rt wants all of its frames)
            if turn: post.pre_hook = lambda k, f: turn(k + A - x0, f)
            gc.collect(); cuda.empty_cache()
        mh, mw = rt.lanczos(eh, oh), rt.lanczos(ew, ow); fast = not (oh % 4 or ow % 4)      # metal_post.tone works on blocks of 4x4
        ahead, tail, cur, at, rt.waiting = {}, {}, 0, 0, 0                     # ahead: piece -> its frames as they came from the model; waiting: how many, for gui/full.py's speed
        ext = sp = sr = None

        def finished():
            """is the next frame there?"""
            return cur < len(P) and (P[cur][3] == "T" or at in ahead.get(cur, ()))

        def advance(limit):
            """up to `limit` frames, in order: scaled, tone matched, detail kept, crossfaded, on to the post chain"""
            nonlocal cur, at, ext, sp, sr
            while limit > 0 and finished():
                s, e, e2, kind = P[cur]; g = s + at; limit -= 1; rt.check(); store.pull_to(g - A + 1); u = store.s_frame(g - A).contiguous(); o = u.float().div_(127.5).sub_(1)
                if kind == "T":
                    x = o
                    if not at:
                        fix.hold = None; ext = R.Reader(a.external, s, e2 - s, (ow, oh), TORCH) if a.external else None
                        if a.span: import hybrid_span; sp = sp or hybrid_span.Span(TORCH, rt.device, size); sr = H.Reader(a.input, s, e2 - s, wh, TORCH)
                    if ext: x = fix.external(ext.get().to(rt.device).permute(2, 0, 1).float().div_(127.5).sub_(1), x)
                    if a.span: x = fix.tone(sp(sr.get()), x, 1.)
                else:
                    if not at and keep is not None: keep.reset()
                    x = ahead[cur].pop(at)[0]; rt.waiting -= 1
                    if size != esize: x = mh @ x.float() @ mw.T
                    x = MP.tone(x.contiguous(), u, a.tone_anchor, 3. * fix.px / 4).float() if fast else fix.tone(x.float(), o)
                    if keep is not None: x = keep(x, o, rd0.blocks[g - A])
                if g in tail: x = torch.lerp(tail.pop(g).float(), x, min(1., max(0., (at - (H.WARM - 1)) / (H.OV - H.WARM))))
                if g >= e: tail[g] = x.half()
                else: post.push(x.clamp(-1, 1)[None])
                at += 1
                if g + 1 == e2: ahead.pop(cur, None); cur, at = cur + 1, 0

        def feed():
            last = None
            for i, (s, e, e2, kind) in enumerate(P):
                if kind == "T": continue
                if a.resident < 0 and last is not None:                       # memory is tight: the piece before leaves completely first
                    k = P[last][2] - P[last][0] - 1; yield lambda: cur > last or k in ahead.get(last, ())
                    advance(1 << 60); torch.mps.synchronize(); gc.collect(); cuda.empty_cache()
                last = i
                while s - P[cur][0] - at > 500:                               # don't read far ahead: all source frames up to this piece stay in memory
                    if finished(): advance(8)
                    else: yield finished
                store.pull_to(e2 - A); yield i, torch.stack([store.lr[j - A] for j in range(s, e2)]), esize, (42, 0 if i or a.skip_frames else getattr(a, "late", 0) // 4)
        eng = engine(rt, esize) if any(p[3] == "R" for p in P) else None; streams = 1 if a.resident < 0 or sum(p[3] == "R" for p in P) == 1 else None; seen = [0, 0]
        go = (lambda p, k: SK.run(eng, p, metal_ane.GpuMark, count=seen, streams=k)) if a.skip_frames else eng and eng.run
        # (nothing kept from long stretches: there feed() waits for frames that are finished)
        run = eng and (through(rt, go, feed(), streams, a.skip_frames) if n <= 500 else go(feed(), streams))
        try:
            for i, k, rgb in run or ():
                ahead.setdefault(i, {})[k] = rgb; rt.waiting += 1; cuda.note()
                many = rt.waiting > 64 and P[cur][3] == "T"                   # a long stretch without the model: what comes after it would fill the memory
                advance(8 if many else 1 + (i == cur or len(ahead.get(cur, ())) > 8))      # not all at once: the transformer needs the GPU too
        finally:
            if eng: run.close(); torch.mps.synchronize(); eng.release(keep_kv=False)
        advance(1 << 60); assert cur == len(P) and not tail and not ahead; ps = post.finish()
    written, drain = writer.close(); assert written == n and U.packets(part) == n - getattr(writer, "dropped", 0), (written, n)
    os.replace(part, out); wall = time.perf_counter() - t0; frames = {k: sum(e - s for s, e, _, q in P if q == k) for k in "RT"}
    if mix: ps["nan_count"] += int(mix.nan)
    st = dict(frames=n, src_start=A, sec=dict(R=wall), kind_frames=frames, wall_gpu_s=wall, encode_drain_s=drain, enc_busy_s=writer.enc_busy, face_frames=mix.n if mix else 0,
              writer_stall_s=writer.stall, source_mix_max=fix.mixed, grain_added=round(gr.added / max(1, (n + 49) // 50), 3) if a.grain != "off" else None, through_model=seen if a.skip_frames else None,
              peak_reserved_gb=cuda.note() / 2 ** 30, alloc_retries=0,      # (Metal keeps no count of them: this is no measurement)
              conv_busy_s=writer.conv_busy, **ps)
    Path(stats).write_text(json.dumps(st))
    H.say(f"  done: [{A}, {B}) {n}f in {wall:.0f}s, {n / wall:.2f} fps | {frames['T']}f without the model | drain {drain:.0f}s peak {st['peak_reserved_gb']:.2f} GB NaN {st['nan_count']}" + (f" | through the model {100 * seen[0] / max(1, seen[1]):.0f}%" if a.skip_frames else ""))
