"""python -I -X utf8 tests/test_mac_render.py    mac/mac_render.py's way of getting every frame out once, right and in order, with a made-up model, clock and post chain:
two pieces at a time and one, what is kept from the last previews, how many source frames are held. Only on a Mac; no GPU, half a minute"""
import json, random, sys, tempfile, threading, time
from pathlib import Path
from types import SimpleNamespace as NS
if sys.platform != "darwin": print("mac render: only on a Mac"); sys.exit(0)
ROOT = Path(__file__).resolve().parents[1]; sys.dont_write_bytecode = True; TMP = tempfile.TemporaryDirectory(); D = Path(TMP.name); checks = 0
sys.path[:0] = [str(ROOT), str(ROOT / "gui"), str(ROOT / "standalone"), str(ROOT / "mac")]
import torch


def ok(x, what):
    global checks
    checks += 1; assert x, what


class Event:
    record = synchronize = lambda s: None; query = lambda s: True
G = torch.mps; G.Event = Event; G.synchronize = G.empty_cache = lambda: None; G.driver_allocated_memory = G.current_allocated_memory = lambda: 0      # nothing reaches the GPU
import hybrid_recavsr as H, mac_render as M, metal_ane as A, metal_engine as C, metal_post as MP, fast_recavsr as R, recavsr_util as U
LATE = dict(lq=.0004, step=.0016, dec=.0004); STAT, NP = {}, [0]


class Mark(A.GpuMark):
    def __init__(s, t=0): s.t, s.done, s.error = t, False, None
    def run(s): time.sleep(s.t)


class Stream:                                       # metal_engine.Stream; what it makes of a frame is the frame
    def __init__(s, e): pass
    def start_lq(s): pass
    def start_step(s, seed): pass
    def start_decode(s): s.dframe = 0
    def lq(s, x): STAT["model"] += 1; yield Mark(LATE["lq"]); return x
    def step(s, t): yield Mark(LATE["step"]); return torch.zeros(1, 1, (t.shape[0] + 3) // 4, 1, 1)
    def decode_one(s, lat, lq): yield Mark(LATE["dec"]); s.dframe += 1; return lq / 127.5 - 1


class Engine(C.Engine):
    def __init__(s): s.ane, s.workers, s.streams, s.check = [0], A.workers(), [], lambda: None
    def _stream(s, i):
        while len(s.streams) <= i: s.streams.append(Stream(s))
        return s.streams[i]
    def release(s, keep_kv=True): s.streams = []


def lq(x, block, size):
    x = torch.as_tensor(x).permute(0, 3, 1, 2).float(); return torch.cat([x, x[-1:].expand(block - len(x), -1, -1, -1)]) if len(x) < block else x


class Reader:                                       # frame g: its number in two bytes
    def __init__(s, f, a, n, wh, t, blocks=False): s.a, s.n, s.i, s.blocks = a, n, 0, []
    def get(s):
        if s.i >= s.n: return None
        s.i += 1; g = s.a + s.i - 1; return torch.zeros((4, 4, 3), dtype=torch.uint8) + torch.tensor([g % 251, g // 251, 0], dtype=torch.uint8)


class Writer:
    def __init__(w, *q, **k): w.n = w.stall = w.enc_busy = w.conv_busy = 0; w.hook = None
    def close(w): return w.n, 0.


class Post:
    def __init__(p, rt, ra, store, shots, a, w): p.s, p.w, p.i, p.o, p.out = store, w, 0, 0, []
    def push(p, x):
        p.out.append(float(x.float().mean())); p.i += 1; p.w.n += 1; STAT["held"] = max(STAT["held"], len(p.s.lr)); p.o = max(p.o, p.i - 7); p.s.evict(p.o - 24, p.o); p.s.drop_s(p.o)
    def finish(p): STAT["out"] = p.out; return dict(nan_count=0)


class Fixer:
    def __init__(f, *q): f.px, f.mixed, f.hold, f.blur = 1., 0., None, None
    def tone(f, x, o): return x


A.GpuMark, C.prepare_lq, H.Reader, R.Writer, R.Post, H.Fixer = Mark, lq, Reader, Writer, Post, Fixer; M.engine = lambda rt, size: Engine(); MP.tone = lambda x, u, *q: x; MP.forget = lambda: None
R.Store.src_hr_u8 = lambda s, a, b: torch.stack([s.lr[i].permute(2, 0, 1) for i in range(a, b)]); M.cuda = NS(empty_cache=lambda: None, reset_peak_memory_stats=lambda: None, note=lambda: STAT.update(waiting=max(STAT["waiting"], STAT["rt"].waiting)) or 0)
U.packets, H.say = lambda p: NP[0], lambda *a: None


def render(P, cuts=(), kept=None, resident=30, size="4x4"):
    a, b = P[0][0], P[-1][1]; NP[0] = b - a; rt = NS(device="cpu", F=torch.nn.functional, lw=None, FC=NS(options={}), lanczos=lambda x, y: torch.eye(4), check=lambda: None, kept=kept); STAT.update(held=0, model=0, waiting=0, rt=rt)
    q = NS(resident=resident, mid_win="off", keep_anchor=False, engine_wh=size, out_wh=None, no_deblock=True, input="x", keep_detail="off", preset="", crf=0, face_dir=None, grain="off", mc_lock="off",
           tilted="off", tone_anchor=0, external=None, span=False, skip_frames=False, worker="x"); o = D / "o.mp4"; Path(str(o) + ".part.mp4").write_bytes(b""); E = []

    def go():
        try: M._render(rt, q, dict(width=4, height=4, fps=25), NS(), dict(cuts=list(cuts)), P, a, b, o, D / "st.json")
        except BaseException as x: E.append(x)
    t = threading.Thread(target=go, daemon=True); t.start(); t.join(60); assert not t.is_alive(), ("hangs", P, resident)
    if E: raise E[0]
    want = [(g % 251 + g // 251) / 3 / 127.5 - 1 for g in range(a, b)]; got = STAT["out"]
    assert len(got) == b - a and all(abs(x - y) < 5e-4 for x, y in zip(got, want)) and not rt.waiting and json.loads((D / "st.json").read_text())["frames"] == b - a, ("wrong frames", P, resident); return got


def cut(ns, kinds):
    g, L = 0, []
    for n, k in zip(ns, kinds): L.append((g, g + n, k)); g += n
    return L


# ---- full renders: every frame once and in order, few source frames held
rnd = random.Random(1)
for k in range(12):
    ns = [rnd.choice([30, 60, 96, 150, 245, 341]) for _ in range(rnd.randint(1, 8))]; P = cut(ns, [rnd.choice("RRT") for _ in ns]); c = [p[0] for p in P[1:] if rnd.random() < .5]
    ok(render(P, c) == render(P, c, resident=-1), "one piece at a time gives the same")
render(cut([245] * 8, "RTTTTTTR")); ok(STAT["held"] < 900, f"{STAT['held']} source frames held through a long stretch without the model")
render(cut([245, 200, 110, 60, 200], "TTRRR")); ok(STAT["waiting"] < 300, f"{STAT['waiting']} finished frames wait for such a stretch")

# ---- previews
for one in (30, -1):
    for k in range(10):
        ns = [rnd.choice([40, 60, 96, 120]) for _ in range(rnd.randint(1, 4))]; P = cut(ns, [rnd.choice("RRRT") for _ in ns]); c = [p[0] for p in P[1:] if rnd.random() < .5]; kept = M.Kept(1 << 30)
        x = render(P, c, None, one), render(P, c, kept, one), render(P, c, kept, one); ok(x[0] == x[1] == x[2] and not STAT["model"], "the same again without the model")
        if len(kept.d) > 1: k, (L, n) = kept.d.popitem(last=bool(k % 2)); kept.bytes -= n; kept.hold(-n); ok(render(P, c, kept, one) == x[0] and STAT["model"], "only a part of it kept")
P = cut([60], "R"); kept = M.Kept(1 << 30); render(P, kept=kept); render(P, kept=kept, size="8x4"); ok(STAT["model"], "another model size is something else")
kept = M.Kept(60 * 6144 - 1); render(P, kept=kept); ok(not kept.d and not kept.top and not kept.held, "a piece that is too large takes no memory"); render(P, kept=kept); ok(STAT["model"], "and runs again")
kept = M.Kept(1 << 30); render(cut([300, 245], "RR"), kept=kept); ok(not kept.d, "a long render keeps nothing")
print(f"mac render: {checks} checks passed", flush=True)
