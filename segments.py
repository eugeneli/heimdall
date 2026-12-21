"""Cut-aligned segments of a render, their files and the render worker process: what makes a render resumable."""
import json, subprocess
from pathlib import Path

import recavsr_util as U

HERE = Path(__file__).resolve().parent
say = U.say


def plan(start, end, cuts, seg):
    """Segments [a, b) whose boundaries are scene cuts: the cut nearest to a+seg within [a+seg/2, a+2*seg], else the
    first cut after a+seg/2, else the end. The tail (<= 1.5*seg) is merged into the last segment."""
    edges, a = [start], start
    while end - a > seg * 1.5:
        near = [c for c in cuts if a + seg // 2 <= c <= a + seg * 2 and c < end]
        if near:
            e = min(near, key=lambda c: abs(c - a - seg))
        else:
            later = [c for c in cuts if a + seg // 2 <= c < end]
            e = later[0] if later else end
        edges.append(e)
        a = e
        if e == end:
            break
    if edges[-1] != end:
        edges.append(end)
    segs = [dict(i=i, a=x, b=y) for i, (x, y) in enumerate(zip(edges[:-1], edges[1:]))]
    assert segs[0]["a"] == start and segs[-1]["b"] == end and all(s["b"] > s["a"] for s in segs)
    assert all(p["b"] == q["a"] for p, q in zip(segs[:-1], segs[1:]))
    assert sum(s["b"] - s["a"] for s in segs) == end - start
    return segs


class Job:
    def __init__(self, work, segs):
        self.work, self.segs = work, segs

    def mp4(self, s):
        return self.work / f"seg_{s['i']:04d}.mp4"

    def ok_file(self, s):
        return self.work / f"seg_{s['i']:04d}.ok.json"

    def stats(self, s):
        return self.work / f"seg_{s['i']:04d}.stats.json"

    def done(self, s):
        return self.ok_file(s).exists() and self.mp4(s).exists() and U.packets(self.mp4(s)) == s["b"] - s["a"]

    def todo(self):
        return [s for s in self.segs if not self.done(s)]

    def accept(self, s):
        """Verify a segment the child finished and mark it done."""
        mp4, st_f = self.mp4(s), self.stats(s)
        if not mp4.exists() or not st_f.exists():
            return None
        st = json.loads(st_f.read_text())
        n = s["b"] - s["a"]
        got = U.packets(mp4)
        if got != n or st.get("frames") != n:
            say(f"  segment {s['i'] + 1}: {got} frames in file, expected {n}: discarded")
            mp4.unlink(missing_ok=True)
            return None
        if st.get("nan_count", 1):
            say(f"  segment {s['i'] + 1}: {st.get('nan_count')} NaNs: discarded")
            mp4.unlink(missing_ok=True)
            return None
        info = {k: st[k] for k in ("frames", "nan_count", "peak_reserved_gb", "alloc_retries", "wall_gpu_s",
                                   "s_per_300f_steady", "encode_drain_s") if k in st}
        self.ok_file(s).write_text(json.dumps(info))
        return info


def run_child(cmd, log, on_line):
    with open(log, "a", encoding="utf-8") as lf:
        p = subprocess.Popen(cmd, cwd=str(HERE), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             encoding="utf-8", errors="replace", bufsize=1)
        for line in p.stdout:
            lf.write(line); lf.flush()
            on_line(line.rstrip())
        return p.wait()
