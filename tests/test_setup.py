"""The release folder's setup (first_run.py): updates and downloads that were stopped, two windows at once, a login page instead of a file,
files that are there already. No internet, nothing is installed, seconds:  python -I -X utf8 tests/test_setup.py"""
import hashlib, http.server, json, os, shutil, subprocess, sys, tempfile, threading, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]; sys.dont_write_bytecode = True; BODY = bytes(range(256)) * 32768; SHA = hashlib.sha256(BODY).hexdigest(); MAC = sys.platform == "darwin"


def stand_in(root, url):
    """first_run.py of that folder with one small model and no packages"""
    sys.path.insert(0, str(root / "app"))
    if MAC: sys.path.insert(0, str(root / "app/mac")); import setup_mac; f = setup_mac.F; setup_mac.PROFILE = root / "app/first_run.py"      # (there: the Neural Engine is ready)
    else: import first_run as f
    f.portable_env(); f.PACKAGES, f.check_pc, f.free_gb = [], lambda: None, lambda: 50.0
    f.FILES = [("small model", "models/m.bin", url, len(BODY), SHA)]; return f


if len(sys.argv) > 1: getattr(stand_in(Path(sys.argv[1]), sys.argv[2]), sys.argv[3])(); os._exit(0)
checks, HOW = 0, ["fast"]


def ok(x, what):
    global checks
    checks += 1; assert x, what


class Server(http.server.BaseHTTPRequestHandler):
    def log_message(s, *a): pass

    def do_GET(s):
        r = s.headers.get("Range"); a = int(r[6:-1]) if r and HOW[0] != "no resume" else 0
        if HOW[0] == "login":
            d = b"<html>log in</html>"; s.send_response(200); s.send_header("Content-Length", str(len(d))); s.end_headers()
            s.wfile.write(d); return
        s.send_response(206 if a else 200); s.send_header("Content-Length", str(len(BODY) - a))
        if a: s.send_header("Content-Range", f"bytes {a}-{len(BODY) - 1}/{len(BODY)}")
        s.end_headers()
        try:
            for i in range(a, len(BODY), 1 << 20): s.wfile.write(BODY[i:i + (1 << 20)]); time.sleep(.3 if HOW[0] == "slow" else 0)
        except OSError: pass


with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as t:
    root = Path(t) / "h"; (root / "app").mkdir(parents=True); shutil.copy(ROOT / "first_run.py", root / "app")
    if MAC: (root / "app/mac").mkdir(); shutil.copy(ROOT / "mac/setup_mac.py", root / "app/mac")
    sv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Server)
    threading.Thread(target=sv.serve_forever, daemon=True).start(); url = f"http://127.0.0.1:{sv.server_port}/m"
    m, part = root / "models/m.bin", root / "models/m.bin.part"
    go = lambda what="run": subprocess.Popen([sys.executable, "-I", "-X", "utf8", __file__, str(root), url, what], stdout=subprocess.PIPE,
                                             stdin=subprocess.DEVNULL, text=True)
    end = lambda p: json.loads(p.communicate()[0].strip().splitlines()[-1])
    x = end(go("plan")); ok(x["ev"] == "need" and not x["check"], x)

    # two windows at once: the second one says so, the file is right
    m.parent.mkdir(exist_ok=True); part.write_bytes(BODY[:1 << 20]); HOW[0] = "slow"; one = go(); time.sleep(1); two = end(go())
    ok(two["ev"] == "error" and "another window" in two["text"], two)
    ok(end(one)["ev"] == "ready" and m.read_bytes() == BODY, "the first one finishes"); ok(end(go("plan"))["ev"] == "ready", "known from now on")

    # a setup that was killed doesn't lock the next one out
    HOW[0] = "slow"; m.unlink(); one = go(); time.sleep(1); one.kill(); one.wait(); ok(part.exists(), "part"); HOW[0] = "fast"
    ok(end(go())["ev"] == "ready" and m.read_bytes() == BODY, "after a kill")

    # a login page leaves the part alone; a server that can't resume starts over
    m.unlink(); part.write_bytes(BODY[:5 << 20]); HOW[0] = "login"; x = end(go()); ok(x["ev"] == "error" and part.read_bytes() == BODY[:5 << 20], x)
    HOW[0] = "fast"; ok(end(go())["ev"] == "ready", "goes on"); m.unlink(); part.write_bytes(BODY[:5 << 20]); HOW[0] = "no resume"
    ok(end(go())["ev"] == "ready" and m.read_bytes() == BODY, "starts over")

    # models copied from another folder: only checked; a damaged one is loaded again
    (root / "data/setup.json").unlink(); x = end(go("plan")); ok(x["check"] and x["gb"] == 0, x); HOW[0] = "login"
    ok(end(go())["ev"] == "ready", "no download")
    (root / "data/setup.json").unlink(); m.write_bytes(bytes(len(BODY))); HOW[0] = "fast"; ok(end(go())["ev"] == "ready" and m.read_bytes() == BODY, "damaged")

    # an update of a package that was stopped: what pip had moved aside doesn't count
    f = stand_in(root, url); site = root / "site"; sys.path.append(str(site)); f.PACKAGES = [("torchx-test", "2.0")]
    for d, v in (("torchx_test-2.0.dist-info", "2.0"), ("~orchx_test-1.0.dist-info", "1.0")):
        (site / d).mkdir(parents=True); (site / d / "METADATA").write_text(f"Metadata-Version: 2.1\nName: torchx-test\nVersion: {v}\n")
    ok(f.missing_packages() == [], f.missing_packages()); shutil.rmtree(site / "torchx_test-2.0.dist-info")
    ok(f.missing_packages() == f.PACKAGES, "really missing")
print(f"setup: {checks} checks passed", flush=True); os._exit(0)
