"""Builds the Mac app: dist/Heimdall-<VERSION>-mac.zip, on a Mac with Apple's command line tools (xcode-select --install)

    python3 tools/build_mac.py --python DIR

DIR is an unpacked python-build-standalone Python 3.13 for aarch64-apple-darwin ("install_only"; the folder with bin and lib). Only Python itself is
taken from it; the packages come at the first start (mac/setup_mac.py). Nothing is downloaded here. The app is not signed with an Apple
Developer ID: macOS blocks its first start until the user allows it (README).
"""
import argparse, hashlib, plistlib, shutil, subprocess, sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
WINDOWS = ("launcher/", "tools/", "tests/", "winface.ps1", "gui/frame.py", ".git")          # what the Mac app doesn't need
LEFT_OUT = ("test", "idlelib", "tkinter", "turtledemo", "lib2to3", "__pycache__", "site-packages", "itcl*", "tcl*", "tk*", "thread[0-9]*", "libtcl*", "libtk*", "_tkinter*", "pkgconfig", "*.a", "*.tbd*")
MOVIES = ["public.movie", "public.video", "org.matroska.mkv", "public.avi", "public.mpeg", "public.mpeg-2-transport-stream"]
run = lambda *a, **k: subprocess.run([str(x) for x in a], check=True, **k)


def python(src, dst):
    """Python and pip, without the packages of whoever builds"""
    shutil.copytree(src / "lib", dst / "lib", symlinks=True, ignore=shutil.ignore_patterns(*LEFT_OUT)); (dst / "bin").mkdir()
    shutil.copy2(src / "bin" / "python3.13", dst / "bin" / "python3.13"); (dst / "bin" / "python3").symlink_to("python3.13")
    a, b = (d / "lib" / "python3.13" / "site-packages" for d in (src, dst)); b.mkdir()
    for p in a.iterdir():
        if p.name == "pip" or p.name.startswith("pip-") and p.name.endswith(".dist-info"): shutil.copytree(p, b / p.name, ignore=shutil.ignore_patterns("__pycache__"))
    if not (b / "pip").exists(): sys.exit(f"{src} has no pip")


def app(dst):
    """the repository's tracked files, as committed or edited (a new file goes in once it is added to git)"""
    for f in subprocess.run(["git", "ls-files", "--cached"], cwd=REPO, capture_output=True, text=True, check=True).stdout.splitlines():
        if f.startswith(WINDOWS) or not (REPO / f).exists(): continue
        (dst / f).parent.mkdir(parents=True, exist_ok=True); shutil.copy2(REPO / f, dst / f)
    (dst / "portable").write_text("This copy keeps its data, models and caches in the folder above. See mac/setup_mac.py.\n", encoding="utf8")


def stamp(d):
    """what the launcher compares: another build, another stamp"""
    h = hashlib.sha1()
    for p in sorted(d.rglob("*")):
        if p.is_file() and not p.is_symlink(): h.update(str(p.relative_to(d)).encode()); h.update(p.read_bytes())
    (d / "stamp").write_text(h.hexdigest())


def icon(to, tmp):
    s = tmp / "h.iconset"; s.mkdir()
    for n in (16, 32, 128, 256):
        for k in (1, 2):
            if n * k <= 512: run("sips", "-z", n * k, n * k, REPO / "gui" / "icons" / "heimdall.png", "--out", s / f"icon_{n}x{n}{'@2x' * (k == 2)}.png", stdout=subprocess.DEVNULL)
    run("iconutil", "-c", "icns", s, "-o", to); shutil.rmtree(s)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--python", type=Path, required=True); a = ap.parse_args()
    if not (a.python / "lib" / "libpython3.13.dylib").exists(): sys.exit(f"{a.python} is not a standalone Python 3.13")
    ver = (REPO / "VERSION").read_text().strip(); out = REPO / "dist"; A = out / "Heimdall.app"; C = A / "Contents"; shutil.rmtree(A, ignore_errors=True)
    for d in ("MacOS", "Resources/python", "Resources/app"): (C / d).mkdir(parents=True)
    python(a.python.resolve(), C / "Resources" / "python"); app(C / "Resources" / "app"); [stamp(C / "Resources" / d) for d in ("python", "app")]; icon(C / "Resources" / "Heimdall.icns", out)
    run("xcrun", "clang", "-O2", "-fobjc-arc", "-Wall", "-Werror", "-arch", "arm64", "-mmacosx-version-min=15.0", "-framework", "Cocoa", REPO / "launcher" / "Heimdall.m", "-o", C / "MacOS" / "Heimdall")
    info = dict(CFBundleName="Heimdall", CFBundleDisplayName="Heimdall", CFBundleIdentifier="io.github.heimdall.upscaler", CFBundleExecutable="Heimdall", CFBundleIconFile="Heimdall", CFBundlePackageType="APPL",
                CFBundleShortVersionString=ver, CFBundleVersion=ver, LSMinimumSystemVersion="15.0", LSArchitecturePriority=["arm64"], NSHighResolutionCapable=True, LSApplicationCategoryType="public.app-category.video",
                CFBundleDocumentTypes=[dict(CFBundleTypeName="Video", CFBundleTypeRole="Viewer", LSHandlerRank="Alternate", LSItemContentTypes=MOVIES)])
    (C / "Info.plist").write_bytes(plistlib.dumps(info))
    run("codesign", "--force", "--sign", "-", A)                                       # "ad hoc": without any signature an Apple chip doesn't run it at all
    z = out / f"Heimdall-{ver}-mac.zip"; z.unlink(missing_ok=True); run("ditto", "-c", "-k", "--norsrc", "--noextattr", "--keepParent", A, z)      # (without "._" files: they break the signature with other unzip tools)
    print(f"{z}  {z.stat().st_size / 2 ** 20:.1f} MB")


if __name__ == "__main__":
    main()
