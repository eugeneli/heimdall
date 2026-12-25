"""Builds the release zip: dist/Heimdall-<VERSION>.zip

    python -I tools/build_release.py [--python DIR]

DIR is an embeddable Python 3.13 for Windows (the folder with python.exe, python313.zip, include and libs); default: the
one running this script. Only its own files are taken, plus pip; the packages come at the first start (first_run.py).
Nothing is downloaded here.
"""
import argparse, shutil, subprocess, sys, zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CSC = Path(r"C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe")
VC = ["msvcp140.dll", "msvcp140_1.dll", "msvcp140_2.dll", "concrt140.dll", "vcomp140.dll"]   # Microsoft's C++ runtime: PyTorch needs it, not every PC has it


def python(src, dst):
    """the embeddable Python with pip, without the site-packages of the PC that builds"""
    for p in src.iterdir():
        if p.is_file() and p.suffix.lower() in (".exe", ".dll", ".pyd", ".zip", ".cat", ".txt") and p.name != "get-pip.py": shutil.copy2(p, dst / p.name)
    for d in ("include", "libs"):                                                   # Triton compiles against these
        if not (src / d).is_dir(): sys.exit(f"{src} has no {d} folder: Triton needs it. Use a Python with include and libs.")
        shutil.copytree(src / d, dst / d)
    pth = next(src.glob("python3*._pth")); stdlib = next(src.glob("python3*.zip")).name
    (dst / pth.name).write_text(f"{stdlib}\n.\nimport site\n", encoding="utf8")
    sp = dst / "Lib" / "site-packages"; sp.mkdir(parents=True)
    for p in (src / "Lib" / "site-packages").iterdir():
        if p.name == "pip" or (p.name.startswith("pip-") and p.name.endswith(".dist-info")):
            shutil.copytree(p, sp / p.name, ignore=shutil.ignore_patterns("__pycache__"))
    for n in VC:
        f = Path(r"C:\Windows\System32") / n
        if not f.exists(): sys.exit(f"{f} is missing: install the Microsoft Visual C++ Redistributable (x64) on this PC first")
        shutil.copy2(f, dst / n)


def app(dst):
    """the repository's tracked files, as committed or edited (a new file goes in once it is added to git)"""
    files = subprocess.run(["git", "ls-files", "--cached"], cwd=REPO, capture_output=True, text=True, check=True).stdout.splitlines()
    for f in files:
        if f.startswith((".git", "launcher/", "tools/")) or not (REPO / f).exists(): continue      # (deleted but not yet committed)
        (dst / f).parent.mkdir(parents=True, exist_ok=True); shutil.copy2(REPO / f, dst / f)
    (dst / "portable").write_text("This copy keeps its data, models and caches in the folder above. See first_run.py.\n", encoding="utf8")


def launcher(dst):
    r = subprocess.run([str(CSC), "-nologo", "-codepage:65001", "-optimize", "-target:winexe", f"-win32icon:{REPO / 'gui' / 'icons' / 'heimdall.ico'}",
                        "-r:System.Web.Extensions.dll", "-r:System.Windows.Forms.dll", "-r:System.Drawing.dll", f"-out:{dst / 'Heimdall.exe'}",
                        str(REPO / "launcher" / "Heimdall.cs")], capture_output=True, text=True)
    if r.returncode: sys.exit("the launcher didn't compile:\n" + r.stdout + r.stderr)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--python", type=Path, default=Path(sys.executable).parent); a = ap.parse_args()
    if not (a.python / "python313.dll").exists(): sys.exit(f"{a.python} is not an embeddable Python 3.13")
    ver = (REPO / "VERSION").read_text().strip(); name = f"Heimdall-{ver}"
    out = REPO / "dist" / name; shutil.rmtree(out, ignore_errors=True); out.mkdir(parents=True)
    (out / "python").mkdir(); python(a.python, out / "python"); (out / "app").mkdir(); app(out / "app"); launcher(out)
    z = out.parent / f"{name}.zip"; z.unlink(missing_ok=True)
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as f:
        for p in sorted(out.rglob("*")):
            if p.is_file(): f.write(p, Path(name) / p.relative_to(out))
    print(f"{z}  {z.stat().st_size / 2**20:.1f} MB")


if __name__ == "__main__":
    main()
