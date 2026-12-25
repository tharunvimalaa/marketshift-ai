"""Reports whether this machine can build, train and serve. Exit code 1 if something required is missing."""
import os
import platform
import shutil
import subprocess
import sys

from marketshift.config import ART, ROOT, load_config

bad = 0


def line(ok: bool | None, name: str, detail: str) -> None:
    global bad
    bad += ok is False
    print(f"[{'ok' if ok else 'warn' if ok is None else 'FAIL':>4}] {name:22s} {detail}")


def ver(*c: str) -> str | None:
    try:
        return subprocess.run(c, capture_output=True, text=True, check=True).stdout.splitlines()[0]
    except (OSError, subprocess.CalledProcessError, IndexError):
        return None


line(True, "operating system", platform.platform())
cxx = ver(os.environ.get("CXX", "c++"), "--version")
line(bool(cxx), "c++ compiler", cxx or "none found")
line(sys.version_info[:2] == (3, 12), "python", platform.python_version())
for tool, need in (("cmake", True), ("ninja", True), ("node", True), ("npm", True), ("docker", False), ("clang-tidy", False)):
    v = ver(tool, "--version") if shutil.which(tool) else None
    line(True if v else (False if need else None), tool, v or "not found" + ("" if need else " (optional)"))
free = shutil.disk_usage(ROOT).free / 1e9
line(free > 30 or None, "free disk", f"{free:.0f} GB (local profile downloads about 23 GB)")
import psutil

mem = psutil.virtual_memory().total / 2**30
line(mem >= 15 or None, "memory", f"{mem:.0f} GB")
import torch

acc = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else None
line(True if acc else None, "accelerator", acc or "none; training falls back to CPU")
r = subprocess.run([sys.executable, "-c", "import lightgbm"], check=False, capture_output=True, text=True)
line(r.returncode == 0, "lightgbm", "imports" if r.returncode == 0 else "cannot load; on macOS run `brew install libomp`")
line((ROOT / "third_party/onnxruntime/include").exists() or None, "onnxruntime c++", "third_party/onnxruntime (scripts/setup_native.sh)")
line((ROOT / "build/release/marketshift").exists() or None, "native build", "build/release (make cpp-build)")
for prof in ("smoke", "local", "research"):
    try:
        c = load_config(prof)
        s = c["hf"]["splits"]
        order = [str(d) for k in ("train", "val", "calib", "test", "forward") for d in s.get(k, [])]
        line(order == sorted(order) and c["hf"]["reserved_asset"] not in c["hf"]["assets"], f"config {prof}", "splits chronological, reserved asset held out")
    except (OSError, KeyError) as e:
        line(False, f"config {prof}", repr(e))
n = len(list((ROOT / "data/raw/tardis").rglob("*.csv.gz"))) if (ROOT / "data/raw/tardis").exists() else 0
line(n > 0 or None, "tardis files", str(n))
line((ROOT / "data/raw/zenodo").exists() or None, "zenodo archive", "data/raw/zenodo")
line((ART / "selection_hf.json").exists() or None, "trained models", "artifacts/selection_hf.json")
sys.exit(1 if bad else 0)
