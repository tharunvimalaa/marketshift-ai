"""Keeps keys, personal data and restricted market data out of anything that leaves this machine.

  docker         exports exactly what a Docker build would receive and scans it
  public --out   builds a separate publishable folder from an allowlist, without Git history, and scans it
  scan PATH      scans a folder
"""
import argparse
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PUBLIC_DIRS = ("cpp/", "src/", "scripts/", "configs/", "frontend/", "tests/", ".github/", "docs/", "artifacts/")
PUBLIC_FILES = {"README.md", "CMakeLists.txt", "CMakePresets.json", "Makefile", "Dockerfile", "docker-compose.yml", ".dockerignore", ".gitignore", ".env.example", ".clang-format", ".clang-tidy", "LICENSE",
                "pyproject.toml", "uv.lock"}
# Private notes, and everything made from Binance files: their terms do not allow sharing models.
WITHHELD = re.compile(r"^(docs/(interview_guide|demo_script|resume_bullets)\.md$|artifacts/.*(binance|crossvenue|-xv-))")
MODELS = ("artifacts/onnx/hf/lstm-s1.onnx", "artifacts/onnx/lobstream/lstm-dense-s1.onnx")  # not in Git, so copied by name
BINARY = re.compile(r"^(docs/(figures|screenshots)/[\w-]+\.png|artifacts/simulations/(fills|results|decisions)\.parquet|" + "|".join(map(re.escape, MODELS)) + ")$")
TEXT = {".py", ".md", ".json", ".yaml", ".yml", ".toml", ".lock", ".txt", ".sh", ".hpp", ".cpp", ".h", ".ts", ".tsx", ".js", ".mjs", ".css", ".html", ".svg", ".bib", ".cmake", ".sha256", ".example", ".in", ".woff2", ""}
KEY_FILES = re.compile(r"^(\.env(?!\.example$).*|.*\.(pem|key|p12|pfx)|id_(rsa|ed25519|ecdsa).*|\.netrc|credentials.*)$")
SECRETS = {"private key": rb"-----BEGIN [A-Z ]*PRIVATE KEY", "cloud or API token": rb"\b(AKIA[0-9A-Z]{16}|gh[pousr]_[A-Za-z0-9]{30,}|github_pat_\w{30,}|sk-[A-Za-z0-9_-]{24,}|hf_[A-Za-z0-9]{30,}|xox[bpas]-[\w-]{10,})",
           "Tardis key": rb"\bTD\.[A-Za-z0-9_-]{8,}", "home folder": rb"/(?:Users|home)/(?!runner|app\b)[a-z][\w.-]+/",
           "assigned key": rb"(?m)^\s*(?:export )?[A-Z_]*(?:API_KEY|SECRET|PASSWORD|TOKEN)=[^\s$<{\"']{6,}|(?i:(?:api[_-]?key|secret|password|token)[\"']?\s*[:=]\s*[\"']?(?=[\w+/.-]*\d)[\w+/.-]{12,})",
           "bearer token": rb"(?i)\bbearer\s+(?=[\w.-]*\d)[\w.-]{16,}", "password in a URL": rb"://[^/\s:@\"'{}]+:[^/\s@\"'{}]{4,}@"}
MAX_BYTES = 4_000_000


def is_public(f: str) -> bool:
    return (f in PUBLIC_FILES or f.startswith(PUBLIC_DIRS)) and not WITHHELD.match(f)


def local_values() -> list[bytes]:
    """Values that must never appear, read from this machine. They are compared, never printed."""
    out = []
    if (env := ROOT / ".env").exists():
        out += [v.strip().strip("'\"") for line in env.read_text().splitlines() if not line.startswith("#") for _, _, v in [line.partition("=")]]
    for k in ("user.email", "user.name"):
        out.append(subprocess.run(["git", "config", k], cwd=ROOT, capture_output=True, text=True, check=False).stdout.strip())
    return [v.encode() for v in out if len(v) >= 6]


def scan(root: Path, shared: bool = False) -> list[str]:
    """`shared` permits the named models, charts and simulation files of the public copy."""
    bad, private = [], local_values()
    for f in sorted(p for p in root.rglob("*") if p.is_file() or p.is_symlink()):
        rel = f.relative_to(root).as_posix()
        if f.is_symlink():
            bad.append(f"{rel}: symbolic link")
            continue
        if KEY_FILES.match(f.name):
            bad.append(f"{rel}: key file")
        elif f.suffix.lower() not in TEXT and f.name not in PUBLIC_FILES and not (shared and BINARY.match(rel)):
            bad.append(f"{rel}: data, model, image or unknown file type")
        if shared and not is_public(rel):
            bad.append(f"{rel}: not on the public list")
        if f.stat().st_size > MAX_BYTES:
            bad.append(f"{rel}: larger than {MAX_BYTES:,} bytes")
        b = f.read_bytes()
        bad += [f"{rel}: {name}" for name, rx in SECRETS.items() if re.search(rx, b)]
        if any(v in b for v in private):
            bad.append(f"{rel}: a private value from this machine")
    return bad


def docker_context(tree: Path, out: Path) -> None:
    """BuildKit applies .dockerignore and writes back what it received: the exact build context, with no image created."""
    with tempfile.TemporaryDirectory() as td:
        df = Path(td) / "Dockerfile"
        df.write_text("FROM scratch\nCOPY . /\n")
        subprocess.run(["docker", "build", "--quiet", "--no-cache", "--output", f"type=local,dest={out}", "-f", str(df), str(tree)], check=True, stdout=subprocess.DEVNULL)


def public(out: Path) -> None:
    import onnx  # only needed here

    from marketshift.export.onnx_export import strip_debug

    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"refusing: {out} is not empty")
    if ROOT == out or ROOT in out.parents:
        raise SystemExit("refusing: choose a folder outside this repository")
    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, check=True).stdout
    if git("status", "--porcelain").strip():
        raise SystemExit("refusing: commit or remove local changes first, so that the copy matches a commit")
    for f in git("ls-files", "-z").decode().split("\0"):
        if f and is_public(f):
            (out / f).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / f, out / f, follow_symlinks=False)
    for f in MODELS:
        if not (ROOT / f).exists():
            raise SystemExit(f"refusing: {f} is missing; run `make export-onnx`")
        (out / f).parent.mkdir(parents=True, exist_ok=True)
        m = onnx.load(str(ROOT / f))
        strip_debug(m)
        onnx.save(m, str(out / f))
    ignore = out / ".gitignore"  # the shared models must not be ignored in the published repository
    ignore.write_text(ignore.read_text().replace("artifacts/onnx/\n", ""))


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = a.add_subparsers(dest="cmd", required=True)
    s.add_parser("docker").add_argument("--tree", type=Path, default=ROOT)
    s.add_parser("public").add_argument("--out", type=Path, required=True)
    s.add_parser("scan").add_argument("path", type=Path)
    o = a.parse_args()
    if o.cmd == "docker":
        with tempfile.TemporaryDirectory() as td:
            docker_context(o.tree, Path(td))
            n, bad = sum(p.is_file() for p in Path(td).rglob("*")), scan(Path(td))
            print("top level:", *sorted(p.name for p in Path(td).iterdir()))
    else:
        if o.cmd == "public":
            public(o.out.resolve())
        root = (o.out if o.cmd == "public" else o.path).resolve()
        n, bad = sum(p.is_file() for p in root.rglob("*")), scan(root, shared=o.cmd == "public")
    print(f"{n} files checked, {len(bad)} problems", *bad, sep="\n  ")
    sys.exit(bool(bad))
