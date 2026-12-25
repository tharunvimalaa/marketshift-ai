"""Local, append-only experiment registry: one JSON file per run under artifacts/experiments."""
from __future__ import annotations

import datetime as dt
import importlib.metadata as im
import json
import platform
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from marketshift.config import ART, ROOT, config_hash

DIR = ART / "experiments"


def _git() -> str:
    try:
        rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "src", "cpp", "scripts", "configs"], cwd=ROOT,
                               capture_output=True, text=True, check=True).stdout.strip()
        return rev + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def clean(x: Any) -> Any:
    """JSON-safe copy: numpy scalars/arrays become Python values and non-finite floats become null."""
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, np.ndarray):
        return clean(x.tolist())
    if isinstance(x, (np.integer, np.bool_)):
        return x.item()
    if isinstance(x, (float, np.floating)):
        return float(x) if np.isfinite(x) else None
    return str(x) if isinstance(x, (Path, dt.date)) else x


def manifest_hash() -> str:
    files = sorted((ROOT / "data" / "manifests").glob("*.json"))
    return config_hash([json.loads(f.read_text())["sha256"] for f in files])


def record(exp_id: str, kind: str, payload: dict[str, Any], config: Any, *, synthetic: bool = False) -> Path:
    DIR.mkdir(parents=True, exist_ok=True)
    doc = {"id": exp_id, "kind": kind, "synthetic": synthetic or (DIR.parent / "SYNTHETIC").exists(), "created": dt.datetime.now(dt.UTC).isoformat(),
           "code": _git(), "config_hash": config_hash(config), "config": config, "data_manifest_hash": manifest_hash(),
           "hardware": f"{platform.machine()} {platform.system()} {platform.release()}",
           "versions": {p: im.version(p) for p in ("torch", "lightgbm", "scikit-learn", "numpy", "polars", "onnxruntime")},
           **payload}
    path = DIR / f"{exp_id}.json"
    path.write_text(json.dumps(clean(doc), indent=1))
    return path


def load(exp_id: str) -> dict[str, Any]:
    return json.loads((DIR / f"{exp_id}.json").read_text())
