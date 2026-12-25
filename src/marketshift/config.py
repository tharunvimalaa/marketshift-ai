"""Configuration loading and hashing."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
# Real and synthetic runs write to different trees so that their results can never be mixed.
ART = ROOT / os.environ.get("MARKETSHIFT_ARTIFACTS", "artifacts")


def load_config(profile: str = "local") -> dict[str, Any]:
    path = Path(profile) if profile.endswith(".yaml") else ROOT / "configs" / f"{profile}.yaml"
    return yaml.safe_load(path.read_text())


def config_hash(cfg: Any) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:12]
