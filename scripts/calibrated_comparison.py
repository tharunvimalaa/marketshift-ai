"""Post hoc: how much of the learned model's advantage survives when the baseline gets the same online calibration?

The main comparison scores raw quantiles, as declared in the protocol. A baseline with stale intervals loses there for a reason that
online calibration can fix, so this script recomputes the paired comparison with ACI applied to both sides, and for the median alone.
"""
import argparse
import json

import numpy as np

from marketshift.calibration.conformal import run_online, scores, seeds
from marketshift.config import ART, load_config
from marketshift.evaluation.metrics import block_bootstrap, pinball
from marketshift.registry import clean

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--profile", default="local")
p.add_argument("--dataset", default="hf", choices=["hf", "hourly"])
a = p.parse_args()
cfg, D = load_config(a.profile), a.dataset
sel = json.loads((ART / f"selection_{D}.json").read_text())
P = ART / "predictions" / D
H = cfg["hf"]["horizon_s"] * 1_000_000 if D == "hf" else 3_600_000_000
base = "decayed_mean"


def truth(s: str) -> dict[str, np.ndarray]:
    with np.load(P / s / "_truth.npz") as z:
        return {k: z[k] for k in z.files}


def pred(s: str, m: str) -> np.ndarray:
    return np.load(P / s / f"{m}.npy").astype(np.float64)


tc = truth("calib")
models = [m for m in dict.fromkeys([sel["deployed"], "lightgbm", base]) if (P / "calib" / f"{m}.npy").exists()]
init = {m: seeds(scores(tc["y"], pred("calib", m)), tc["key"], tc["ts"]) for m in models}
out: dict = {"dataset": D, "baseline": base, "status": "post hoc", "splits": {}}
for s in ("test", "forward", "reserved_test", "reserved_forward"):
    if not (P / s).exists():
        continue
    t = truth(s)
    block = t["ts"] // (3_600_000_000 if D == "hf" else 86_400_000_000)
    raw = {m: pred(s, m) for m in models}
    cal = {m: run_online("aci", t["y"], q, t["ts"], t["key"], H, init[m])[0] for m, q in raw.items()}
    r = {}
    for m in models:
        if m == base:
            continue
        r[m] = {}
        for kind, q in (("raw", raw), ("aci", cal)):
            r[m][kind] = block_bootstrap(pinball(t["y"], q[m]), pinball(t["y"], q[base]), t["asset"], block)
        r[m]["median"] = block_bootstrap(np.abs(t["y"] - raw[m][..., 1]), np.abs(t["y"] - raw[base][..., 1]), t["asset"], block)
        print(s, m, {k: f"{100 * v['rel']:+.1f}% [{100 * v['rel_lo']:+.1f}, {100 * v['rel_hi']:+.1f}]" for k, v in r[m].items()})
    ok = np.isfinite(t["y"])
    cov = {m: float(((t["y"] >= cal[m][..., 0]) & (t["y"] <= cal[m][..., 2]))[ok].mean()) for m in models}
    print("  ACI coverage", {k: round(v, 3) for k, v in cov.items()})
    out["splits"][s] = {"comparisons": r, "aci_coverage": cov}
(ART / f"metrics/{D}_calibrated_comparison.json").write_text(json.dumps(clean(out), indent=1))
