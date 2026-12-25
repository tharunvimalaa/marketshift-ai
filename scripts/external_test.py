"""Out-of-time test declared in docs/experimental_protocol.md, deviation 5. Models and calibration seeds are the frozen ones.

Primary: deployed model against decayed_mean, pinball loss, ACI applied to both, bootstrap over whole days.
"""
import argparse
import json

import numpy as np

from marketshift.calibration.conformal import run_online, scores, seeds
from marketshift.config import ART, load_config
from marketshift.evaluation.metrics import block_bootstrap, pinball, summarize
from marketshift.preprocessing.sessions import target_names
from marketshift.registry import clean, record

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--profile", default="nov2026")
p.add_argument("--out", default="nov2026", help="artifact subdirectory written by predict.py --out")
p.add_argument("--block-hours", type=int, default=24)
p.add_argument("--no-write", action="store_true")
a = p.parse_args()
cfg = load_config(a.profile)
sel = json.loads((ART / "selection_hf.json").read_text())
MAIN, P = ART / "predictions/hf", ART / a.out / "predictions/hf"
H, base = cfg["hf"]["horizon_s"] * 1_000_000, sel["best_statistical"]
models = [sel["deployed"], "lightgbm", base]
targets = target_names(cfg["hf"]["notionals"])


def truth(d) -> dict[str, np.ndarray]:
    with np.load(d / "_truth.npz") as z:
        return {k: z[k] for k in z.files}


def pred(d, m: str) -> np.ndarray:
    return np.load(d / f"{m}.npy").astype(np.float64)


tc = truth(MAIN / "calib")
init = {m: seeds(scores(tc["y"], pred(MAIN / "calib", m)), tc["key"], tc["ts"]) for m in models}
out: dict = {"profile": a.profile, "deployed": sel["deployed"], "baseline": base, "status": "declared before scoring (deviation 5)", "block_hours": a.block_hours, "splits": {}}
for s in ("test", "reserved_test"):
    t = truth(P / s)
    y, block, days = t["y"], t["ts"] // (a.block_hours * 3_600_000_000), np.unique(t["date"])
    raw = {m: pred(P / s, m) for m in models}
    kinds = {"raw": raw, "aci": {m: run_online("aci", y, q, t["ts"], t["key"], H, init[m])[0] for m, q in raw.items()}}
    r: dict = {"n": len(y), "days": days.tolist(), "models": {}, "comparisons": {}, "by_day": {}, "by_asset": {}, "by_size": {}}
    for kind, qs in kinds.items():
        r["models"][kind] = {m: {k: v for k, v in summarize(y, q, t["asset"], targets).items() if k != "cells"} for m, q in qs.items()}
        loss = {m: pinball(y, q) for m, q in qs.items()}
        for m, ref in ((models[0], base), ("lightgbm", base), (models[0], "lightgbm")):
            r["comparisons"].setdefault(f"{m} vs {ref}", {})[kind] = block_bootstrap(loss[m], loss[ref], t["asset"], block)
        r["by_day"][kind] = {str(d): {m: summarize(y[t["date"] == d], q[t["date"] == d], t["asset"][t["date"] == d], targets)["pinball"] for m, q in qs.items()} for d in days}
        for x in np.unique(t["asset"]):
            i = t["asset"] == x
            r["by_asset"].setdefault(str(x), {})[kind] = block_bootstrap(loss[models[0]][i], loss[base][i], t["asset"][i], block[i])
        for j, n in enumerate(targets):
            r["by_size"].setdefault(n, {})[kind] = block_bootstrap(loss[models[0]][:, [j]], loss[base][:, [j]], t["asset"], block)
    for m, ref in ((models[0], base), ("lightgbm", base), (models[0], "lightgbm")):
        r["comparisons"][f"{m} vs {ref}"]["median"] = block_bootstrap(np.abs(y - raw[m][..., 1]), np.abs(y - raw[ref][..., 1]), t["asset"], block)
    out["splits"][s] = r
    print(f"\n== {s}: {len(y)} decisions, {len(days)} days")
    for k, v in r["comparisons"].items():
        print(f"{k:28s}", {n: f"{100 * c['rel']:+.1f}% [{100 * c['rel_lo']:+.1f}, {100 * c['rel_hi']:+.1f}]" for n, c in v.items()})
    for kind in kinds:
        w = [d[models[0]] < d[base] for d in r["by_day"][kind].values()]
        print(f"{kind}: {models[0]} beats {base} on {sum(w)}/{len(w)} days; daily %", [round(100 * (d[models[0]] / d[base] - 1), 1) for d in r["by_day"][kind].values()])
        print("  coverage", {m: round(v["coverage"], 3) for m, v in r["models"][kind].items()}, "pinball", {m: round(v["pinball"], 4) for m, v in r["models"][kind].items()})
if not a.no_write:
    d = ART / a.out / "metrics"
    d.mkdir(parents=True, exist_ok=True)
    (d / "external_test.json").write_text(json.dumps(clean(out), indent=1))
    record(f"hf-external-{a.out}", "external_test", {"dataset": "hf", "metrics_file": f"artifacts/{a.out}/metrics/external_test.json", "deployed": sel["deployed"]},
           {"selection": sel["frozen_at"], "profile": a.profile, "block_hours": a.block_hours})
