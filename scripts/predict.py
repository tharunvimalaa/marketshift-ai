"""Scores released models on calibration, test and forward data. Refuses to run before model selection is frozen."""
import argparse
import json
import pickle

import numpy as np

from marketshift.config import ART, load_config
from marketshift.datasets.panel import load_panel

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--profile", default="local")
p.add_argument("--dataset", default="hf", choices=["hf", "hourly"])
p.add_argument("--family", required=True, choices=["baseline", "neural"], help="separate processes: LightGBM and torch ship different OpenMP runtimes")
p.add_argument("--models", nargs="*", help="default: every selected model of the family; ablations are never scored on test")
p.add_argument("--out", default=".", help="subdirectory of the artifact tree for predictions; models and selection always come from the main tree")
a = p.parse_args()
if not (ART / f"selection_{a.dataset}.json").exists():
    raise SystemExit("run scripts/select_model.py first: test data is locked until selection is frozen")
cfg = load_config(a.profile)
parts = [(s, False) for s in ("val", "calib", "test", "forward") if s in cfg[a.dataset]["splits"]]
parts += [("test", True)] if a.dataset == "hourly" else [(s, True) for s in ("test", "forward") if s in cfg["hf"].get("reserved_splits", {})]
ck = ART / "checkpoints" / a.dataset
sel = json.loads((ART / f"selection_{a.dataset}.json").read_text())
neural = [m for v in sel["families"].values() for m in v]
names = a.models or (neural if a.family == "neural" else [m for m in [*sel["val"], *sel.get("post_hoc", [])] if m not in neural])
if a.family == "neural":
    from marketshift.training.trainer import load_checkpoint, pick_device
    from marketshift.training.trainer import predict as run

    dev = pick_device()
for split, res in parts:
    try:
        panel = load_panel(cfg, a.dataset, split, reserved=res)
    except FileNotFoundError as e:
        print(e)
        continue
    out = ART / a.out / "predictions" / a.dataset / (("reserved_" if res else "") + split)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "_truth.npz", y=panel.y, ts=panel.ts, asset=panel.asset, key=np.array([s.key for s in panel.sessions])[panel.sid],
                        date=np.array([s.date for s in panel.sessions])[panel.sid], cost_now=panel.cost_now)
    for n in names:
        if a.family == "baseline":
            q = pickle.loads((ck / f"{n}.pkl").read_bytes()).predict(panel)  # our own artifact, never third-party
        else:
            m, meta = load_checkpoint(ck / f"{n}.pt")
            assert meta["features"] == panel.features and meta["context"] == panel.context, "schema mismatch"
            q = run(m.to(dev), panel, dev)
        np.save(out / f"{n}.npy", q.astype(np.float32))
    print(split, "reserved" if res else "", len(panel), "decisions,", len(names), "models", flush=True)
