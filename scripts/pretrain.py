"""E04, E05, E07: pretraining objectives crossed with labelled-data fractions, against random initialisation."""
import argparse
import json

import numpy as np

from marketshift.config import ART, load_config
from marketshift.datasets.panel import load_panel
from marketshift.evaluation.metrics import summarize
from marketshift.pretraining.ssl import pretrain
from marketshift.registry import record
from marketshift.training.trainer import fit_normalizer, pick_device, predict, save_checkpoint, train

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--profile", default="local")
p.add_argument("--arch", default="transformer")
p.add_argument("--fractions", nargs="+", type=float, default=[0.01, 0.05, 0.1, 0.25, 0.5, 1.0])
p.add_argument("--seeds", type=int, default=2)
p.add_argument("--epochs", type=int, default=6)
p.add_argument("--epoch-samples", type=int, default=50_000)
p.add_argument("--val-stride", type=int, default=4)
p.add_argument("--frozen-fractions", nargs="+", type=float, default=[0.01, 0.1, 1.0])
a = p.parse_args()
cfg = load_config(a.profile)
tr, va, dev = load_panel(cfg, "hf", "train"), load_panel(cfg, "hf", "val"), pick_device()
f = ART / f"tuning_hf_{a.arch}.json"
best = dict(min(json.loads(f.read_text()), key=lambda t: t["value"])["params"]) if f.exists() else {}
tc = {k: best.pop(k) for k in ("lr", "weight_decay", "loss", "batch") if k in best}
norm = fit_normalizer(tr)
va = va.subset(np.arange(0, len(va), a.val_stride))  # the same validation decisions for every variant
# Labelled subsets are nested blocks of whole session-hours, so 1% of labels is not 1% of near-duplicate windows.
hour = tr.ts // 3_600_000_000
hours = np.random.default_rng(cfg["seed"]).permutation(np.unique(hour))
OBJ = {"none": (0.0, 0.0), "mask": (1.0, 0.0), "activity": (0.0, 1.0), "joint": (1.0, 1.0)}
rows, pre = [], {}
for obj, (wm, wa) in OBJ.items():
    for seed in range(a.seeds):
        state = None
        if obj != "none":
            state, info = pretrain(tr, va, a.arch, best, w_mask=wm, w_activity=wa, epochs=a.epochs, samples=2 * a.epoch_samples, seed=seed, device=dev)
            pre[f"{obj}-s{seed}"] = info
        for frac in a.fractions:
            sub = tr.subset(np.isin(hour, hours[: max(1, round(frac * len(hours)))]))
            for mode in (["finetune", "frozen"] if state is not None and frac in a.frozen_fractions else ["finetune"]):
                # At least ~60 optimiser steps per epoch so that small fractions are not simply undertrained.
                bs = min(tc.get("batch", 1024), max(64, len(sub) // 60))
                m, i = train(sub, va, a.arch, best, tc | {"epochs": a.epochs, "patience": 3, "batch": bs, "epoch_samples": a.epoch_samples}, seed, dev, state,
                             mode == "frozen", norm, verbose=False)
                s = summarize(va.y, predict(m, va, dev), va.asset, va.targets)
                name = f"{a.arch}-ssl_{obj}_{mode}_{frac:g}-s{seed}"
                if frac == 1.0:
                    save_checkpoint(ART / "checkpoints/hf" / f"{name}.pt", m, tr, i)
                rows.append({"objective": obj, "mode": mode, "fraction": frac, "n_labels": len(sub), "seed": seed, "model": name,
                             "val_pinball": s["pinball"], "val_mae": s["mae"], "seconds": i["train_seconds"]})
                print(f"{name:48s} n={len(sub)} val {s['pinball']:.5f}", flush=True)
record(f"hf-pretraining-{a.arch}", "pretraining", {"dataset": "hf", "rows": rows, "pretraining": pre, "arch": a.arch},
       {"hp": best, "train": tc, "fractions": a.fractions, **{k: v for k, v in vars(a).items() if k != "fractions"}})
