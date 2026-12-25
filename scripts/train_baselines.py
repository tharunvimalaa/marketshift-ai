"""Statistical baselines and LightGBM. Hyperparameters are chosen on validation; test data is never loaded here."""
import argparse
import json
import pickle
import time

import numpy as np
import optuna

from marketshift.config import ART, load_config
from marketshift.datasets.panel import load_panel
from marketshift.evaluation.metrics import summarize
from marketshift.models.baselines import (
    EMA,
    DecayedMean,
    LGBMQuantile,
    Linear,
    Persistence,
    RollingMean,
    RollingMedian,
    Seasonal,
    har,
)
from marketshift.registry import record

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--profile", default="local")
p.add_argument("--dataset", default="hf", choices=["hf", "hourly"])
p.add_argument("--trials", type=int, default=12)
p.add_argument("--tune-stride", type=int, default=6, help="use every k-th training decision while tuning LightGBM")
p.add_argument("--only", nargs="+", help="train just these models")
a = p.parse_args()
cfg = load_config(a.profile)
tr, va = load_panel(cfg, a.dataset, "train"), load_panel(cfg, a.dataset, "val")
print(f"train {len(tr)} val {len(va)} decisions, {len(tr.features)} features")
out = ART / "checkpoints" / a.dataset
out.mkdir(parents=True, exist_ok=True)


def score(m) -> dict:
    return summarize(va.y, m.predict(va), va.asset, va.targets)


def save(m, name: str, info: dict) -> float:
    s = score(m)
    (out / f"{name}.pkl").write_bytes(pickle.dumps(m))  # local artifacts produced and consumed by this repo only
    record(f"{a.dataset}-{name}", "baseline", {"dataset": a.dataset, "model": name, "horizon": tr.horizon, "context": tr.context,
           "n_train": len(tr), "n_val": len(va), "val": s, **info}, {"profile": a.profile, a.dataset: cfg[a.dataset], "model": name})
    print(f"{name:16s} val pinball {s['pinball']:.5f} mae {s['mae']:.5f} corr {s['corr']:.3f} cov {s['coverage']:.3f}", flush=True)
    return s["pinball"]


def timed(m):
    t = time.time()
    return m.fit(tr), {"train_seconds": time.time() - t}


ALPHAS = [1e-4, 1e-2, 1.0, 1e2, 1e4]
for name, grid, make in (
    ("persistence", [0], lambda _: Persistence()),
    ("rolling_mean", [0], lambda _: RollingMean()),
    ("rolling_median", [0], lambda _: RollingMedian()),
    ("seasonal_median", [0], lambda _: Seasonal()),
    ("ema", [2, 5, 10, 20, 40], EMA),
    ("decayed_mean", [7, 15, 30, 60, 120, 240, 480] if a.dataset == "hf" else [0.5, 1, 1.5, 2, 3, 4, 6, 12, 24, 60], DecayedMean),
    ("har", ALPHAS, lambda x: har(tr.targets, x)),
    ("ridge", ALPHAS, lambda x: Linear("ridge", x)),
):
    if a.only and name not in a.only:
        continue
    scores = {}
    for g in grid:
        for additive in (False, True):
            m = make(g)
            m.additive = additive
            scores[(g, additive)] = score(m.fit(tr))["pinball"]
    best = min(scores, key=scores.get)
    if len(grid) > 1 and best[0] in (grid[0], grid[-1]):
        print(f"note: {name} chose the edge of its grid ({best[0]})")
    m = make(best[0])
    m.additive = best[1]
    m, i = timed(m)
    save(m, name, i | {"tuning": {f"{g}|{'additive' if x else 'multiplicative'}": v for (g, x), v in scores.items()},
                       "chosen": {"value": best[0], "offsets": "additive" if best[1] else "multiplicative"}})
if a.only and "lightgbm" not in a.only:
    raise SystemExit(0)

optuna.logging.set_verbosity(optuna.logging.WARNING)
sub = tr.subset(np.arange(0, len(tr), a.tune_stride)) if a.dataset == "hf" else tr


def params(t: optuna.Trial) -> dict:
    return {"learning_rate": t.suggest_float("learning_rate", 0.02, 0.15, log=True), "num_leaves": t.suggest_int("num_leaves", 7, 127, log=True),
            "min_data_in_leaf": t.suggest_int("min_data_in_leaf", 50, 2000, log=True), "feature_fraction": t.suggest_float("feature_fraction", 0.2, 0.9),
            "bagging_fraction": t.suggest_float("bagging_fraction", 0.4, 1.0), "bagging_freq": 1,
            "lambda_l2": t.suggest_float("lambda_l2", 1e-2, 100, log=True)}


t0 = time.time()
study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=cfg["seed"]))
study.optimize(lambda t: score(LGBMQuantile(params(t)).fit(sub, va, 600, 30))["pinball"], a.trials,
               callbacks=[lambda s, t: print(f"  lgbm trial {t.number} {t.value:.5f}", flush=True)])
trials = [{"number": t.number, "value": t.value, "params": t.params} for t in study.trials]
(ART / f"tuning_{a.dataset}_lightgbm.json").write_text(json.dumps(trials, indent=1))
t1 = time.time()
m = LGBMQuantile({**study.best_params, "bagging_freq": 1}, cfg["seed"]).fit(tr, va)
gain = np.sum([b.feature_importance("gain") / max(b.feature_importance("gain").sum(), 1e-9) for b in m.boosters.values()], 0)
top = sorted(zip(m.columns, gain / gain.sum(), strict=True), key=lambda x: -x[1])[:25]
save(m, "lightgbm", {"train_seconds": time.time() - t1, "tuning_seconds": t1 - t0, "tuning": trials, "chosen": study.best_params,
                     "importance": [{"feature": f, "gain": float(g)} for f, g in top],
                     "params": int(sum(b.num_trees() for b in m.boosters.values()))})
