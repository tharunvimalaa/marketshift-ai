"""Neural models: optional bounded search on validation, then multi-seed training. Never loads test data."""
import argparse
import json

import numpy as np
import optuna

from marketshift.config import ART, ROOT, load_config
from marketshift.datasets.panel import load_panel
from marketshift.evaluation.metrics import summarize
from marketshift.registry import record
from marketshift.training.trainer import pick_device, predict, save_checkpoint, train

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--profile", default="local")
p.add_argument("--dataset", default="hf", choices=["hf", "hourly"])
p.add_argument("--arch", nargs="+", default=["tcn", "transformer", "lstm"])
p.add_argument("--seeds", type=int, default=3)
p.add_argument("--trials", type=int, default=0, help="validation search trials per architecture")
p.add_argument("--tune-stride", type=int, default=4)
p.add_argument("--epochs", type=int, default=12)
p.add_argument("--drop-group", nargs="*", default=[], help="feature-name prefixes to blank out (ablation)")
p.add_argument("--tag", default="")
a = p.parse_args()
cfg = load_config(a.profile)
tr, va = load_panel(cfg, a.dataset, "train"), load_panel(cfg, a.dataset, "val")
if a.drop_group:
    ix = [i for i, f in enumerate(tr.features) if f.startswith(tuple(a.drop_group))]
    print("ablating", [tr.features[i] for i in ix])
    for s in tr.sessions + va.sessions:
        s.X[:, ix] = np.nan  # missing maps to the training mean inside the model
dev = pick_device()
print(f"train {len(tr)} val {len(va)} on {dev}", flush=True)


def space(t: optuna.Trial, arch: str) -> tuple[dict, dict]:
    tcfg = {"lr": t.suggest_float("lr", 2e-4, 3e-3, log=True), "weight_decay": t.suggest_float("weight_decay", 1e-3, 0.1, log=True),
            "loss": t.suggest_categorical("loss", ["log", "ratio"]), "batch": t.suggest_categorical("batch", [512, 1024])}
    hp = {"dropout": t.suggest_float("dropout", 0.0, 0.3)}
    if arch == "transformer":
        hp |= {"width": t.suggest_categorical("width", [64, 96, 128]), "layers": t.suggest_int("layers", 2, 4)}
    elif arch == "tcn":
        hp |= {"width": t.suggest_categorical("width", [32, 64, 96]), "kernel": t.suggest_categorical("kernel", [3, 5])}
    else:
        hp |= {"width": t.suggest_categorical("width", [64, 96])}
    return hp, tcfg


for arch in a.arch:
    hp, tc, trials = {}, {}, []
    tune_file = ART / f"tuning_{a.dataset}_{arch}.json"
    if a.trials:
        k = a.tune_stride if a.dataset == "hf" else 1
        sub = tr.subset(np.arange(0, len(tr), k))

        def objective(t: optuna.Trial) -> float:
            h, c = space(t, arch)
            return train(sub, va, arch, h, c | {"epochs": 6, "patience": 2}, cfg["seed"], dev, verbose=False)[1]["best_val_pinball"]

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        st = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=cfg["seed"], n_startup_trials=5))
        st.optimize(objective, a.trials, callbacks=[lambda s, t: print(f"  {arch} trial {t.number} {t.value:.5f} {t.params}", flush=True)])
        trials = [{"number": t.number, "value": t.value, "params": t.params} for t in st.trials]
        tune_file.write_text(json.dumps(trials, indent=1))
    elif tune_file.exists():
        trials = json.loads(tune_file.read_text())
    if trials:
        best = dict(min(trials, key=lambda t: t["value"])["params"])
        tc = {k: best.pop(k) for k in ("lr", "weight_decay", "loss", "batch")}
        hp = best
    for seed in range(a.seeds):
        m, info = train(tr, va, arch, hp, tc | {"epochs": a.epochs}, seed, dev)
        name = f"{arch}{a.tag}-s{seed}"
        ck = ART / "checkpoints" / a.dataset / f"{name}.pt"
        save_checkpoint(ck, m, tr, info)
        s = summarize(va.y, predict(m, va, dev), va.asset, va.targets)
        record(f"{a.dataset}-{name}", "ablation" if a.tag else "neural",
               {"dataset": a.dataset, "model": name, "family": arch + a.tag, "horizon": tr.horizon, "context": tr.context, "n_train": len(tr),
                "n_val": len(va), "val": s, "checkpoint": str(ck.relative_to(ROOT)), "tuning": trials, "dropped_groups": a.drop_group, **info},
               {"profile": a.profile, a.dataset: cfg[a.dataset], "arch": arch, "hp": hp, "train": tc, "seed": seed})
        print(f"{name:20s} val pinball {s['pinball']:.5f} mae {s['mae']:.5f} corr {s['corr']:.3f} cov {s['coverage']:.3f} "
              f"params {info['params']} {info['train_seconds']:.0f}s", flush=True)
