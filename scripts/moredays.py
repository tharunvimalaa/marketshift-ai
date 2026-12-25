"""Do many consecutive training days help? Declared in docs/experimental_protocol.md, deviation 8. All data from one recorder.

`dense`: the tuned LSTM on every training day; `sparse`: the same on 12 evenly spaced days; `xv`: `dense` plus the Binance inputs of
scripts/crossvenue.py. The baseline is a decayed mean refitted on the dense days.
"""
import argparse
import copy
import datetime as dt
import json
import pickle

import numpy as np

from marketshift.calibration.conformal import run_online, scores, seeds
from marketshift.config import ART, ROOT, load_config
from marketshift.datasets import crossvenue as cv
from marketshift.datasets.panel import Panel, load_panel
from marketshift.evaluation.metrics import block_bootstrap, pinball
from marketshift.registry import clean, record

cfg = load_config("majors2026")
DAYS = sorted(map(str, cfg["lobstream"]["days"]))
SPLIT = {"train": [d for d in DAYS if d <= "2026-10-18"], "val": [d for d in DAYS if "2026-10-19" <= d <= "2026-10-24"],
         "calib": [d for d in DAYS if "2026-10-25" <= d <= "2026-10-30"], "test": [d for d in DAYS if d >= "2026-12-01"]}
SPLIT["sparse"] = [SPLIT["train"][i] for i in np.linspace(0, len(SPLIT["train"]) - 1, 12).round().astype(int)]
CK, SEEDS = ART / "checkpoints/lobstream", {"dense": 5, "xv": 5, "sparse": 3}
DAY_US, H = 86_400_000_000, cfg["hf"]["horizon_s"] * 1_000_000


def panel(split: str) -> Panel:
    c = copy.deepcopy(cfg)
    c["hf"]["splits"] = {split: SPLIT[split]}
    p = load_panel(c, "hf", split, root_name="lobstream")
    assert len(p.sessions) == 2 * len(SPLIT[split]), "missing sessions"
    return p


def binance(p: Panel) -> Panel:
    return cv.extend(p, ROOT / cfg["paths"]["features"] / "binance", cfg["binance"]["symbols"])


def train_stage() -> None:
    from marketshift.models.baselines import DecayedMean
    from marketshift.training.trainer import cell_score, pick_device, save_checkpoint, train

    CK.mkdir(parents=True, exist_ok=True)
    tr, va, dev = {"dense": panel("train"), "sparse": panel("sparse")}, panel("val"), pick_device()
    tr["xv"], va_xv = binance(tr["dense"]), binance(va)
    fits = {}
    for hl in (7, 15, 30, 60, 120, 240, 480):
        for add in (False, True):
            m = DecayedMean(hl)
            m.additive = add
            fits[hl, add] = (cell_score(va, m.fit(tr["dense"]).predict(va)), m)
    hl, add = min(fits, key=lambda k: fits[k][0])
    (CK / "decayed_mean.pkl").write_bytes(pickle.dumps(fits[hl, add][1]))
    record("lobstream-decayed_mean", "moredays", {"dataset": "lobstream", "model": "decayed_mean", "halflife": hl, "additive": add, "best_val_pinball": fits[hl, add][0]}, {"split": SPLIT})
    print(f"decayed mean: half-life {hl}, additive {add}, val {fits[hl, add][0]:.5f}", flush=True)
    best = dict(min(json.loads((ART / "tuning_hf_lstm.json").read_text()), key=lambda t: t["value"])["params"])
    tc = {k: best.pop(k) for k in ("lr", "weight_decay", "loss", "batch")} | {"epochs": 12, "epoch_samples": 300_000}
    for s in range(max(SEEDS.values())):
        for name in [n for n in SEEDS if s < SEEDS[n]]:
            t = tr[name]
            m, info = train(t, va_xv if name == "xv" else va, "lstm", best, tc, s, dev)
            save_checkpoint(CK / f"lstm-{name}-s{s}.pt", m, t, info)
            record(f"lobstream-lstm-{name}-s{s}", "moredays", {"dataset": "lobstream", "model": f"lstm-{name}-s{s}", "n_train": len(t), "n_val": len(va), **info},
                   {"split": SPLIT, "hp": best, "tc": tc, "seed": s})


def score_stage() -> None:
    from marketshift.training.trainer import load_checkpoint, pick_device, predict

    dev = pick_device()
    fam = {n: [f"lstm-{n}-s{s}" for s in range(k)] for n, k in SEEDS.items()}
    nets = {n: load_checkpoint(CK / f"{n}.pt")[0].to(dev) for v in fam.values() for n in v}  # all must exist before anything is scored
    fam["deployed"] = ["deployed"]
    nets["deployed"] = load_checkpoint(ART / "checkpoints/hf/lstm-s1.pt")[0].to(dev)
    base = pickle.loads((CK / "decayed_mean.pkl").read_bytes())
    ca, te = panel("calib"), panel("test")
    wide = {id(x): binance(x) for x in (ca, te)}

    def run(n: str, x: Panel) -> np.ndarray:
        return (base.predict(x) if n == "decayed_mean" else predict(nets[n], wide[id(x)] if "-xv-" in n else x, dev)).astype(np.float64)

    def keys(x: Panel) -> np.ndarray:
        return np.array([s.key for s in x.sessions])[x.sid]

    init = {n: seeds(scores(ca.y, run(n, ca)), keys(ca), ca.ts) for n in ("decayed_mean", *nets)}
    raw = {n: run(n, te) for n in init}
    day, k, y = te.ts // DAY_US, keys(te), te.y
    pairs = (("dense", "decayed_mean"), ("xv", "dense"), ("dense", "sparse"), ("xv", "decayed_mean"), ("sparse", "decayed_mean"), ("deployed", "decayed_mean"), ("dense", "deployed"))
    out: dict = {"split": SPLIT, "n_test": len(te)}
    for kind in ("aci", "raw", "median"):
        if kind == "median":
            loss = {n: np.abs(y - q[..., 1]) for n, q in raw.items()}
        else:
            q2 = {n: run_online("aci", y, q, te.ts, k, H, init[n])[0] if kind == "aci" else q for n, q in raw.items()}
            loss = {n: pinball(y, q) for n, q in q2.items()}
        L = {"decayed_mean": loss["decayed_mean"], **{f: np.mean([loss[n] for n in v], 0) for f, v in fam.items()}}
        out[kind] = {f"{u} vs {v}": block_bootstrap(L[u], L[v], te.asset, day) for u, v in pairs}
        if kind == "aci":
            out["coverage"] = {n: float(((y >= q[..., 0]) & (y <= q[..., 2]))[np.isfinite(y)].mean()) for n, q in q2.items()}
        for part, m in {**{c: te.asset == c for c in np.unique(te.asset)}, **{str(dt.date(1970, 1, 1) + dt.timedelta(int(d))): day == d for d in np.unique(day)}}.items():
            out[kind].setdefault("parts", {})[part] = {f"{u} vs {v}": float(np.nanmean(L[u][m]) / np.nanmean(L[v][m]) - 1) for u, v in pairs[:4]}
        print(kind, {n: f"{100 * v['rel']:+.2f} [{100 * v['rel_lo']:+.2f}, {100 * v['rel_hi']:+.2f}]" for n, v in out[kind].items() if " vs " in n}, flush=True)
        out[kind]["xv_vs_dense_by_seed"] = [float(block_bootstrap(loss[f"lstm-xv-s{s}"], loss[f"lstm-dense-s{s}"], te.asset, day, reps=1)["rel"]) for s in range(5)]
        print("  xv vs dense by seed", [round(100 * v, 2) for v in out[kind]["xv_vs_dense_by_seed"]])
    print("aci by part, dense vs decayed_mean", {p: round(100 * v["dense vs decayed_mean"], 1) for p, v in out["aci"]["parts"].items()}, "coverage", out["coverage"])
    (ART / "metrics/lobstream_moredays.json").write_text(json.dumps(clean(out), indent=1))


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--stage", choices=["train", "score"], required=True)
    {"train": train_stage, "score": score_stage}[a.parse_args().stage]()
