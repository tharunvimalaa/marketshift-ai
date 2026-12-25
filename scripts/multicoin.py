"""Does training on more coins help on coins never seen in training? Declared in docs/experimental_protocol.md, deviation 6.

Two extra LSTMs with the tuned settings of the deployed family: `multi` adds six coins (1-6 November 2026) to the original BTC/ETH training
days; `recent` adds BTC/ETH from the same November days instead, so that newer data and more coins can be told apart.
"""
import argparse
import copy
import json
import pickle

import numpy as np

from marketshift.calibration.conformal import run_online, scores, seeds
from marketshift.config import ART, load_config
from marketshift.datasets.panel import Panel, load_panel
from marketshift.evaluation.metrics import block_bootstrap, pinball
from marketshift.registry import clean, record

NEW = ["ADA-USD", "AVAX-USD", "DOT-USD", "HBAR-USD", "LTC-USD", "SUI-USD"]
HELD = ["SOL-USD", "BCH-USD", "LINK-USD", "XLM-USD"]  # SOL was always reserved; the others are every third name alphabetically
MAJORS = ["BTC-USD", "ETH-USD"]
TRAIN, VAL, TEST = ([f"2026-11-{d:02d}" for d in r] for r in (range(1, 7), [7], range(8, 11)))
DEC = [f"2026-12-{d}" for d in (13, 14, 15, 16, 17, 18, 20, 21, 22, 23)]
SEEDS, PRIMARY = 3, [0, 1, 2, 3]  # target columns: 10k and 100k, both sides

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--stage", choices=["train", "score"], required=True)
a = p.parse_args()
cfg = load_config("local")
CK, H = ART / "checkpoints/hf", cfg["hf"]["horizon_s"] * 1_000_000


def panel(assets: list[str], days: list[str]) -> Panel:
    c = copy.deepcopy(cfg)
    c["hf"] |= {"assets": assets, "splits": {"x": days}}
    out = load_panel(c, "hf", "x")
    assert len(out.sessions) == len(assets) * len(days), "missing sessions"
    return out


def join(x: Panel, y: Panel) -> Panel:
    assert (x.features, x.targets, x.context, x.horizon) == (y.features, y.targets, y.context, y.horizon)
    return Panel(x.split, x.features, x.targets, x.context, x.horizon, x.sessions + y.sessions, np.concatenate([x.y, y.y]),
                 np.concatenate([x.sid, y.sid + len(x.sessions)]), np.concatenate([x.row, y.row]))


def train_stage() -> None:
    from marketshift.training.trainer import pick_device, relative_cell_score, save_checkpoint, train

    best = dict(min(json.loads((ART / "tuning_hf_lstm.json").read_text()), key=lambda t: t["value"])["params"])
    tc = {k: best.pop(k) for k in ("lr", "weight_decay", "loss", "batch")} | {"epochs": 12}
    tr0, va0, dev = load_panel(cfg, "hf", "train"), load_panel(cfg, "hf", "val"), pick_device()
    for name, assets in (("multi", NEW), ("recent", MAJORS)):
        tr, va = join(tr0, panel(assets, TRAIN)), join(va0, panel(assets, VAL))
        print(name, "train", len(tr), "val", len(va), flush=True)
        for s in range(SEEDS):
            m, info = train(tr, va, "lstm", best, tc, s, dev, score=relative_cell_score)
            save_checkpoint(CK / f"lstm-{name}-s{s}.pt", m, tr, info)
            record(f"hf-lstm-{name}-s{s}", "multicoin", {"dataset": "hf", "model": f"lstm-{name}-s{s}", "n_train": len(tr), "n_val": len(va), **info},
                   {"assets": assets, "train": TRAIN, "val": VAL, "hp": best, "tc": tc, "seed": s})


def score_stage() -> None:
    from marketshift.training.trainer import load_checkpoint, pick_device, predict

    dev = pick_device()
    fam = {"base": [f"lstm-s{s}" for s in range(SEEDS)], **{n: [f"lstm-{n}-s{s}" for s in range(SEEDS)] for n in ("multi", "recent")}}
    nets = {n: load_checkpoint(CK / f"{n}.pt")[0].to(dev) for v in fam.values() for n in v}  # all must exist before anything is scored
    base = pickle.loads((CK / "decayed_mean.pkl").read_bytes())
    names = ["decayed_mean", *nets]
    run = lambda n, x: (base.predict(x) if n == "decayed_mean" else predict(nets[n], x, dev)).astype(np.float64)
    keys = lambda x: np.array([s.key for s in x.sessions])[x.sid]
    ca = load_panel(cfg, "hf", "calib")
    init = {n: seeds(scores(ca.y, run(n, ca)), keys(ca), ca.ts) for n in names}
    out: dict = {"primary_targets": [ca.targets[j] for j in PRIMARY], "heldout": HELD, "trained": NEW, "sets": {}}
    sets = {"heldout_november": (HELD, TEST), "heldout_december_other_feed": (["SOL-USD", "XRP-USD", "DOGE-USD"], DEC), "majors_november": (MAJORS, TEST),
            "trained_coins_november": (NEW, TEST)}
    for sname, (assets, days) in sets.items():
        x = panel(assets, days)
        asset, y, block, k = x.asset, x.y, x.ts // 3_600_000_000, keys(x)
        raw = {n: run(n, x) for n in names}
        res: dict = {"n": len(x), "days": days, "assets": assets}
        for kind in ("aci", "raw", "median"):
            if kind == "median":
                loss = {n: np.abs(y - q[..., 1]) for n, q in raw.items()}
            else:
                loss = {n: pinball(y, run_online("aci", y, q, x.ts, k, H, init[n])[0] if kind == "aci" else q) for n, q in raw.items()}
            L = {"decayed_mean": loss["decayed_mean"], **{f: np.mean([loss[n] for n in v], 0) for f, v in fam.items()}}
            scale = np.empty_like(y)
            for c in assets:  # every coin x size x side cell counts equally, relative to the baseline's loss in that cell
                scale[asset == c] = np.nanmean(L["decayed_mean"][asset == c], 0)
            Z = {n: v / scale for n, v in L.items()}
            pairs = (("multi", "base"), ("multi", "decayed_mean"), ("multi", "recent"), ("recent", "base"), ("base", "decayed_mean"))
            res[kind] = {f"{u} vs {v}": block_bootstrap(Z[u][:, PRIMARY], Z[v][:, PRIMARY], asset, block) for u, v in pairs}
            res[kind]["by_coin"] = {c: {f"{u} vs {v}": float(np.nanmean(Z[u][asset == c][:, PRIMARY], 0).mean() / np.nanmean(Z[v][asset == c][:, PRIMARY], 0).mean() - 1)
                                        for u, v in pairs[:3]} for c in assets}
            dates = np.array([s.date for s in x.sessions])[x.sid]
            res[kind]["by_day"] = {d: float(np.nanmean(Z["multi"][dates == d][:, PRIMARY]) / np.nanmean(Z["base"][dates == d][:, PRIMARY]) - 1) for d in days}
            res[kind]["500k"] = {f"{u} vs {v}": block_bootstrap(Z[u][:, [4, 5]], Z[v][:, [4, 5]], asset, block) for u, v in pairs[:2]}
        out["sets"][sname] = res
        print(f"\n== {sname}: {len(x)} decisions")
        for kind in ("aci", "raw", "median"):
            print(kind, {n: f"{100 * c['rel']:+.1f} [{100 * c['rel_lo']:+.1f}, {100 * c['rel_hi']:+.1f}]" for n, c in res[kind].items() if "vs" in n})
        print("by coin, aci", {c: {n: round(100 * v, 1) for n, v in r.items()} for c, r in res["aci"]["by_coin"].items()}, "by day multi vs base",
              {d: round(100 * v, 1) for d, v in res["aci"]["by_day"].items()}, flush=True)
    (ART / "metrics/hf_multicoin.json").write_text(json.dumps(clean(out), indent=1))


train_stage() if a.stage == "train" else score_stage()
