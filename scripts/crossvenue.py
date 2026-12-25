"""Do Binance trades add anything to the Coinbase liquidity forecast? Declared in docs/experimental_protocol.md, deviation 7.

Stages: features (per-second Binance bins), train (`xv`: the tuned LSTM plus 24 Binance inputs; `ctl`: the same without them), score.
"""
import argparse
import copy
import json
import pickle
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from marketshift.calibration.conformal import run_online, scores, seeds
from marketshift.config import ART, ROOT, load_config
from marketshift.datasets import crossvenue as cv
from marketshift.datasets.panel import Panel, load_panel
from marketshift.evaluation.metrics import block_bootstrap, pinball
from marketshift.registry import clean, record

cfg, xc = load_config("local"), load_config("crossvenue")
BIN, RAW = ROOT / cfg["paths"]["features"] / "binance", ROOT / cfg["paths"]["raw"] / "binance"
CK, SYM, SEEDS = ART / "checkpoints/hf", xc["binance"]["symbols"], 3
DAY_US, H = 86_400_000_000, cfg["hf"]["horizon_s"] * 1_000_000


def build(job: tuple[str, str, str]) -> dict:
    m, sym, day = job
    df = cv.read_trades(RAW / m / sym / f"{day}.zip")
    sec = cv.seconds(df, int(np.datetime64(day, "us").astype(np.int64)))
    out = BIN / m / sym / f"{day}.npy"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, sec)
    t = np.flatnonzero(np.isfinite(sec[:, 0]))
    return {"market": m, "symbol": sym, "day": day, "trades": len(df), "missing_ids": int((df["id"].sort().diff().drop_nulls() - 1).sum()),
            "seconds_with_trades": len(t), "longest_gap_s": int(np.diff(np.concatenate([[-1], t, [cv.DAY]])).max()) - 1}


def features_stage(profile: str = "crossvenue") -> None:
    jobs = [(m, s, str(d)) for m in cv.MARKETS for s in SYM.values() for d in load_config(profile)["binance"]["days"]]
    with ProcessPoolExecutor(4) as ex:
        q = list(ex.map(build, jobs))
    out = ART / profile / "data_quality/binance.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(q, indent=1))
    print(len(q), "files; missing ids", sum(r["missing_ids"] for r in q), "; longest gaps", sorted((r["longest_gap_s"], r["market"], r["symbol"], r["day"]) for r in q)[-4:])


def both(c: dict, split: str) -> dict[str, Panel]:
    p = load_panel(c, "hf", split)
    return {"ctl": p, "xv": cv.extend(p, BIN, SYM)}


def train_stage() -> None:
    from marketshift.training.trainer import pick_device, save_checkpoint, train

    best = dict(min(json.loads((ART / "tuning_hf_lstm.json").read_text()), key=lambda t: t["value"])["params"])
    tc = {k: best.pop(k) for k in ("lr", "weight_decay", "loss", "batch")} | {"epochs": 12}
    tr, va, dev = both(cfg, "train"), both(cfg, "val"), pick_device()
    for s in range(SEEDS):
        for name in ("xv", "ctl"):
            m, info = train(tr[name], va[name], "lstm", best, tc, s, dev)
            save_checkpoint(CK / f"lstm-{name}-s{s}.pt", m, tr[name], info)
            record(f"hf-lstm-{name}-s{s}", "crossvenue", {"dataset": "hf", "model": f"lstm-{name}-s{s}", "n_train": len(tr[name]), "n_val": len(va[name]), **info},
                   {"features": len(tr[name].features), "hp": best, "tc": tc, "seed": s})


def score_stage() -> None:
    from marketshift.training.trainer import load_checkpoint, pick_device, predict

    dev = pick_device()
    fam = {n: [f"lstm-{n}-s{s}" for s in range(SEEDS)] for n in ("xv", "ctl")}
    nets = {n: load_checkpoint(CK / f"{n}.pt")[0].to(dev) for v in fam.values() for n in v}  # all must exist before anything is scored
    base = pickle.loads((CK / "decayed_mean.pkl").read_bytes())

    def run(n: str, x: dict[str, Panel]) -> np.ndarray:
        return (base.predict(x["ctl"]) if n == "decayed_mean" else predict(nets[n], x[n.split("-")[1]], dev)).astype(np.float64)

    def keys(x: Panel) -> np.ndarray:
        return np.array([s.key for s in x.sessions])[x.sid]

    names = ["decayed_mean", *nets]
    ca = both(cfg, "calib")
    init = {n: seeds(scores(ca["ctl"].y, run(n, ca)), keys(ca["ctl"]), ca["ctl"].ts) for n in names}
    nov = copy.deepcopy(cfg)
    nov["hf"]["splits"] = {"test": xc["hf"]["splits"]["test"]}
    pairs = (("xv", "ctl"), ("xv", "decayed_mean"), ("ctl", "decayed_mean"))
    out: dict = {}
    for sname, c in (("november", nov), ("original_test", cfg)):
        x = both(c, "test")
        p = x["ctl"]
        day, k = p.ts // DAY_US, keys(p)
        move = np.abs(x["xv"].last[:, x["xv"].features.index("bn_futures_ret_5")])
        big = move >= np.nanquantile(move, 0.9)
        raw = {n: run(n, x) for n in names}
        res: dict = {"n": len(p), "days": len(np.unique(day))}
        for kind in ("aci", "raw", "median"):
            if kind == "median":
                loss = {n: np.abs(p.y - q[..., 1]) for n, q in raw.items()}
            else:
                loss = {n: pinball(p.y, run_online("aci", p.y, q, p.ts, k, H, init[n])[0] if kind == "aci" else q) for n, q in raw.items()}
            L = {"decayed_mean": loss["decayed_mean"], **{f: np.mean([loss[n] for n in v], 0) for f, v in fam.items()}}
            res[kind] = {f"{u} vs {v}": block_bootstrap(L[u], L[v], p.asset, day) for u, v in pairs}
            res[kind]["after_big_binance_move"] = {f"{u} vs {v}": block_bootstrap(L[u][big], L[v][big], p.asset[big], day[big]) for u, v in pairs[:2]}
            res[kind]["by_day"] = {str(np.datetime64(int(d), "D")): float(np.nanmean(L["xv"][day == d]) / np.nanmean(L["ctl"][day == d]) - 1) for d in np.unique(day)}
            res[kind]["by_seed"] = [float(np.nanmean(loss[f"lstm-xv-s{s}"]) / np.nanmean(loss[f"lstm-ctl-s{s}"]) - 1) for s in range(SEEDS)]
        out[sname] = res
        print(f"\n== {sname}: {len(p)} decisions, {res['days']} days")
        for kind in ("aci", "raw", "median"):
            for label, group in (("all", res[kind]), ("big moves", res[kind]["after_big_binance_move"])):
                print(kind, label, {n: f"{100 * v['rel']:+.2f} [{100 * v['rel_lo']:+.2f}, {100 * v['rel_hi']:+.2f}]" for n, v in group.items() if " vs " in n})
        print("aci xv vs ctl by seed", [round(100 * v, 2) for v in res["aci"]["by_seed"]], "by day", {d: round(100 * v, 2) for d, v in res["aci"]["by_day"].items()}, flush=True)
    (ART / "metrics/hf_crossvenue.json").write_text(json.dumps(clean(out), indent=1))


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--stage", choices=["features", "train", "score"], required=True)
    a.add_argument("--profile", default="crossvenue", help="features stage only: profile listing the Binance days")
    o = a.parse_args()
    {"features": lambda: features_stage(o.profile), "train": train_stage, "score": score_stage}[o.stage]()
