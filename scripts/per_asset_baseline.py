"""The 44-day model against a decayed mean fitted per asset, where its gain comes from, and how often it abstains. Post hoc; protocol deviation 10.

Uses the Crypto LOB Stream days and our own recording only. Tardis files are not read (docs/data_licensing.md).
"""
import json

import numpy as np

import moredays as md
from marketshift.calibration.conformal import run_online, scores, seeds
from marketshift.config import ART, load_config
from marketshift.datasets.panel import Panel, load_panel
from marketshift.evaluation.metrics import QUANTILES, block_bootstrap, pinball
from marketshift.models.baselines import FLOOR, DecayedMean
from marketshift.registry import clean
from marketshift.training.trainer import load_checkpoint, pick_device, predict

HALFLIVES = (7, 15, 30, 60, 120, 240, 480)


def key(p: Panel) -> np.ndarray:
    return np.array([s.key for s in p.sessions])[p.sid]


def quantiles(c: np.ndarray, off: np.ndarray, additive: bool) -> np.ndarray:
    return np.maximum(c[..., None] + off, FLOOR) if additive else c[..., None] * np.exp(off)


def fit(P: dict[str, Panel], per: str) -> tuple[dict[str, np.ndarray], dict]:
    """per: pooled (as declared), asset, or asset_and_target. Offsets from training days, choice on validation days."""
    Q, picks = {n: np.empty((len(P[n]), len(P[n].targets), 3)) for n in ("calib", "test")}, {}
    for a in ["*"] if per == "pooled" else np.unique(P["train"].asset):
        m = {n: np.ones(len(p), bool) if a == "*" else p.asset == a for n, p in P.items()}
        y = np.maximum(P["train"].y[m["train"]], FLOOR)
        va = P["val"].asset[m["val"]]
        tab = {}
        for h in HALFLIVES:
            for add in (False, True):
                c = CENTERS["train", h][m["train"]]
                off = np.nanquantile(y - c if add else np.log(y / c), QUANTILES, axis=0).T
                loss = pinball(P["val"].y[m["val"]], quantiles(CENTERS["val", h][m["val"]], off, add))
                tab[h, add] = np.mean([np.nanmean(loss[va == x], 0) for x in np.unique(va)], 0), off
        for j, t in enumerate(P["train"].targets):
            h, add = min(tab, key=lambda k: tab[k][0][j] if per == "asset_and_target" else tab[k][0].mean())
            picks[f"{a}|{t}"] = {"halflife": h, "additive": add}
            for n, q in Q.items():
                q[m[n], j] = quantiles(CENTERS[n, h][m[n], j], tab[h, add][1][j], add)
    return Q, picks


def abstention(p: Panel, raw: np.ndarray, cal: dict) -> dict[str, float]:
    z = np.nan_to_num(np.stack([p.last[:, p.features.index(f)] for f in cal["drift_features"]], 1).astype(float)) - np.array(cal["drift_mu"])
    far = np.sqrt(np.einsum("ij,jk,ik->i", z, np.array(cal["drift_prec"]), z) / z.shape[1]) > cal["drift_max"]
    w = (np.log(raw[..., 2] / raw[..., 0]) > np.array(cal["width_max"])) | far[:, None]
    return {a: float(w[p.asset == a].mean()) for a in np.unique(p.asset)}


P = {n: md.panel(n) for n in ("train", "val", "calib", "test")}
CENTERS = {}
for h in HALFLIVES:
    d = DecayedMean(h)
    for n, p in P.items():
        c = d.center(p)
        CENTERS[n, h] = np.exp(np.where(np.isfinite(c), c, np.nanmedian(c, 0)))

dev, te, ca = pick_device(), P["test"], P["calib"]
names = {f"lstm-dense-s{s}": md.CK / f"lstm-dense-s{s}.pt" for s in range(5)} | {"lstm-s1": ART / "checkpoints/hf/lstm-s1.pt"}
nets = {n: load_checkpoint(f)[0].to(dev) for n, f in names.items()}
raw = {n: {"calib": predict(m, ca, dev).astype(float), "test": predict(m, te, dev).astype(float)} for n, m in nets.items()}
picks = {}
for per in ("pooled", "asset", "asset_and_target"):
    raw[per], picks[per] = fit(P, per)
day, loss = te.ts // md.DAY_US, {}
for n, q in raw.items():
    loss[n] = pinball(te.y, run_online("aci", te.y, q["test"], te.ts, key(te), md.H, seeds(scores(ca.y, q["calib"]), key(ca), ca.ts))[0])
model = np.mean([loss[f"lstm-dense-s{s}"] for s in range(5)], 0)
declared = json.loads((ART / "metrics/lobstream_moredays.json").read_text())["aci"]["dense vs decayed_mean"]["rel"]
out: dict = {"post_hoc": True, "picks": picks, "aci": {}, "median": {}}
for per in picks:
    cells = {f"{a}|{t}": (float(np.nanmean(model[te.asset == a, j])), float(np.nanmean(loss[per][te.asset == a, j]))) for a in np.unique(te.asset) for j, t in enumerate(te.targets)}
    total = sum(b - m for m, b in cells.values())
    r = {"model_vs_baseline": block_bootstrap(model, loss[per], te.asset, day), "served_vs_baseline": block_bootstrap(loss["lstm-s1"], loss[per], te.asset, day),
         "baseline_vs_pooled": block_bootstrap(loss[per], loss["pooled"], te.asset, day),
         "days_better": int(sum(np.mean([np.nanmean(model[(day == d) & (te.asset == a)], 0) - np.nanmean(loss[per][(day == d) & (te.asset == a)], 0) for a in np.unique(te.asset)]) < 0 for d in np.unique(day))),
         "by_asset": {a: float(np.nanmean(model[te.asset == a], 0).mean() / np.nanmean(loss[per][te.asset == a], 0).mean() - 1) for a in np.unique(te.asset)},
         "cells": {k: {"rel": m / b - 1, "share_of_gain": (b - m) / total} for k, (m, b) in cells.items()}}
    out["aci"][per] = r
    med = np.mean([np.abs(te.y - raw[f"lstm-dense-s{s}"]["test"][..., 1]) for s in range(5)], 0)
    out["median"][per] = block_bootstrap(med, np.abs(te.y - raw[per]["test"][..., 1]), te.asset, day)
    f = lambda b: f"{100 * b['rel']:+.3f}% [{100 * b['rel_lo']:+.3f}, {100 * b['rel_hi']:+.3f}]"
    print(per, "| 44-day model", f(r["model_vs_baseline"]), "| lstm-s1", f(r["served_vs_baseline"]), "| vs pooled", f(r["baseline_vs_pooled"]), "| days", r["days_better"], {k: round(100 * v, 2) for k, v in r["by_asset"].items()})
    print("   ", {k: f"{100 * v['rel']:+.1f}% ({100 * v['share_of_gain']:.0f}%)" for k, v in r["cells"].items()})
assert abs(out["aci"]["pooled"]["model_vs_baseline"]["rel"] - declared) < 2e-4, "the declared result is not reproduced"

own = load_panel(load_config("local"), "hf", "forward")
out["abstention"] = {}
for n, ds in (("lstm-dense-s1", "lobstream"), ("lstm-s1", "hf")):
    cal = json.loads((ART / f"calibration_{ds}.json").read_text())
    out["abstention"][n] = {"own_feed": abstention(own, predict(nets[n], own, dev).astype(float), cal), "december": abstention(te, raw[n]["test"], cal)}
print("abstention", out["abstention"])
(ART / "metrics/lobstream_per_asset.json").write_text(json.dumps(clean(out), indent=1))
