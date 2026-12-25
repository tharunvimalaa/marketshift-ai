"""First test, live sample and November test: the deployed LSTM and LightGBM against a decayed mean fitted per asset. Post hoc; protocol deviation 11.

Model forecasts are the stored ones. The baseline takes its offsets from training days and its settings from validation days only.
"""
import json

import numpy as np

from marketshift.calibration.conformal import run_online, scores, seeds
from marketshift.config import ART, load_config
from marketshift.datasets.panel import load_panel
from marketshift.evaluation.metrics import QUANTILES, block_bootstrap, pinball
from marketshift.models.baselines import FLOOR, DecayedMean
from marketshift.registry import clean

cfg, nov = load_config("local"), load_config("nov2026")
SETS = {"train": (cfg, "train", None), "val": (cfg, "val", None), "calib": (cfg, "calib", "predictions/hf/calib"), "test": (cfg, "test", "predictions/hf/test"),
        "forward": (cfg, "forward", "predictions/hf/forward"), "november": (nov, "test", "nov2026/predictions/hf/test")}
P = {n: load_panel(c, "hf", s) for n, (c, s, _) in SETS.items()}
stored = lambda n, m: np.load(ART / SETS[n][2] / f"{m}.npy").astype(float)
for n, (_, _, d) in SETS.items():
    if d:
        with np.load(ART / d / "_truth.npz") as z:
            assert np.array_equal(z["ts"], P[n].ts) and np.allclose(z["y"], P[n].y, equal_nan=True), f"{n}: rows differ from the stored forecasts"
OUT = ("calib", "test", "forward", "november")
q_of = lambda c, off, add: np.maximum(c[..., None] + off, FLOOR) if add else c[..., None] * np.exp(off)
Q = {per: {n: np.empty((len(P[n]), len(P[n].targets), 3)) for n in OUT} for per in ("pooled", "asset")}
picks: dict = {}
centers = {}
for h in (7, 15, 30, 60, 120, 240, 480):
    for n, p in P.items():
        c = DecayedMean(h).center(p)
        centers[n, h] = np.exp(np.where(np.isfinite(c), c, np.nanmedian(c, 0)))
for per in Q:
    for a in ["*"] if per == "pooled" else np.unique(P["train"].asset):
        m = {n: np.ones(len(p), bool) if a == "*" else p.asset == a for n, p in P.items()}
        y, va, best = np.maximum(P["train"].y[m["train"]], FLOOR), P["val"].asset[m["val"]], None
        for (n, h), c in centers.items():
            if n != "train":
                continue
            for add in (False, True):
                off = np.nanquantile(y - c[m["train"]] if add else np.log(y / c[m["train"]]), QUANTILES, axis=0).T
                loss = pinball(P["val"].y[m["val"]], q_of(centers["val", h][m["val"]], off, add))
                v = float(np.mean([np.nanmean(loss[va == x], 0).mean() for x in np.unique(va)]))
                if best is None or v < best[0]:
                    best = (v, h, add, off)
        picks[f"{per}|{a}"] = {"val_pinball": best[0], "halflife": best[1], "additive": best[2]}
        for n in OUT:
            Q[per][n][m[n]] = q_of(centers[n, best[1]][m[n]], best[3], best[2])
assert np.allclose(Q["pooled"]["test"], stored("test", "decayed_mean"), rtol=1e-3), "the study's baseline is not reproduced"

key = lambda p: np.array([s.key for s in p.sessions])[p.sid]
ca, H = P["calib"], cfg["hf"]["horizon_s"] * 1_000_000
out: dict = {"post_hoc": True, "picks": picks, "sets": {}}
for n, hours in (("test", 1), ("forward", 1), ("november", 24)):
    p = P[n]
    raw = {"lstm-s1": (stored("calib", "lstm-s1"), stored(n, "lstm-s1")), "lightgbm": (stored("calib", "lightgbm"), stored(n, "lightgbm")), **{per: (v["calib"], v[n]) for per, v in Q.items()}}
    L = {m: pinball(p.y, run_online("aci", p.y, q, p.ts, key(p), H, seeds(scores(ca.y, c), key(ca), ca.ts))[0]) for m, (c, q) in raw.items()}
    block = p.ts // (hours * 3_600_000_000)
    out["sets"][n] = {f"{m} vs {b}": block_bootstrap(L[m], L[b], p.asset, block) for m, b in (("lstm-s1", "pooled"), ("lstm-s1", "asset"), ("lightgbm", "asset"), ("asset", "pooled"))}
    print(n, {k: f"{100 * v['rel']:+.2f} [{100 * v['rel_lo']:+.2f}, {100 * v['rel_hi']:+.2f}]" for k, v in out["sets"][n].items()}, flush=True)
(ART / "metrics/hf_per_asset.json").write_text(json.dumps(clean(out), indent=1))
