"""All out-of-sample analysis from saved predictions: leaderboards, paired tests, calibration, regimes, abstention."""
import argparse
import json

import numpy as np

from marketshift.calibration.conformal import StaticCQR, run_online, scores, seeds
from marketshift.config import ART, load_config
from marketshift.datasets.panel import load_panel
from marketshift.drift.detectors import (
    DRIFT_FEATURES,
    Abstainer,
    DriftDetector,
    psi,
    regime_edges,
    regimes,
    risk_coverage,
)
from marketshift.evaluation.metrics import block_bootstrap, pinball, summarize
from marketshift.registry import clean, record

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--profile", default="local")
p.add_argument("--dataset", default="hf", choices=["hf", "hourly"])
p.add_argument("--reps", type=int, default=1000)
a = p.parse_args()
cfg, D = load_config(a.profile), a.dataset
sel = json.loads((ART / f"selection_{D}.json").read_text())
P = ART / "predictions" / D
FAM = {m: f for f, ms in sel["families"].items() for m in ms}
horizon_us = cfg["hf"]["horizon_s"] * 1_000_000 if D == "hf" else 3_600_000_000
SPLITS = [s for s in ("test", "forward", "reserved_test", "reserved_forward") if (P / s).exists()]


def truth(s: str) -> dict[str, np.ndarray]:
    with np.load(P / s / "_truth.npz") as z:
        return {k: z[k] for k in z.files}


def pred(s: str, m: str) -> np.ndarray:
    return np.load(P / s / f"{m}.npy").astype(np.float64)


targets = load_panel(cfg, D, "val").targets
post_hoc = sel.get("post_hoc", [])
statistical = [m for m in [*sel["val"], *post_hoc] if m != "lightgbm" and m not in FAM]
released = [m for m in [*sel["val"], *post_hoc] if (P / "test" / f"{m}.npy").exists()]
res: dict = {"dataset": D, "deployed": sel["deployed"], "best_statistical": sel["best_statistical"], "targets": targets, "post_hoc": post_hoc, "splits": {}}

for s in SPLITS:
    t = truth(s)
    # Calendar blocks shared by all assets and venues: simultaneous observations are resampled together.
    block = t["ts"] // (3_600_000_000 if D == "hf" else 86_400_000_000)
    loss = {m: pinball(t["y"], pred(s, m)) for m in released}
    board = []
    for m in released:
        q = pred(s, m)
        r = {"model": m, "family": FAM.get(m, m), **summarize(t["y"], q, t["asset"], targets)}
        for ref in ("persistence", sel["best_statistical"]):
            if m != ref:
                r[f"vs_{'persistence' if ref == 'persistence' else 'best_statistical'}"] = block_bootstrap(loss[m], loss[ref], t["asset"], block, a.reps)
        if D == "hf":
            r["by_day"] = {str(d): summarize(t["y"][t["date"] == d], q[t["date"] == d], t["asset"][t["date"] == d], targets)["pinball"] for d in np.unique(t["date"])}
        board.append(r)
    fam = {}
    for f in sorted({r["family"] for r in board}):
        v = [r["pinball"] for r in board if r["family"] == f]
        fam[f] = {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, "seeds": len(v)}
    score = {r["model"]: r["pinball"] for r in board}
    strongest = min((m for m in statistical if m in score), key=score.get)  # chosen in hindsight, hardest comparison
    for f in fam:  # seed-averaged loss of the family, so the interval belongs to the family mean
        lf = np.mean([loss[r["model"]] for r in board if r["family"] == f], 0)
        fam[f] |= {name: block_bootstrap(lf, loss[ref], t["asset"], block, a.reps) if f != ref else None
                   for name, ref in (("vs_best_statistical", sel["best_statistical"]), ("vs_strongest", strongest))}
    pairs = {}
    dep = sel["deployed"]
    for c in sel["candidates"]:
        if c["name"] != dep:
            pairs[f"{dep} vs {c['name']}"] = block_bootstrap(loss[dep], loss[c["name"]], t["asset"], block, a.reps)
    res["splits"][s] = {"n": len(t["y"]), "days": sorted({str(x) for x in t["date"]}), "leaderboard": sorted(board, key=lambda r: r["pinball"]),
                        "families": fam, "strongest_statistical": strongest, "pairs": pairs, "unfillable": {k: float(np.isnan(t["y"][:, j]).mean()) for j, k in enumerate(targets)}}
    print(f"\n== {s} ({len(t['y'])} decisions)")
    for r in sorted(board, key=lambda r: r["pinball"]):
        c = r.get("vs_best_statistical")
        print(f"{r['model']:20s} pinball {r['pinball']:.5f} mae {r['mae']:.5f} corr {r['corr']:.3f} cov {r['coverage']:.3f}"
              + (f"  vs {sel['best_statistical']} {100 * c['rel']:+.1f}% [{100 * c['rel_lo']:+.1f},{100 * c['rel_hi']:+.1f}]" if c else ""))

# ---- calibration of the deployed model ----------------------------------------------------------------------
dep = sel["deployed"]
tc, qc = truth("calib"), pred("calib", dep)
cqr, init = StaticCQR().fit(tc["y"], qc), seeds(scores(tc["y"], qc), tc["key"], tc["ts"])
tr, ca = load_panel(cfg, D, "train"), load_panel(cfg, D, "calib")
drift, edges = DriftDetector.fit(tr, ca), regime_edges(tr)
res["calibration"], res["regimes"], res["selective"], res["drift"] = {}, {}, {}, {"features": {}, "threshold": drift.threshold}


def cov_width(y: np.ndarray, q: np.ndarray, m: np.ndarray | None = None) -> dict:
    ok = np.isfinite(y) if m is None else np.isfinite(y) & m[:, None]
    if not ok.any():
        return {"n": 0}
    return {"n": int(ok.sum()), "coverage": float(((y >= q[..., 0]) & (y <= q[..., 2]))[ok].mean()), "width_bps": float((q[..., 2] - q[..., 0])[ok].mean()),
            "log_width": float(np.log(q[..., 2] / q[..., 0])[ok].mean()), "pinball": float(pinball(y, q)[ok].mean())}


for s in SPLITS:
    t = truth(s)
    y, q = t["y"], pred(s, dep)
    panel = load_panel(cfg, D, s.removeprefix("reserved_"), reserved=s.startswith("reserved"))
    assert np.array_equal(panel.ts, t["ts"]), "prediction and panel rows differ"
    reg, dsc = regimes(panel, edges), drift.score(panel)
    # Calibrators carry over between days of the same instrument, in chronological order.
    qs = {"raw": q, "static_cqr": cqr.predict(q)}
    for m in ("rolling", "aci", "dtaci"):
        qs[m], _ = run_online(m, y, q, t["ts"], t["key"], horizon_us, init)
    out = {}
    for m, qq in qs.items():
        r = cov_width(y, qq)
        r["by_target"] = {k: cov_width(y[:, j : j + 1], qq[:, j : j + 1]) for j, k in enumerate(targets)}
        r["by_asset"] = {str(x): cov_width(y, qq, t["asset"] == x) for x in np.unique(t["asset"])}
        r["by_regime"] = {f"{k}:{lv}": cov_width(y, qq, reg[k] == i) for k in reg for i, lv in enumerate(("low", "mid", "high"))}
        blk = np.unique(np.char.add(t["key"], (t["ts"] // (horizon_us * 120)).astype(str)), return_inverse=True)[1]
        hit = np.where(np.isfinite(y), (y >= qq[..., 0]) & (y <= qq[..., 2]), np.nan)
        n = np.bincount(blk, np.isfinite(hit).sum(1))
        c = np.bincount(blk, np.nansum(hit, 1)) / np.maximum(n, 1)
        r["local_coverage_mae"] = float(np.abs(c[n > 0] - 0.9).mean())  # how far coverage strays from 90% inside short blocks
        tm = np.bincount(blk, t["ts"] / 1e6) / np.bincount(blk)
        key = np.array([t["key"][np.argmax(blk == i)] for i in range(len(n))])
        r["rolling"] = [{"ts": float(tm[i]), "key": str(key[i]), "coverage": float(c[i])} for i in np.argsort(tm) if n[i] > 0]
        out[m] = r
        print(f"{s:14s} {m:10s} coverage {r['coverage']:.3f} log-width {r['log_width']:.3f} local |cov-0.9| {r['local_coverage_mae']:.3f}")
    res["calibration"][s] = out
    np.save(P / s / f"{dep}.calibrated.npy", qs["aci"].astype(np.float32))
    res["regimes"][s] = {f"{k}:{lv}": {m: float(np.nanmean(pinball(y, pred(s, m))[reg[k] == i])) if (reg[k] == i).any() else None
                                      for m in dict.fromkeys(["persistence", sel["best_statistical"], *[c["name"] for c in sel["candidates"]]])}
                         | {"share": float((reg[k] == i).mean())} for k in reg for i, lv in enumerate(("low", "mid", "high"))}
    # Selective prediction: relative error so large orders do not dominate; uncertainty = log interval width.
    with np.errstate(invalid="ignore"):
        err = np.abs(np.log(np.maximum(y, 1e-4)) - np.log(q[..., 1]))
    ab = Abstainer.fit(qc, drift)
    why = ab.reasons(q, dsc)
    keep = why == 0
    f = np.isfinite(err)
    rnd = np.random.default_rng(0).random(err.shape)
    res["selective"][s] = {"error_unit": "absolute log error of the median", "width": risk_coverage(err.ravel(), Abstainer.width(q).ravel()),
                           "drift": risk_coverage(err.ravel(), np.repeat(dsc, err.shape[1])), "random": risk_coverage(err.ravel(), rnd.ravel()),
                           "abstention_rate": float(1 - keep.mean()), "wide": float((why & 1).astype(bool).mean()), "unusual_state": float((why & 2).astype(bool).mean()),
                           "error_kept": float(err[keep & f].mean()), "error_abstained": float(err[~keep & f].mean()) if (~keep & f).any() else None}
    res["drift"]["features"][s] = {n: psi(tr.last[:, tr.features.index(n)], panel.last[:, panel.features.index(n)]) for n in DRIFT_FEATURES if n in tr.features}
    res["drift"].setdefault("score", {})[s] = {"p50": float(np.median(dsc)), "p95": float(np.quantile(dsc, 0.95)), "above_threshold": float((dsc > drift.threshold).mean())}
    ix = np.linspace(0, len(y) - 1, min(1500, len(y))).astype(int)
    res.setdefault("scatter", {})[s] = [{"y": float(y[i, j]), "p": float(q[i, j, 1]), "asset": str(t["asset"][i]), "target": targets[j]}
                                       for i in ix for j in (2,) if np.isfinite(y[i, j])]
    r = np.log(np.maximum(y, 1e-4)) - np.log(q[..., 1])
    h, e = np.histogram(r[np.isfinite(r)], 60, (-2.5, 2.5))
    res.setdefault("residuals", {})[s] = {"edges": e.tolist(), "counts": h.tolist(), "unit": "log(actual/median forecast)"}
(ART / "metrics").mkdir(exist_ok=True)
(ART / f"metrics/{D}.json").write_text(json.dumps(clean(res)))
thr = {"width_max": ab.width_max.tolist(), "drift_max": drift.threshold, "drift_mu": drift.mu.tolist(), "drift_prec": drift.prec.tolist(),
       "drift_features": [n for n in DRIFT_FEATURES if n in tr.features], "regime_edges": edges, "cqr_shift": cqr.shift.tolist(),
       "init_scores": {k: v.tolist() for k, v in init.items()}, "model": dep, "targets": targets}
(ART / f"calibration_{D}.json").write_text(json.dumps(clean(thr)))
record(f"{D}-evaluation", "evaluation", {"dataset": D, "metrics_file": f"artifacts/metrics/{D}.json", "deployed": dep}, {"selection": sel["frozen_at"], "reps": a.reps})
