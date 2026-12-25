"""E11/E12: replays test sessions event by event and compares execution policies on identical parent orders."""
import argparse
import json

import numpy as np
import polars as pl

from marketshift.config import ART, load_config
from marketshift.datasets.panel import load_panel
from marketshift.drift.detectors import Abstainer, DriftDetector
from marketshift.native import native
from marketshift.preprocessing.sessions import raw_file
from marketshift.registry import clean, record

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--profile", default="local")
p.add_argument("--splits", nargs="+", default=["test", "forward", "reserved_test", "reserved_forward"])
p.add_argument("--notional", type=float, default=1_000_000)
p.add_argument("--slots", type=int, default=10)
p.add_argument("--duration", type=int, default=300, help="seconds")
p.add_argument("--every", type=int, default=600, help="seconds between parent arrivals")
p.add_argument("--latency-ms", nargs="+", type=int, default=[100, 0, 500, 2000], help="first value is the main scenario")
a = p.parse_args()
cfg = load_config(a.profile)
hf = cfg["hf"]
sel = json.loads((ART / "selection_hf.json").read_text())
cal = json.loads((ART / "calibration_hf.json").read_text())
dep, stat = sel["deployed"], sel["best_statistical"]
P, out = ART / "predictions/hf", ART / "simulations"
out.mkdir(parents=True, exist_ok=True)
targets = cal["targets"]
slice_usd = a.notional / a.slots
size = min(hf["notionals"], key=lambda q: abs(np.log(q / slice_usd)))
J = [targets.index(f"{s}_{int(size)}") for s in ("buy", "sell")]
ab = Abstainer(np.array(cal["width_max"]), cal["drift_max"])
dd = DriftDetector(np.array(cal["drift_mu"]), np.array(cal["drift_prec"]), cal["drift_max"])
POL = [{"name": "immediate", "kind": 0}, {"name": "time_sliced", "kind": 1}, {"name": "tilt_trailing_mean", "kind": 2, "forecast": 0},
       {"name": f"tilt_{stat}", "kind": 2, "forecast": 1}, {"name": "tilt_ml", "kind": 2, "forecast": 2},
       {"name": "tilt_ml_uncertainty", "kind": 3, "forecast": 3}]
if stat == "rolling_mean":
    POL[3]["name"] = "tilt_rolling_mean_model"
NAMES = [x["name"] for x in POL]
rows, dec, fil = [], [], []
for split in a.splits:
    if not (P / split).exists():
        continue
    panel = load_panel(cfg, "hf", split.removeprefix("reserved_"), reserved=split.startswith("reserved"))
    q = np.load(P / split / f"{dep}.npy").astype(float)
    qc = np.load(P / split / f"{dep}.calibrated.npy").astype(float)
    qs = np.load(P / split / f"{stat}.npy").astype(float)
    trail = np.exp(np.stack([panel.last[:, panel.features.index(f"log_cost60_{targets[j]}")] for j in J], 1)).astype(float)
    flag = ab.reasons(q, dd.score(panel))
    ts = panel.ts
    with np.load(P / split / "_truth.npz") as z:
        if not np.array_equal(z["ts"], ts):
            raise SystemExit(f"{split}: predictions do not match the prepared panel; rerun scripts/predict.py")
    for i, s in enumerate(panel.sessions):
        m = panel.sid == i
        day = int(s.ts[0] // 1_000_000) // 60 * 60  # whole minute at or just before the first sample
        last = int(s.ts[-1] // 1_000_000)
        parents, pid = [], 0
        for arr in range(day + a.every, last - a.duration, a.every):
            for side in (0, 1):
                parents.append({"id": pid, "side": side, "notional": a.notional, "arrival": arr * 1_000_000,
                                "deadline": (arr + a.duration) * 1_000_000, "slots": a.slots})
                pid += 1
        # Synthetic sessions are short and do not start at midnight.
        if not parents or parents[-1]["arrival"] < s.ts[0]:
            t0, parents = int(s.ts[0] // 1_000_000), []
            for k, arr in enumerate(range(t0 + 90, last - a.duration, max(30, a.every // 10))):
                parents += [{"id": 2 * k + side, "side": side, "notional": a.notional, "arrival": arr * 1_000_000,
                             "deadline": (arr + a.duration) * 1_000_000, "slots": a.slots} for side in (0, 1)]
        parents = [o for o in parents if o["arrival"] > s.ts[0]]
        point = np.repeat(trail[m][:, :, None], 3, 2)

        def series(x: np.ndarray, flags: np.ndarray | None = None) -> dict:
            f = np.zeros(len(x), np.uint8) if flags is None else flags
            return {"ts": ts[m], "buy": x[:, 0].copy(), "sell": x[:, 1].copy(), "abstain": f}

        fc = [series(point), series(qs[m][:, J]), series(q[m][:, J]), series(qc[m][:, J], (flag[m][:, J] > 0).any(1).astype(np.uint8))]
        raw = raw_file(cfg, "incremental_book_L2", s.date, s.asset)
        for li, lat in enumerate(a.latency_ms):
            r = native.simulate(str(raw), parents, POL, fc, latency_us=lat * 1000, fee_bps=0.0, detail=li == 0)
            meta = {"split": split, "asset": s.asset, "date": s.date, "latency_ms": lat}
            rows += [meta | x | {"side": x["parent"] % 2, "arrival": parents[x["parent"]]["arrival"]} for x in r["results"]]
            if li == 0:
                dec += [meta | x for x in r["decisions"]]
                fil += [meta | x for x in r["fills"]]
        print(f"{split} {s.asset} {s.date}: {len(parents)} parents", flush=True)
df = pl.DataFrame(rows, infer_schema_length=None)
df.write_parquet(out / "results.parquet")
pl.DataFrame(dec, infer_schema_length=None).write_parquet(out / "decisions.parquet")
pl.DataFrame(fil, infer_schema_length=None).write_parquet(out / "fills.parquet")


def paired(d: pl.DataFrame, pol: int, col: str) -> dict:
    """Policy minus time slicing over parents that BOTH completed (cost per filled unit is not comparable
    otherwise; incomplete counts are reported next to it). Blocks are clock hours shared by all assets."""
    k = ["asset", "date", "parent"]
    j = d.filter(pl.col("policy") == pol).join(d.filter(pl.col("policy") == 1), on=k, suffix="_b").drop_nulls([col, f"{col}_b"])
    j = j.filter((pl.col("completion") > 1 - 1e-9) & (pl.col("completion_b") > 1 - 1e-9))
    x = (j[col] - j[f"{col}_b"]).to_numpy()
    x_ok = np.isfinite(x)
    b = np.unique((j["arrival"] // 3_600_000_000).to_numpy()[x_ok], return_inverse=True)[1]
    x = x[x_ok]
    if len(x) == 0:
        return {"mean": None, "lo": None, "hi": None, "parents": 0, "blocks": 0}
    S, N = np.bincount(b, x), np.bincount(b)
    g = np.random.default_rng(0)
    w = np.stack([np.bincount(g.integers(0, len(S), len(S)), minlength=len(S)) for _ in range(1000)])
    bs = (w @ S) / (w @ N)
    return {"mean": float(x.mean()), "lo": float(np.percentile(bs, 2.5)), "hi": float(np.percentile(bs, 97.5)), "parents": len(x), "blocks": len(S)}


summary = {"config": vars(a), "deployed": dep, "best_statistical": stat, "policies": NAMES, "slice_notional": slice_usd, "forecast_notional": size,
           "limitations": "Historical book does not react to simulated orders; no hidden liquidity, queue position or market impact.", "scenarios": {}}
for split in df["split"].unique(maintain_order=True):
    for lat in a.latency_ms:
        d = df.filter((pl.col("split") == split) & (pl.col("latency_ms") == lat))
        for asset in ["ALL", *sorted(d["asset"].unique())]:
            e = d if asset == "ALL" else d.filter(pl.col("asset") == asset)
            tab = {}
            for i, n in enumerate(NAMES):
                x = e.filter((pl.col("policy") == i) & pl.col("started"))
                L, S = x["liquidity_bps"].drop_nans().to_numpy(), x["shortfall_bps"].drop_nans().to_numpy()
                tab[n] = {"parents": len(x), "not_started": int((e.filter(pl.col("policy") == i)["started"] == False).sum()),
                          "liquidity_mean": L.mean(), "liquidity_median": np.median(L), "liquidity_p95": np.quantile(L, 0.95),
                          "shortfall_mean": S.mean(), "shortfall_sd": S.std(), "shortfall_p95": np.quantile(S, 0.95),
                          "cvar95_shortfall": S[S >= np.quantile(S, 0.95)].mean(), "worst_child": x["worst_child_bps"].drop_nans().max(),
                          "completion_mean": x["completion"].mean(), "incomplete": int((x["completion"] < 1 - 1e-9).sum()), "mean_delay_s": x["mean_delay_s"].drop_nans().mean(),
                          "liquidity_vs_time_sliced": paired(e, i, "liquidity_bps") if i != 1 else None,
                          "shortfall_vs_time_sliced": paired(e, i, "shortfall_bps") if i != 1 else None}
            summary["scenarios"][f"{split}|{lat}|{asset}"] = tab
        if lat == a.latency_ms[0]:
            print(f"\n{split} @ {lat} ms")
            for n, v in summary["scenarios"][f"{split}|{lat}|ALL"].items():
                c = v["liquidity_vs_time_sliced"]
                print(f"  {n:22s} liq {v['liquidity_mean']:.4f} IS {v['shortfall_mean']:+.3f} sd {v['shortfall_sd']:.2f} done {v['completion_mean']:.4f}"
                      + (f"  liq vs sliced {c['mean']:+.4f} [{c['lo']:+.4f},{c['hi']:+.4f}]" if c and c["parents"] else ""))
# Taker fees are proportional to notional, so every fully completed policy pays the same; the grid shows scale only.
summary["fee_scenarios_bps"] = {"hypothetical": True, "values": [0, 1, 5, 10, 25, 60]}
(out / "summary.json").write_text(json.dumps(clean(summary)))
record("hf-simulation", "simulation", {"dataset": "hf", "summary_file": "simulations/summary.json"}, vars(a), synthetic=bool(cfg.get("synthetic")))
