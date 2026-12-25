"""Turns raw files into per-session feature, target and book tables using the native engine.

features/<dataset>/<venue>_<asset>/<date>.parquet : state observable at `ts` (valid, mid, cost now, features)
targets/...                                       : labels keyed by DECISION time, built from matured costs
books/...                                         : top-25 levels, float32 (bps from mid, base quantity)
The two are written separately so nothing that reads features can touch a label by accident.
"""
from __future__ import annotations

import datetime as dt
import io
import json
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from marketshift.config import ROOT, config_hash
from marketshift.native import native

SIDES = ("buy", "sell")


def target_names(notionals: list[float]) -> list[str]:
    return [f"{s}_{int(q)}" for q in notionals for s in SIDES]


def write_session(out: Path, key: str, date: str, r: dict[str, Any], notionals: list[float], horizons: list[int],
                  books: bool) -> dict[str, Any]:
    """Splits a native sample table into the three layers and returns its quality record."""
    names, tn = list(r["feature_names"]), target_names(notionals)
    n = len(r["ts"])
    cost = r["cost"].reshape(n, -1)
    matured = r["matured"].reshape(n, len(horizons), -1)
    valid = r["valid"].astype(bool)
    feats = {"ts": r["ts"], "valid": valid, "mid": r["mid"]}
    feats |= {f"cost_{t}": cost[:, i] for i, t in enumerate(tn)}
    feats |= {f"f_{c}": r["features"][:, i] for i, c in enumerate(names)}
    tgt: dict[str, Any] = {"ts": r["ts"]}
    quality: dict[str, Any] = {}
    for hi, h in enumerate(horizons):
        y = np.full((n, cost.shape[1]), np.nan)
        y[: n - h] = matured[h:, hi]  # row t receives the cost observed at t + h for the quantity sized at t
        ok_state = valid.copy()
        ok_state[: n - h] &= valid[h:]
        ok_state[max(0, n - h):] = False
        for i, t in enumerate(tn):
            tgt[f"y{h}_{t}"] = y[:, i]
            quality[f"unfillable_frac_h{h}_{t}"] = float(np.isnan(y[ok_state, i]).mean()) if ok_state.any() else None
        quality[f"label_state_missing_frac_h{h}"] = float(1 - ok_state.mean())
    for layer, frame in (("features", feats), ("targets", tgt)):
        p = out / layer / key / f"{date}.parquet"
        p.parent.mkdir(parents=True, exist_ok=True)
        pl.DataFrame(frame).write_parquet(p, compression="zstd", compression_level=3)
    if books:
        with np.errstate(invalid="ignore"):
            px = (1e4 * (r["book_px"] / r["mid"][:, None, None] - 1)).astype(np.float32)
        p = out / "books" / key / f"{date}.parquet"
        p.parent.mkdir(parents=True, exist_ok=True)
        k = px.shape[2]
        cols: dict[str, Any] = {"ts": r["ts"]}
        for si, s in enumerate(("bid", "ask")):
            for i in range(k):
                cols[f"{s}_bps_{i}"] = px[:, si, i]
                cols[f"{s}_qty_{i}"] = r["book_qty"][:, si, i]
        pl.DataFrame(cols).write_parquet(p, compression="zstd", compression_level=3)
    return {"session": f"{key}/{date}", "samples": n, "valid": int(valid.sum()), "rejected_samples": int((~valid).sum()),
            "engine": r.get("stats", {}), "rejected_lines": r.get("rejected_lines", 0), **quality}


def _fresh(marker: Path, tag: str) -> dict[str, Any] | None:
    if marker.exists():
        q = json.loads(marker.read_text())
        if q.get("tag") == tag:
            return q
    return None


def raw_dir(cfg: dict[str, Any]) -> Path:
    """Directory holding <kind>/<date>/<symbol>.csv.gz; synthetic files live outside the Tardis tree."""
    base = ROOT / cfg["paths"]["raw"]
    return (base if cfg.get("synthetic") else base / cfg["hf"].get("source", "tardis")) / cfg["hf"]["exchange"]


def raw_file(cfg: dict[str, Any], kind: str, date: str, asset: str) -> Path:
    """Raw file of a session. Dates with a time part (2026-12-24T143511Z) are our own live recordings."""
    base = ROOT / cfg["paths"]["raw"] / "live" / cfg["hf"]["exchange"] if "T" in date else raw_dir(cfg)
    return base / kind / date / f"{asset}.csv.gz"


def prepare_hf(cfg: dict[str, Any], dataset: str = "hf") -> list[dict[str, Any]]:
    """Processes every downloaded Tardis-schema session listed in the splits; skips unchanged ones."""
    hf = cfg["hf"]
    out = ROOT / cfg["paths"]["features"] / dataset
    horizons = sorted({hf["horizon_s"], *hf["secondary_horizons_s"]})
    jobs = [(str(d), a, s) for s, ds in hf["splits"].items() for d in ds for a in hf["assets"]]
    jobs += [(str(d), hf["reserved_asset"], f"reserved_{s}") for s, ds in hf.get("reserved_splits", {}).items() for d in ds]
    report = []
    for date, asset, split in jobs:
        book, trades = (raw_file(cfg, k, date, asset) for k in ("incremental_book_L2", "trades"))
        key = f"{hf['exchange']}_{asset}"
        if not book.exists() or not trades.exists():
            report.append({"session": f"{key}/{date}", "split": split, "missing": True})
            continue
        tag = config_hash([native.FEATURE_SCHEMA_VERSION, hf["notionals"], horizons, hf["sample_us"], hf["top_k"], book.stat().st_size, trades.stat().st_size])
        marker = out / "quality" / f"{key}_{date}.json"
        q = _fresh(marker, tag)
        if q is None:
            r = native.process_session(str(book), str(trades), hf["sample_us"], [float(x) for x in hf["notionals"]], horizons, hf["top_k"])
            q = write_session(out, key, date, r, hf["notionals"], horizons, True) | {"tag": tag, "split": split}
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.write_text(json.dumps(q, indent=1))
            print(f"prepared {key}/{date}: {q['valid']}/{q['samples']} valid", flush=True)
        report.append(q)
    return report


# Source prices are float32. Rounding to the venue tick recovers the original decimal (float32 spacing is below
# half a tick for all 2022 prices), which repairs books that otherwise look locked.
HOURLY_DECIMALS = {"BTC": 2, "ETH": 2, "XRP": 5}
FINER_TICKS = {("Bequant", "ETH"): 3, ("Bequant", "XRP"): 6}  # inferred from the data, see docs/dataset_card.md
HOUR = 3_600_000_000


def prepare_hourly(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Hourly top-20 snapshots. The native windows then count hours, not seconds; there is no event stream, so
    OFI, trade and update features are constant and are dropped from this dataset."""
    h = cfg["hourly"]
    src = ROOT / cfg["paths"]["raw"] / "zenodo" / str(h["record"]) / "order-book-data.zip"
    out = ROOT / cfg["paths"]["features"] / "hourly"
    report = []
    with zipfile.ZipFile(src) as z:
        names = sorted(z.namelist())
        for venue in h["venues"]:
            for asset in [*h["assets"], h["reserved_asset"]]:
                files = [n for n in names if n.split("/")[-1].startswith(f"{venue}-{asset}-")]
                eng = native.StreamingEngine(HOUR, [float(x) for x in h["notionals"]], [h["horizon_steps"]], 20)
                seen: set[int] = set()
                q = {"empty": 0, "duplicate_ts": 0, "bad_values": 0, "raw_rows": 0, "regressions": 0}
                last = 0
                decimals = FINER_TICKS.get((venue, asset), HOURLY_DECIMALS[asset])
                for fn in files:
                    for line in io.TextIOWrapper(z.open(fn), "utf-8"):
                        o = json.loads(line)
                        q["raw_rows"] += 1
                        ts = int(dt.datetime.fromisoformat(o["timestamp"]).replace(tzinfo=dt.UTC).timestamp()) * 1_000_000
                        if ts in seen:
                            q["duplicate_ts"] += 1
                            continue
                        if ts < last:
                            q["regressions"] += 1
                            continue
                        seen.add(ts)
                        last = ts
                        if not o["bid"] or not o["ask"]:
                            q["empty"] += 1
                            continue
                        px = np.array([l["price"] for s in ("bid", "ask") for l in o[s]], float).round(decimals)
                        qty = np.array([l["volume"] for s in ("bid", "ask") for l in o[s]], float)
                        if not (np.isfinite(px).all() and np.isfinite(qty).all() and (px > 0).all() and (qty >= 0).all()):
                            q["bad_values"] += 1
                            continue
                        side = np.r_[np.zeros(len(o["bid"]), np.uint8), np.ones(len(o["ask"]), np.uint8)]
                        eng.on_events(np.full(len(px), ts - 1, np.int64), np.ones(len(px), np.uint8), side, px, qty)
                        eng.end_snapshot()
                        eng.advance_to(ts)
                r = eng.take()
                r["feature_names"], r["stats"] = eng.feature_names, eng.stats
                drop = ("ofi_", "log_trades_", "flow_", "log_updates_", "staleness_s")
                keep = [i for i, n in enumerate(r["feature_names"]) if not n.startswith(drop)]
                r["features"] = r["features"][:, keep]
                r["feature_names"] = [r["feature_names"][i] for i in keep]
                rec = write_session(out, f"{venue}_{asset}", "2022", r, h["notionals"], [h["horizon_steps"]], False)
                report.append(rec | q | {"split": "reserved" if asset == h["reserved_asset"] else "chronological"})
    return report
