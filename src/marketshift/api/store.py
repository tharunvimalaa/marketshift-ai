"""Read-only access to prepared sessions and result artifacts for one data mode."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from marketshift.config import ROOT, load_config
from marketshift.preprocessing.sessions import raw_file, target_names


class NotFound(Exception):
    """Requested data does not exist in this mode."""


class NotReady(Exception):
    """An artifact that must be produced first is missing."""


class Store:
    def __init__(self, profile: str, art: Path) -> None:
        self.cfg, self.art = load_config(profile), art
        self.hf = self.cfg["hf"]
        self.root = ROOT / self.cfg["paths"]["features"] / "hf"
        self.targets = target_names(self.hf["notionals"])
        self.horizon = int(self.hf["horizon_s"])
        self.frame = lru_cache(maxsize=6)(self._frame)
        self.books = lru_cache(maxsize=3)(self._books)
        self.forecasts = lru_cache(maxsize=6)(self._forecasts)
        self.trades = lru_cache(maxsize=3)(self._trades)

    # ---- sessions -------------------------------------------------------------------------------------------
    def split_of(self, asset: str, date: str) -> str | None:
        table = self.hf["reserved_splits"] if asset == self.hf["reserved_asset"] else self.hf["splits"]
        pre = "reserved_" if asset == self.hf["reserved_asset"] else ""
        return next((pre + s for s, ds in table.items() if date in map(str, ds)), None)

    def assets(self) -> list[dict[str, Any]]:
        out = []
        for a in [*self.hf["assets"], self.hf["reserved_asset"]]:
            d = self.root / "features" / f"{self.hf['exchange']}_{a}"
            days = sorted(f.stem for f in d.glob("*.parquet")) if d.exists() else []
            sess = []
            for day in days:
                split = self.split_of(a, day)
                sess.append({"date": day, "split": split, "has_forecast": bool(split) and self._pred_file(split) is not None})
            out.append({"id": a, "exchange": self.hf["exchange"], "reserved": a == self.hf["reserved_asset"], "sessions": sess})
        return out

    def _path(self, layer: str, asset: str, date: str) -> Path:
        if asset not in (*self.hf["assets"], self.hf["reserved_asset"]):
            raise NotFound(f"unknown instrument {asset}")
        known = {f.stem: f for f in (self.root / layer / f"{self.hf['exchange']}_{asset}").glob("*.parquet")}
        if date not in known:
            raise NotFound(f"no {layer} for {asset} on {date}")
        return known[date]

    def _frame(self, asset: str, date: str) -> pl.DataFrame:
        return pl.read_parquet(self._path("features", asset, date))

    def _books(self, asset: str, date: str) -> pl.DataFrame:
        return pl.read_parquet(self._path("books", asset, date))

    def labels(self, asset: str, date: str, col: str) -> np.ndarray:
        return pl.read_parquet(self._path("targets", asset, date), columns=[col])[col].to_numpy()

    def _trades(self, asset: str, date: str) -> pl.DataFrame:
        f = raw_file(self.cfg, "trades", date, asset)
        self._path("features", asset, date)  # validates both parameters before they are used in a path
        if not f.exists():
            raise NotFound("raw trades are not on disk")
        return pl.read_csv(f, columns=["local_timestamp", "side", "price", "amount"]).rename({"local_timestamp": "ts", "amount": "qty"}).sort("ts")

    # ---- forecasts ------------------------------------------------------------------------------------------
    def selection(self) -> dict[str, Any]:
        return self.json("selection_hf.json")

    def _pred_file(self, split: str) -> Path | None:
        try:
            f = self.art / "predictions/hf" / split / f"{self.selection()['deployed']}.npy"
        except NotReady:
            return None
        return f if f.exists() and (f.parent / "_truth.npz").exists() else None

    def _forecasts(self, asset: str, date: str) -> dict[str, np.ndarray]:
        split = self.split_of(asset, date)
        f = self._pred_file(split) if split else None
        if f is None:
            raise NotReady(f"no stored forecasts for {asset} on {date}; forecasts exist for calibration, test and forward sessions")
        with np.load(f.parent / "_truth.npz") as z:
            m = (z["asset"] == asset) & (z["date"] == date)
            out = {"ts": z["ts"][m]}
        cal = f.with_name(f.stem + ".calibrated.npy")
        raw = np.load(f, mmap_mode="r")[m].astype(float)
        out["raw"] = raw
        out["q"] = np.load(cal, mmap_mode="r")[m].astype(float) if cal.exists() else raw
        out["calibrated"] = np.array(cal.exists())
        return out

    # ---- artifacts ------------------------------------------------------------------------------------------
    def json(self, rel: str) -> Any:
        p = self.art / rel
        if not p.exists():
            step = next((v for k, v in {"selection": "export-onnx", "simulations": "simulate", "benchmarks": "benchmark",
                                        "data_quality": "prepare"}.items() if rel.startswith(k)), "evaluate")
            raise NotReady(f"{rel} has not been produced yet; run `make {step}`")
        return _read_json(p, p.stat().st_mtime_ns)

    def experiments(self) -> list[dict[str, Any]]:
        d = self.art / "experiments"
        return [_read_json(f, f.stat().st_mtime_ns) for f in sorted(d.glob("*.json"))] if d.exists() else []


@lru_cache(maxsize=256)
def _read_json(p: Path, _mtime: int) -> Any:
    return json.loads(p.read_text())
