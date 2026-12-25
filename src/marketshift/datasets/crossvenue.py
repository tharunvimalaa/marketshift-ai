"""Binance trade activity as extra inputs on the Coinbase one-second grid.

Binance publishes its own event time, not when we would have received the trade. A row at time T therefore uses only trades that
happened before T - 1 s: one-second bins [k, k+1) with k + 1 <= T - 1.
"""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
import polars as pl

from marketshift.datasets.panel import Panel, Session

DAY, DELAY_S = 86_400, 1
WINDOWS, RV_WINDOWS = (5, 30, 300), (60, 300)
MARKETS = ("futures", "spot")


def names() -> list[str]:
    per = [f"{k}_{w}" for k in ("ret", "logusd", "imb") for w in WINDOWS] + [f"logrv_{w}" for w in RV_WINDOWS] + ["gap"]
    return [f"bn_{m}_{x}" for m in MARKETS for x in per]


def read_trades(path: Path) -> pl.DataFrame:
    """id, price, qty, t (microseconds), sell. Files differ: some have no header; spot times are microseconds from 2025."""
    with zipfile.ZipFile(path) as z:
        raw = z.read(z.namelist()[0])
    df = pl.read_csv(io.BytesIO(raw), has_header=not raw[:1].isdigit(), infer_schema_length=1000)
    df = df.select(pl.nth(0).alias("id"), pl.nth(1).cast(pl.Float64).alias("price"), pl.nth(2).cast(pl.Float64).alias("qty"),
                   pl.nth(5).alias("t"), pl.nth(6).cast(pl.String).str.to_lowercase().eq("true").alias("sell"))
    return df.with_columns(pl.when(pl.col("t") < 10**14).then(pl.col("t") * 1000).otherwise(pl.col("t")).alias("t")).sort("t", "id")


def seconds(df: pl.DataFrame, day_us: int) -> np.ndarray:
    """86,400 x (last price, usd, signed usd); price is NaN in seconds without a trade."""
    g = (df.with_columns(((pl.col("t") - day_us) // 1_000_000).alias("s"), (pl.col("price") * pl.col("qty")).alias("usd")).filter(pl.col("s").is_between(0, DAY - 1))
         .group_by("s", maintain_order=True).agg(pl.col("price").last(), pl.col("usd").sum(),
                                                 (pl.col("usd") * pl.when(pl.col("sell")).then(-1.0).otherwise(1.0)).sum().alias("signed")))
    out = np.zeros((DAY, 3))
    out[:, 0] = np.nan
    out[g["s"].to_numpy()] = g.select("price", "usd", "signed").to_numpy()
    return out


def _ffill(x: np.ndarray) -> np.ndarray:
    i = np.maximum.accumulate(np.where(np.isnan(x), 0, np.arange(len(x))))
    return x[i]


def features(sec: np.ndarray, at: np.ndarray, mid: np.ndarray) -> np.ndarray:
    """Rows for grid seconds `at` (consecutive seconds of the day); `mid` is the Coinbase mid at the same rows."""
    lp = np.log(_ffill(sec[:, 0]))
    end = at - DELAY_S  # bins [0, end) are complete and old enough
    cum = np.concatenate([np.zeros((1, 2)), np.cumsum(sec[:, 1:], 0)])
    r2 = np.concatenate([[0.0, 0.0], np.cumsum(np.nan_to_num(np.diff(lp)) ** 2)])  # r2[k]: squared returns of bins < k

    def pick(a: np.ndarray, k: np.ndarray) -> np.ndarray:
        return np.where((k >= 0) & (k < len(a)), a[np.clip(k, 0, len(a) - 1)], np.nan)

    now = pick(lp, end - 1)
    rets, usd, imb = [], [], []
    for w in WINDOWS:
        ok = end - w >= 0
        v = pick(cum[:, 0], end) - pick(cum[:, 0], end - w)
        d = pick(cum[:, 1], end) - pick(cum[:, 1], end - w)
        rets.append(1e4 * (now - pick(lp, end - 1 - w)))
        usd.append(np.where(ok, np.log1p(v), np.nan))
        imb.append(np.where(ok, d / np.maximum(v, 1.0), np.nan))
    rv = [np.log(1e4 * np.sqrt(pick(r2, end) - pick(r2, end - w)) + 0.1) for w in RV_WINDOWS]
    with np.errstate(invalid="ignore", divide="ignore"):
        gap = 1e4 * (now - np.log(mid))
    ok = np.isfinite(gap)
    c, n = (np.concatenate([[0.0], np.cumsum(x)]) for x in (np.where(ok, gap, 0.0), ok))
    k = np.arange(1, len(gap) + 1)
    lo = np.maximum(k - 300, 0)
    cnt = n[k] - n[lo]
    gap = np.where(ok & (cnt >= 60), gap - (c[k] - c[lo]) / np.maximum(cnt, 1), np.nan)  # USDT/USD level removed
    return np.stack([*rets, *usd, *imb, *rv, gap], 1).astype(np.float32)


def extend(p: Panel, root: Path, symbols: dict[str, str]) -> Panel:
    """The same decision points with the Binance columns appended to every session."""
    out = []
    for s in p.sessions:
        day_us = int(np.datetime64(s.date, "us").astype(np.int64))
        at = (s.ts - day_us) // 1_000_000
        X = [features(np.load(root / m / symbols[s.asset] / f"{s.date}.npy"), at, s.mid) for m in MARKETS]
        out.append(Session(s.key, s.asset, s.date, s.ts, s.valid, np.concatenate([s.X, *X], 1), s.mid, s.cost, s.rows))
    return Panel(p.split, [*p.features, *names()], p.targets, p.context, p.horizon, out, p.y, p.sid, p.row)
