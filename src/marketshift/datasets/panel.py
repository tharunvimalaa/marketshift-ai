"""Loads prepared sessions and enumerates leakage-safe decision points."""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import polars as pl

from marketshift.config import ROOT
from marketshift.preprocessing.sessions import target_names


@dataclass
class Session:
    """A contiguous feature grid for one venue/asset/day. `rows` are the admissible decision rows."""

    key: str
    asset: str
    date: str
    ts: np.ndarray
    valid: np.ndarray
    X: np.ndarray          # n x F, float32, may contain NaN
    mid: np.ndarray
    cost: np.ndarray       # n x T, bps
    rows: np.ndarray = field(default_factory=lambda: np.empty(0, np.int64))


@dataclass
class Panel:
    """Decision points of one split. Context windows are index ranges into `sessions`, never copied."""

    split: str
    features: list[str]
    targets: list[str]
    context: int
    horizon: int
    sessions: list[Session]
    y: np.ndarray          # N x T, NaN where the recorded depth could not fill the order
    sid: np.ndarray        # N, session index
    row: np.ndarray        # N, row inside the session

    def __len__(self) -> int:
        return len(self.sid)

    @property
    def ts(self) -> np.ndarray:
        return self._gather("ts")

    @property
    def cost_now(self) -> np.ndarray:
        return self._gather("cost")

    @property
    def asset(self) -> np.ndarray:
        return np.array([s.asset for s in self.sessions])[self.sid]

    @property
    def last(self) -> np.ndarray:
        """Feature row at decision time."""
        return self._gather("X")

    def _gather(self, name: str) -> np.ndarray:
        out = [getattr(s, name)[self.row[self.sid == i]] for i, s in enumerate(self.sessions)]
        return np.concatenate(out) if out else np.empty(0)

    def windows(self, idx: np.ndarray) -> np.ndarray:
        """len(idx) x context x F, oldest first."""
        out = np.empty((len(idx), self.context, len(self.features)), np.float32)
        off = np.arange(-self.context + 1, 1)
        for i, s in enumerate(self.sessions):
            m = np.flatnonzero(self.sid[idx] == i)
            if len(m):
                out[m] = s.X[self.row[idx[m]][:, None] + off]
        return out

    def subset(self, mask: np.ndarray) -> Panel:
        return Panel(self.split, self.features, self.targets, self.context, self.horizon, self.sessions,
                     self.y[mask], self.sid[mask], self.row[mask])


def admissible_rows(valid: np.ndarray, ts: np.ndarray, context: int, horizon: int, step_us: int, stride: int,
                    lo: int | None = None, hi: int | None = None) -> np.ndarray:
    """Rows whose whole context and target state are valid and inside [lo, hi).

    Requiring the context start >= lo and the target time < hi purges any window or label that would straddle a
    split boundary.
    """
    n = len(ts)
    c = np.concatenate([[0], np.cumsum(valid.astype(np.int64))])
    t = np.arange(context - 1, n - horizon)
    if len(t) == 0:
        return t
    ok = (c[t + 1] - c[t + 1 - context]) == context
    ok &= valid[t + horizon]
    ok &= ts[t + horizon] - ts[t - context + 1] == (horizon + context - 1) * step_us  # contiguous grid
    ok &= (ts[t] // step_us) % stride == 0
    if lo is not None:
        ok &= ts[t - context + 1] >= lo
    if hi is not None:
        ok &= ts[t + horizon] < hi
    return t[ok]


def _us(d: Any) -> int:
    d = dt.date.fromisoformat(str(d))
    return int(dt.datetime(d.year, d.month, d.day, tzinfo=dt.UTC).timestamp()) * 1_000_000


def _load(root: Any, key: str, date: str, horizon: int, targets: list[str]) -> tuple[Session, np.ndarray, list[str]]:
    f = pl.read_parquet(root / "features" / key / f"{date}.parquet")
    t = pl.read_parquet(root / "targets" / key / f"{date}.parquet", columns=["ts"] + [f"y{horizon}_{x}" for x in targets])
    if not (f["ts"] == t["ts"]).all():
        raise ValueError(f"feature/target grid mismatch in {key}/{date}")
    names = [c[2:] for c in f.columns if c.startswith("f_")]
    s = Session(key, key.split("_")[1], date, f["ts"].to_numpy(), f["valid"].to_numpy(),
                f.select([f"f_{n}" for n in names]).to_numpy().astype(np.float32), f["mid"].to_numpy(),
                f.select([f"cost_{x}" for x in targets]).to_numpy())
    return s, t.drop("ts").to_numpy(), names


def load_panel(cfg: dict[str, Any], dataset: str, split: str, *, reserved: bool = False, horizon: int | None = None,
               context: int | None = None, stride: int | None = None, root_name: str | None = None) -> Panel:
    """dataset: 'hf' or 'hourly'. reserved=True selects the held-out asset (never mixed with the others)."""
    c = cfg[dataset]
    root = ROOT / cfg["paths"]["features"] / (root_name or dataset)
    targets = target_names(c["notionals"])
    context = context or c["context"]
    if dataset == "hf":
        h, step, stride = horizon or c["horizon_s"], c["sample_us"], stride or c["stride"]
        assets = [c["reserved_asset"]] if reserved else c["assets"]
        days = (c["reserved_splits"] if reserved else c["splits"])[split]
        jobs = [(f"{c['exchange']}_{a}", str(d), None, None) for d in days for a in assets]
    else:
        h, step, stride = horizon or c["horizon_steps"], 3_600_000_000, 1
        lo, hi = (_us(x) for x in c["splits"][split])
        assets = [c["reserved_asset"]] if reserved else c["assets"]
        jobs = [(f"{v}_{a}", "2022", lo, hi) for v in c["venues"] for a in assets]
    sessions, ys, sid, rows, names = [], [], [], [], []
    for key, date, lo, hi in jobs:
        if not (root / "targets" / key / f"{date}.parquet").exists():
            print(f"warning: {split} session {key}/{date} is not prepared; skipping")
            continue
        s, y, names = _load(root, key, date, h, targets)
        s.rows = admissible_rows(s.valid, s.ts, context, h, step, stride, lo, hi)
        sid.append(np.full(len(s.rows), len(sessions)))
        sessions.append(s)
        rows.append(s.rows)
        ys.append(y[s.rows])
    if not sessions:
        raise FileNotFoundError(f"no prepared sessions for {dataset}/{split}; run `make download prepare`")
    return Panel(split, names, targets, context, h, sessions, np.concatenate(ys), np.concatenate(sid), np.concatenate(rows))


def tabular(p: Panel) -> tuple[np.ndarray, list[str]]:
    """Context window summarised for tabular models: last value, context mean, and change over half the context."""
    out = []
    for i, s in enumerate(p.sessions):
        r = p.row[p.sid == i]
        X = s.X
        nan = np.isnan(X)
        c = np.concatenate([np.zeros((1, X.shape[1])), np.cumsum(np.where(nan, 0, X), 0, dtype=np.float64)])
        k = np.concatenate([np.zeros((1, X.shape[1])), np.cumsum(~nan, 0)])
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = (c[r + 1] - c[r + 1 - p.context]) / (k[r + 1] - k[r + 1 - p.context])
        out.append(np.concatenate([X[r], mean.astype(np.float32), X[r] - X[r - p.context // 2]], 1))
    names = [*p.features, *(f"mean_{f}" for f in p.features), *(f"chg_{f}" for f in p.features)]
    return np.concatenate(out), names
