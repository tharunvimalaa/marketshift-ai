"""Statistical baselines and LightGBM. All work on log cost and return ordered bps quantiles.

Point baselines get prediction intervals from TRAINING residual quantiles per target, either multiplicative (log
residuals) or additive (bps residuals); validation decides which.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy.signal import lfilter

from marketshift.datasets.panel import Panel, tabular
from marketshift.evaluation.metrics import QUANTILES

FLOOR = 1e-4


def log_cost(c: np.ndarray) -> np.ndarray:
    return np.log(np.maximum(c, FLOOR))


def feature_col(p: Panel, name: str) -> np.ndarray:
    return p.last[:, p.features.index(name)].astype(float)


def reference(p: Panel) -> np.ndarray:
    """log trailing-60-sample mean cost per target: the anchor every learned model predicts relative to."""
    return np.stack([feature_col(p, f"log_cost60_{t}") for t in p.targets], 1)


def context_costs(p: Panel) -> np.ndarray:
    """N x context x T log costs over the context window."""
    out = np.empty((len(p), p.context, len(p.targets)))
    off = np.arange(-p.context + 1, 1)
    for i, s in enumerate(p.sessions):
        m = p.sid == i
        out[m] = log_cost(s.cost)[p.row[m][:, None] + off]
    return out


class PointBaseline:
    """center(p) plus train residual quantiles. Subclasses define fit_center/center in log space."""

    name = "base"
    additive = False

    def fit_center(self, p: Panel) -> None: ...

    def center(self, p: Panel) -> np.ndarray:
        raise NotImplementedError

    def fit(self, p: Panel) -> PointBaseline:
        self.fit_center(p)
        c = self.center(p)
        self.fallback = np.nanmedian(log_cost(p.y), 0)
        r = np.maximum(p.y, FLOOR) - np.exp(c) if self.additive else log_cost(p.y) - c
        self.offsets = np.nanquantile(r, QUANTILES, axis=0).T  # T x 3
        return self

    def predict(self, p: Panel) -> np.ndarray:
        c = self.center(p)
        c = np.where(np.isfinite(c), c, self.fallback)
        if self.additive:
            return np.maximum(np.exp(c)[..., None] + self.offsets, FLOOR)
        return np.exp(c[..., None] + self.offsets)


class Persistence(PointBaseline):
    name = "persistence"

    def center(self, p: Panel) -> np.ndarray:
        return log_cost(p.cost_now)


class RollingMean(PointBaseline):
    name = "rolling_mean"

    def center(self, p: Panel) -> np.ndarray:
        return reference(p)


class RollingMedian(PointBaseline):
    name = "rolling_median"

    def center(self, p: Panel) -> np.ndarray:
        return np.concatenate([np.nanmedian(context_costs(p.subset(ix)), 1) for ix in _chunks(len(p))])


class EMA(PointBaseline):
    name = "ema"

    def __init__(self, halflife: float) -> None:
        self.halflife = halflife

    def center(self, p: Panel) -> np.ndarray:
        w = 0.5 ** (np.arange(p.context)[::-1] / self.halflife)
        out = []
        for ix in _chunks(len(p)):
            c = context_costs(p.subset(ix))
            k = np.isfinite(c) * w[None, :, None]
            with np.errstate(invalid="ignore"):
                out.append(np.nansum(np.where(np.isfinite(c), c, 0) * k, 1) / k.sum(1))
        return np.concatenate(out)


class DecayedMean(PointBaseline):
    """Exponentially weighted mean of the costs themselves (not their logs) over the session so far."""

    name = "decayed_mean"

    def __init__(self, halflife: float) -> None:
        self.halflife = halflife

    def center(self, p: Panel) -> np.ndarray:
        d = 0.5 ** (1 / self.halflife)
        out = np.empty((len(p), len(p.targets)))
        for i, s in enumerate(p.sessions):
            ok = np.isfinite(s.cost)
            num, den = (lfilter([1.0], [1.0, -d], v, axis=0) for v in (np.where(ok, s.cost, 0.0), ok.astype(float)))
            with np.errstate(invalid="ignore", divide="ignore"):
                m = np.where(den > 1e-9, num / den, np.nan)
            out[p.sid == i] = m[p.row[p.sid == i]]
        return log_cost(out)


class Seasonal(PointBaseline):
    """Training-only median by asset and hour of day (UTC); unseen assets use the pooled hour profile."""

    name = "seasonal_median"

    def fit_center(self, p: Panel) -> None:
        y, h, a = log_cost(p.y), self._hour(p), np.array([s.key for s in p.sessions])[p.sid]
        self.table: dict[tuple[str, int], np.ndarray] = {}
        for hour in range(24):
            for key in [None, *np.unique(a)]:
                m = (h == hour) & ((a == key) if key else True)
                if m.any():
                    self.table[(key or "", hour)] = np.nanmedian(y[m], 0)

    @staticmethod
    def _hour(p: Panel) -> np.ndarray:
        return (p.ts // 3_600_000_000) % 24

    def center(self, p: Panel) -> np.ndarray:
        key = np.array([s.key for s in p.sessions])[p.sid]
        out = np.empty((len(p), len(p.targets)))
        for h in range(24):
            for k in np.unique(key):
                m = (self._hour(p) == h) & (key == k)
                out[m] = self.table.get((k, h), self.table.get(("", h), np.full(len(p.targets), np.nan)))
        return out


class Linear(PointBaseline):
    """Ridge regression of log(y / reference). columns=None uses all tabular features."""

    def __init__(self, name: str, alpha: float, columns: list[str] | None = None) -> None:
        self.name, self.alpha, self.columns = name, alpha, columns

    def _x(self, p: Panel) -> np.ndarray:
        X, names = tabular(p)
        if self.columns:
            X = X[:, [names.index(c) for c in self.columns]]
        return X.astype(np.float64)

    def fit_center(self, p: Panel) -> None:
        X = self._x(p)
        self.mu, self.sd = np.nanmean(X, 0), np.nanstd(X, 0) + 1e-9
        Z = self._z(X)
        z = log_cost(p.y) - reference(p)
        self.coef, self.icpt = np.zeros((Z.shape[1], z.shape[1])), np.zeros(z.shape[1])
        for j in range(z.shape[1]):
            m = np.isfinite(z[:, j])
            A, t = Z[m], z[m, j]
            self.icpt[j] = t.mean()
            G = A.T @ A
            G[np.diag_indices_from(G)] += self.alpha * len(t)
            self.coef[:, j] = np.linalg.solve(G, A.T @ (t - t.mean()))

    def _z(self, X: np.ndarray) -> np.ndarray:
        return np.nan_to_num(np.clip((X - self.mu) / self.sd, -8, 8))

    def center(self, p: Panel) -> np.ndarray:
        return reference(p) + self._z(self._x(p)) @ self.coef + self.icpt


def har(targets: list[str], alpha: float) -> Linear:
    """HAR-style autoregression: own cost now, over 60 and over 300 samples."""
    return Linear("har", alpha, [f"{p}{t}" for p in ("log_cost_", "log_cost60_", "log_cost300_") for t in targets])


class LGBMQuantile:
    """One booster per (target, quantile) on log(y / reference)."""

    name = "lightgbm"

    def __init__(self, params: dict[str, Any], seed: int = 0, drop: list[str] | None = None) -> None:
        self.params, self.seed, self.drop = params, seed, drop or []

    def _x(self, p: Panel) -> np.ndarray:
        X, names = tabular(p)
        keep = [i for i, n in enumerate(names) if not any(d in n for d in self.drop)]
        self.columns = [names[i] for i in keep]
        return X[:, keep]

    def fit(self, p: Panel, val: Panel | None = None, rounds: int = 2000, patience: int = 50) -> LGBMQuantile:
        import lightgbm as lgb

        X, z = self._x(p), log_cost(p.y) - reference(p)
        Xv = self._x(val) if val is not None else None
        zv = log_cost(val.y) - reference(val) if val is not None else None
        self.boosters, self.fallback = {}, np.nanmedian(log_cost(p.y), 0)
        base = {"verbosity": -1, "seed": self.seed, "deterministic": True, "force_row_wise": True, "objective": "quantile", "metric": "quantile"}
        for j, t in enumerate(p.targets):
            m = np.isfinite(z[:, j])
            d = lgb.Dataset(X[m], z[m, j], params={"max_bin": 127}, free_raw_data=True)
            mv = np.isfinite(zv[:, j]) if zv is not None else None
            for tau in QUANTILES:
                kw: dict[str, Any] = {}
                if Xv is not None:
                    kw = {"valid_sets": [lgb.Dataset(Xv[mv], zv[mv, j], reference=d)],
                          "callbacks": [lgb.early_stopping(patience, verbose=False)]}
                self.boosters[(j, tau)] = lgb.train({**base, **self.params, "alpha": tau}, d, rounds, **kw)
        self.best_iterations = {f"{p.targets[j]}@{tau}": b.current_iteration() if val is None else b.best_iteration
                                for (j, tau), b in self.boosters.items()}
        return self

    def predict(self, p: Panel) -> np.ndarray:
        X, ref = self._x(p), reference(p)
        ref = np.where(np.isfinite(ref), ref, self.fallback)
        z = np.stack([np.stack([self.boosters[(j, tau)].predict(X) for tau in QUANTILES], -1) for j in range(len(p.targets))], 1)
        return np.exp(ref[..., None] + np.sort(z, -1))


def _chunks(n: int, size: int = 100_000) -> list[np.ndarray]:
    return np.array_split(np.arange(n), max(1, -(-n // size)))
