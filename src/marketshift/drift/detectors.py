"""Interpretable shift detection, market regimes and abstention. Every threshold comes from train/calibration data."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from marketshift.datasets.panel import Panel

DRIFT_FEATURES = ("log_spread_bps", "log_rv_60", "log_rv_300", "log_usd_bid_10bps", "log_usd_ask_10bps", "spread_cv_60", "log_trades_60")


def _cols(p: Panel, names: tuple[str, ...]) -> np.ndarray:
    keep = [p.features.index(n) for n in names if n in p.features]
    return np.nan_to_num(p.last[:, keep].astype(np.float64))


@dataclass
class DriftDetector:
    """Mahalanobis distance to the training distribution of a few market-state features."""

    mu: np.ndarray
    prec: np.ndarray
    threshold: float = np.inf

    @classmethod
    def fit(cls, train: Panel, calib: Panel, q: float = 0.99) -> DriftDetector:
        X = _cols(train, DRIFT_FEATURES)
        d = cls(X.mean(0), np.linalg.inv(np.cov(X.T) + 1e-6 * np.eye(X.shape[1])))
        d.threshold = float(np.quantile(d.score(calib), q))
        return d

    def score(self, p: Panel) -> np.ndarray:
        z = _cols(p, DRIFT_FEATURES) - self.mu
        return np.sqrt(np.einsum("ij,jk,ik->i", z, self.prec, z) / z.shape[1])


REGIMES = {"volatility": "log_rv_300", "spread": "log_spread_bps", "depth": "log_usd_ask_10bps"}


def regime_edges(train: Panel) -> dict[str, list[float]]:
    return {k: np.nanquantile(train.last[:, train.features.index(f)], [1 / 3, 2 / 3]).tolist() for k, f in REGIMES.items()}


def regimes(p: Panel, edges: dict[str, list[float]]) -> dict[str, np.ndarray]:
    """0 low, 1 mid, 2 high relative to training terciles."""
    return {k: np.searchsorted(edges[k], p.last[:, p.features.index(f)]) for k, f in REGIMES.items()}


def psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Population stability index over training deciles."""
    e = np.unique(np.nanquantile(expected, np.linspace(0, 1, bins + 1)[1:-1]))
    a = np.bincount(np.searchsorted(e, expected[np.isfinite(expected)]), minlength=len(e) + 1).astype(float)
    b = np.bincount(np.searchsorted(e, actual[np.isfinite(actual)]), minlength=len(e) + 1).astype(float)
    a, b = np.maximum(a / a.sum(), 1e-4), np.maximum(b / b.sum(), 1e-4)
    return float(((b - a) * np.log(b / a)).sum())


@dataclass
class Abstainer:
    """Flags forecasts whose relative interval width or market state is unusual compared with calibration data."""

    width_max: np.ndarray  # per target, log units
    drift_max: float

    @staticmethod
    def width(q: np.ndarray) -> np.ndarray:
        return np.log(q[..., 2]) - np.log(q[..., 0])

    @classmethod
    def fit(cls, q_calib: np.ndarray, drift: DriftDetector, level: float = 0.95) -> Abstainer:
        return cls(np.quantile(cls.width(q_calib), level, axis=0), drift.threshold)

    def reasons(self, q: np.ndarray, drift_score: np.ndarray) -> np.ndarray:
        """Bit mask per row/target: 1 = interval too wide, 2 = unusual market state."""
        return (self.width(q) > self.width_max).astype(np.uint8) + 2 * (drift_score > self.drift_max)[:, None].astype(np.uint8)


def risk_coverage(err: np.ndarray, uncertainty: np.ndarray, points: int = 20) -> list[dict[str, float]]:
    """Mean error among the most confident fraction of forecasts."""
    m = np.isfinite(err) & np.isfinite(uncertainty)
    e = err[m][np.argsort(uncertainty[m], kind="stable")]
    c = np.cumsum(e) / np.arange(1, len(e) + 1)
    return [{"retained": f, "error": float(c[max(1, int(f * len(e))) - 1])} for f in np.linspace(1 / points, 1, points)]
