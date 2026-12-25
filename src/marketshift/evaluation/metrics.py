"""Forecast metrics. Quantile arrays are N x T x 3 (0.05, 0.50, 0.95) in basis points; NaN targets are masked."""
from __future__ import annotations

from typing import Any

import numpy as np

QUANTILES = (0.05, 0.5, 0.95)


def pinball(y: np.ndarray, q: np.ndarray, taus: tuple[float, ...] = QUANTILES) -> np.ndarray:
    """Per-observation pinball loss averaged over quantiles, same shape as y (NaN kept)."""
    d = y[..., None] - q
    t = np.asarray(taus)
    return np.maximum(t * d, (t - 1) * d).mean(-1)


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.corrcoef(a, b)[0, 1]) if len(a) > 2 and a.std() > 0 and b.std() > 0 else float("nan")


def cell_metrics(y: np.ndarray, q: np.ndarray) -> dict[str, float]:
    m = np.isfinite(y)
    y, q = y[m], q[m]
    if len(y) == 0:
        return {"n": 0}
    e = y - q[:, 1]
    return {"n": len(y), "pinball": float(pinball(y, q).mean()), "mae": float(np.abs(e).mean()),
            "rmse": float(np.sqrt((e**2).mean())), "corr": _corr(y, q[:, 1]),
            "coverage": float(((y >= q[:, 0]) & (y <= q[:, 2])).mean()), "width": float((q[:, 2] - q[:, 0]).mean()),
            "bias": float(e.mean())}


def summarize(y: np.ndarray, q: np.ndarray, asset: np.ndarray, targets: list[str]) -> dict[str, Any]:
    """Primary metric = pinball averaged with equal weight over (asset, size, side) cells, so that no asset or
    order size dominates through its sample count."""
    cells = {f"{a}|{t}": cell_metrics(y[asset == a, i], q[asset == a, i]) for a in np.unique(asset) for i, t in enumerate(targets)}
    good = [c for c in cells.values() if c["n"]]
    return {k: float(np.nanmean([c[k] for c in good])) for k in ("pinball", "mae", "rmse", "corr", "coverage", "width")} | {
        "n": int(sum(c["n"] for c in good)), "missing_targets": int(np.isnan(y).sum()), "cells": cells}


def cell_mean_loss(loss: np.ndarray, cell: np.ndarray, n_cells: int) -> float:
    s = np.bincount(cell, loss, n_cells)
    c = np.bincount(cell, minlength=n_cells)
    return float((s[c > 0] / c[c > 0]).mean())


def block_bootstrap(loss_a: np.ndarray, loss_b: np.ndarray, asset: np.ndarray, block: np.ndarray, reps: int = 1000,
                    seed: int = 0) -> dict[str, float]:
    """Paired comparison of the primary metric (a - b) resampling whole blocks (for example session-hours).

    losses are N x T. Overlapping decisions inside a block stay together, so serial dependence inside a block is
    respected; dependence between blocks is not, and with few sessions the interval understates day-to-day risk.
    """
    both = np.isfinite(loss_a) & np.isfinite(loss_b)
    _, b = np.unique(block, return_inverse=True)
    _, a = np.unique(asset, return_inverse=True)
    nb, t = b.max() + 1, loss_a.shape[1]
    nc = (a.max() + 1) * t
    sums = np.zeros((3, nb, nc))
    for j in range(t):
        m = both[:, j]
        cell = a[m] * t + j
        for k, w in enumerate((loss_a[m, j], loss_b[m, j], np.ones(m.sum()))):
            np.add.at(sums[k], (b[m], cell), w)

    def stat(w: np.ndarray) -> tuple[float, float]:
        s = np.tensordot(w, sums, (0, 1))
        ok = s[2] > 0
        return (s[0][ok] / s[2][ok]).mean(), (s[1][ok] / s[2][ok]).mean()

    la, lb = stat(np.ones(nb))
    g = np.random.default_rng(seed)
    d = []
    for _ in range(reps):
        x, y = stat(np.bincount(g.integers(0, nb, nb), minlength=nb).astype(float))
        d.append((x - y, x / y - 1))
    dd = np.array(d)
    lo, hi = np.percentile(dd, [2.5, 97.5], axis=0)
    return {"a": la, "b": lb, "diff": la - lb, "diff_lo": float(lo[0]), "diff_hi": float(hi[0]), "rel": la / lb - 1,
            "rel_lo": float(lo[1]), "rel_hi": float(hi[1]), "blocks": int(nb)}
