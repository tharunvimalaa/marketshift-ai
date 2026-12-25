"""Conformal calibration of quantile forecasts, in log-cost space and per target.

Two scores per forecast, E_lo = log lo - log y and E_hi = log y - log hi, each corrected at alpha/2 (the
asymmetric variant of Romano, Patterson & Candes, 2019). One shared correction would let a miss below the
interval multiply the upper bound. Working in logs is valid because the transform is monotone; the correction is
then multiplicative in bps and cannot make a cost negative. Online methods (Gibbs & Candes 2021, 2024) receive an outcome only `delay` decisions after the
forecast was issued, through an explicit pending queue. The published ACI guarantee is for immediate feedback;
with delay we claim only what we measure.
"""
from __future__ import annotations

import math
from bisect import bisect_left, insort
from collections import deque
from dataclasses import dataclass, field

import numpy as np

FLOOR = 1e-4
POOLED = "*"
CAP = 0.25  # largest miss rate per tail


def seeds(s: np.ndarray, stream: np.ndarray, ts: np.ndarray, window: int = 1000) -> dict[str, np.ndarray]:
    """Latest calibration scores of every stream, oldest first, plus a time-interleaved pool for unseen streams."""
    order = np.argsort(ts, kind="stable")
    out = {str(k): s[order[stream[order] == k]][-window:] for k in np.unique(stream)}
    return out | {POOLED: s[order][-window:]}


def scores(y: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Conformity scores N x T x 2 (lower tail, upper tail); NaN where the target is missing. y: N x T, q: N x T x 3."""
    ly = np.log(np.maximum(y, FLOOR))
    return np.stack([np.log(q[..., 0]) - ly, ly - np.log(q[..., 2])], -1)


def conformal_quantile(sorted_scores: list[float] | np.ndarray, alpha: float) -> float:
    """k-th smallest score with k = ceil((1-alpha)(n+1)). Infinite when n is too small for the level."""
    n = len(sorted_scores)
    k = math.ceil((1 - alpha) * (n + 1) - 1e-12)
    if k > n:
        return math.inf
    return float(sorted_scores[max(k, 1) - 1])


def apply(q: np.ndarray, shift: np.ndarray) -> np.ndarray:
    """Widens (or narrows) intervals by `shift` (... x 2: lower, upper) in log space, never past the median."""
    out = q.copy()
    e = np.exp(np.minimum(shift, 50.0))
    out[..., 0] = np.minimum(q[..., 0] / e[..., 0], q[..., 1])
    out[..., 2] = np.maximum(q[..., 2] * e[..., 1], q[..., 1])
    return out


@dataclass
class StaticCQR:
    alpha: float = 0.1
    shift: np.ndarray = field(default_factory=lambda: np.empty(0))

    def fit(self, y: np.ndarray, q: np.ndarray) -> StaticCQR:
        s = scores(y, q)
        self.shift = np.array([[conformal_quantile(np.sort(s[np.isfinite(s[:, j, k]), j, k]), self.alpha / 2) for k in (0, 1)]
                               for j in range(s.shape[1])])
        return self

    def predict(self, q: np.ndarray) -> np.ndarray:
        return apply(q, np.broadcast_to(self.shift, (*q.shape[:2], 2)))


class OnlineCalibrator:
    """Online calibrator for one tail of one target; `alpha` is the miss rate of that tail.

    issue() returns the shift for a forecast made now; observe() feeds back a matured score. Methods:
      rolling : level fixed at alpha, score window rolls
      aci     : alpha_{t+1} = alpha_t + gamma (alpha - err_t), evaluated on the rolling window
      dtaci   : exponentially reweighted ACI experts over a grid of gammas (Algorithm 2 of the JMLR paper)
    alpha_t is clipped to [1/(n+1), CAP] so intervals stay finite; clipping departs from the published analysis.
    """

    GAMMAS = (0.001, 0.002, 0.004, 0.008, 0.016, 0.032, 0.064, 0.128)

    def __init__(self, method: str, init: np.ndarray, alpha: float = 0.05, window: int = 1000, gamma: float = 0.005) -> None:
        if method not in ("rolling", "aci", "dtaci"):
            raise ValueError(method)
        self.method, self.alpha, self.window = method, alpha, window
        self.fifo = deque(init[np.isfinite(init)][-window:].tolist())
        self.sorted = sorted(self.fifo)
        self.gammas = np.array([gamma] if method == "aci" else self.GAMMAS)
        self.levels = np.full(len(self.gammas), alpha)
        self.w = np.ones(len(self.gammas))
        k, a = len(self.gammas), alpha
        self.sigma = 1 / 1000
        interval = 500
        self.eta = math.sqrt(3 / interval) * math.sqrt((math.log(interval * k) + 2) / ((1 - a) ** 2 * a**3 + a**2 * (1 - a) ** 3))

    def level(self) -> float:
        if self.method == "rolling":
            return self.alpha
        if self.method == "aci":
            return float(self.levels[0])
        return float((self.w * self.levels).sum() / self.w.sum())

    def issue(self) -> float:
        lo = 1 / (len(self.sorted) + 1)
        return conformal_quantile(self.sorted, min(max(self.level(), lo + 1e-9), CAP)) if self.sorted else 0.0

    def observe(self, score: float, issued_shift: float) -> None:
        """score: realised conformity score; issued_shift: the shift used when that forecast was made."""
        if self.method == "aci":
            self.levels += self.gammas * (self.alpha - float(score > issued_shift))
            np.clip(self.levels, 0.0, CAP, out=self.levels)
        elif self.method == "dtaci":
            n = len(self.sorted)
            beta = (n + 1 - bisect_left(self.sorted, score)) / (n + 1)  # largest level whose interval still covers
            d = beta - self.levels
            loss = self.alpha * d - np.minimum(0.0, d)
            w = self.w * np.exp(-self.eta * loss)
            self.w = (1 - self.sigma) * w + self.sigma * w.sum() / len(w)
            self.w /= self.w.sum()
            self.levels = np.clip(self.levels + self.gammas * (self.alpha - (beta < self.levels)), 0.0, CAP)
        insort(self.sorted, score)
        self.fifo.append(score)
        if len(self.fifo) > self.window:
            self.sorted.pop(bisect_left(self.sorted, self.fifo.popleft()))


def run_online(method: str, y: np.ndarray, q: np.ndarray, ts: np.ndarray, stream: np.ndarray, horizon_us: int,
               init: dict[str, np.ndarray], **kw: float) -> tuple[np.ndarray, np.ndarray]:
    """Calibrates forecasts sequentially. stream: id of the independent sequence each row belongs to (rows of a
    stream must be time-ordered). init: time-ordered calibration scores (n x T x 2) per stream id; ids without their
    own history use init[POOLED]. Returns (calibrated q, level per row, target and tail).

    A score is released only when ts_issue + horizon <= ts_now, i.e. once its outcome is observable.
    """
    s = scores(y, q)
    shift, level = np.zeros(s.shape), np.zeros(s.shape)
    for k in np.unique(stream):
        rows = np.flatnonzero(stream == k)
        if (np.diff(ts[rows]) <= 0).any():
            raise ValueError("stream rows must be strictly time-ordered")
        t = ts[rows].tolist()
        seed = init[str(k)] if str(k) in init else init[POOLED]
        for j, side in np.ndindex(s.shape[1:]):
            cal = OnlineCalibrator(method, seed[:, j, side], **kw)
            pending: deque[tuple[int, float, float]] = deque()
            sj = s[rows, j, side].tolist()
            for i, now in enumerate(t):
                while pending and pending[0][0] <= now:
                    _, sc, issued = pending.popleft()
                    cal.observe(sc, issued)
                e = cal.issue()
                shift[rows[i], j, side], level[rows[i], j, side] = e, cal.level()
                if sj[i] == sj[i]:  # unfillable outcomes give no feedback
                    pending.append((now + horizon_us, sj[i], e))
    return apply(q, shift), level
