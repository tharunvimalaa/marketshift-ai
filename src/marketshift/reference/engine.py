"""Straightforward Python reference for the native engine.

Written from the formulas in docs/mathematics.md, not from the C++: the book is a pair of dicts sorted on
demand, and every window is recomputed from full history. Slow on purpose; used for parity tests and as the
baseline in the C++/Python benchmark.
"""
from __future__ import annotations

import math
from collections.abc import Iterable

import numpy as np

UPDATE, SNAPSHOT, TRADE = 0, 1, 2
NAN = float("nan")


class RefBook:
    def __init__(self) -> None:
        self.sides: tuple[dict[float, float], dict[float, float]] = ({}, {})
        self.ready = self.in_snapshot = False

    def apply(self, kind: int, side: int, price: float, qty: float) -> bool:
        if kind == SNAPSHOT:
            if not self.in_snapshot:
                self.sides[0].clear()
                self.sides[1].clear()
                self.in_snapshot = self.ready = True
        elif not self.ready:
            return False
        else:
            self.in_snapshot = False
        if qty > 0:
            self.sides[side][price] = qty
        else:
            self.sides[side].pop(price, None)
        return True

    def best(self) -> tuple[float, float, float, float] | None:
        """(bid, bid_qty, ask, ask_qty) or None when the book is unusable."""
        b, a = self.sides
        if not self.ready or self.in_snapshot or not b or not a:
            return None
        bp, ap = max(b), min(a)
        return (bp, b[bp], ap, a[ap]) if bp < ap else None

    def levels(self, side: int) -> list[tuple[float, float]]:
        return sorted(self.sides[side].items(), reverse=side == 0)


def ref_cost(book: RefBook, taker: int, qty: float) -> float:
    """Visible-book cost in bps of buying (0) or selling (1) qty."""
    top = book.best()
    if top is None or qty <= 0:
        return NAN
    mid, left, paid = (top[0] + top[2]) / 2, qty, 0.0
    for p, q in book.levels(1 - taker):
        take = min(q, left)
        paid += p * take
        left -= take
        if left <= 1e-12:
            return 1e4 * (1 if taker == 0 else -1) * (paid / qty - mid) / mid
    return NAN


def _slog(x: float) -> float:
    return math.copysign(math.log1p(abs(x)), x)


def _plog(x: float) -> float:
    return NAN if math.isnan(x) else math.log(max(x, 1e-4))


def run_reference(events: Iterable[tuple[int, int, int, float, float]], sample_us: int = 1_000_000,
                  notionals: tuple[float, ...] = (10_000, 100_000, 500_000), horizons: tuple[int, ...] = (5, 30, 60),
                  end: int | None = None) -> dict[str, np.ndarray]:
    """events: (receipt_us, kind, side, price, qty). Returns ts, valid, features, mid, cost, matured."""
    book = RefBook()
    hist: dict[str, list] = {k: [] for k in ("lm", "r1", "ofi", "flow", "ntr", "spread", "depth")}
    costs: list[list[float]] = []
    rows: list[tuple] = []
    mids: list[float] = []
    prev = None
    acc = {"ofi": 0.0, "buy": 0.0, "sell": 0.0, "trades": 0, "updates": 0}
    grid = 0
    last_book = 0

    def window(key: str, n: int) -> np.ndarray:
        return np.asarray(hist[key][-n:], dtype=float)

    def emit(t: int) -> None:
        top = book.best()
        if t - last_book > 10_000_000:
            top = None
        if top is None:
            mids.append(NAN)
            rows.append((t, 0, None, NAN, [NAN] * (2 * len(notionals)), [NAN] * (2 * len(notionals) * len(horizons))))
            return
        bp, bq, ap, aq = top
        mid = (bp + ap) / 2
        mids.append(mid)
        spread = 1e4 * (ap - bp) / mid
        cost = [ref_cost(book, s, round(n / mid, 8)) for n in notionals for s in (0, 1)]
        matured = []
        for h in horizons:
            m0 = mids[-1 - h] if len(mids) > h else NAN
            matured += [NAN if math.isnan(m0) else ref_cost(book, s, round(n / m0, 8)) for n in notionals for s in (0, 1)]
        lm = math.log(mid)
        r1 = 1e4 * (lm - hist["lm"][-1]) if hist["lm"] else 0.0
        hist["lm"].append(lm)
        hist["r1"].append(r1)
        for k, x in (("ofi", acc["ofi"]), ("flow", acc["buy"] - acc["sell"]), ("ntr", acc["trades"]), ("spread", spread),
                     ("depth", (bq + aq) / 2)):
            hist[k].append(x)
        costs.append(cost)
        lv = (book.levels(0), book.levels(1))

        def ret(n: int) -> float:
            return 1e4 * (lm - hist["lm"][max(0, len(hist["lm"]) - 1 - n)])

        def dq(s: int, k: int) -> float:
            return sum(q for _, q in lv[s][:k])

        def usd(s: int, bps: float) -> float:
            sg = -1 if s == 0 else 1
            return sum(p * q for p, q in lv[s] if 1e4 * sg * (p - mid) / mid <= bps)

        rs = np.asarray(hist["r1"][1:], dtype=float)  # the first return has no predecessor
        dn = window("depth", 60).mean() + 1e-12
        f = [_plog(spread), (bq - aq) / (bq + aq + 1e-12), 1e4 * ((ap * bq + bp * aq) / (bq + aq + 1e-12) - mid) / mid,
             r1, ret(5), ret(30), ret(300)]
        f += [(dq(0, k) - dq(1, k)) / (dq(0, k) + dq(1, k) + 1e-12) for k in (5, 10, 25)]
        f += [math.log1p(usd(s, b)) for s in (0, 1) for b in (1, 5, 10, 25)]
        f += [bq / (dq(0, 10) + 1e-12), aq / (dq(1, 10) + 1e-12)]
        f += [_slog(window("ofi", n).sum() / dn) for n in (1, 10, 60)]
        f += [math.log1p(acc["trades"]), math.log1p(window("ntr", 60).sum())]
        f += [_slog(window("flow", n).sum() / 1e3) for n in (1, 10, 60)]
        f += [0.5 * math.log((np.mean(rs[-n:] ** 2) if len(rs) else 0.0) + 1e-4) for n in (10, 60, 300)]
        v = np.mean(rs[-60:] ** 2) if len(rs) else 0.0
        lagged = np.asarray(hist["r1"][:-1], dtype=float)
        f.append(float(np.clip(np.mean((rs * lagged)[-60:]) / v, -1, 1)) if v > 1e-9 else 0.0)
        s60 = window("spread", 60)
        f += [_plog(spread) - _plog(s60.mean()), s60.std() / (s60.mean() + 1e-6), math.log1p(acc["updates"]), (t - last_book) * 1e-6]
        phase = 2 * math.pi * ((t / 1e6) % 86_400) / 86_400
        f += [math.sin(phase), math.cos(phase)]
        f += [_plog(c) for c in cost]
        arr = np.asarray(costs, dtype=float)
        for n in (60, 300):
            for c in range(arr.shape[1]):
                col = arr[:, c]
                col = col[~np.isnan(col)][-n:]  # unfillable samples are skipped, not counted as zero
                f.append(_plog(col.mean()) if len(col) else NAN)
        rows.append((t, 1, f, mid, cost, matured))

    for ts, kind, side, price, qty in events:
        if grid == 0:
            grid = (ts // sample_us + 1) * sample_us
        while grid < ts:
            emit(grid)
            acc.update(ofi=0.0, buy=0.0, sell=0.0, trades=0, updates=0)
            grid += sample_us
        if kind == TRADE:
            acc["buy" if side == 0 else "sell"] += price * qty
            acc["trades"] += 1
            continue
        if not book.apply(kind, side, price, qty):
            continue
        acc["updates"] += 1
        last_book = ts
        top = book.best()
        if top and prev:
            bp, bq, ap, aq = top
            pb, pbq, pa, paq = prev
            acc["ofi"] += (bq if bp >= pb else 0) - (pbq if bp <= pb else 0) - (aq if ap <= pa else 0) + (paq if ap >= pa else 0)
        prev = top
    if end is not None:
        while grid <= end:
            emit(grid)
            acc.update(ofi=0.0, buy=0.0, sell=0.0, trades=0, updates=0)
            grid += sample_us
    nf = next((len(r[2]) for r in rows if r[2] is not None), 0)
    return {"ts": np.array([r[0] for r in rows], dtype=np.int64), "valid": np.array([r[1] for r in rows], dtype=np.uint8),
            "features": np.array([r[2] if r[2] is not None else [NAN] * nf for r in rows], dtype=float).reshape(len(rows), nf),
            "mid": np.array([r[3] for r in rows]),
            "cost": np.array([r[4] for r in rows]).reshape(len(rows), len(notionals), 2),
            "matured": np.array([r[5] for r in rows]).reshape(len(rows), len(horizons), len(notionals), 2)}
