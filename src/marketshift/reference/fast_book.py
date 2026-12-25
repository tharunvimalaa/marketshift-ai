"""A reasonable pure-Python book: sorted price lists with bisect, best level at the end. Used as the fair Python
baseline in benchmarks (the reference engine is deliberately naive and would exaggerate native speedups)."""
from __future__ import annotations

from bisect import bisect_left


class FastBook:
    def __init__(self) -> None:
        self.qty: tuple[dict[float, float], dict[float, float]] = ({}, {})
        self.keys: tuple[list[float], list[float]] = ([], [])  # bids ascending; asks as negated prices ascending
        self.in_snapshot = False
        self.ready = False

    def apply(self, kind: int, side: int, price: float, qty: float) -> None:
        if kind == 1:
            if not self.in_snapshot:
                for x in (*self.qty, *self.keys):
                    x.clear()
                self.in_snapshot = self.ready = True
        elif not self.ready:
            return
        else:
            self.in_snapshot = False
        d, k = self.qty[side], self.keys[side]
        key = -price if side else price
        if qty > 0:
            if price not in d:
                k.insert(bisect_left(k, key), key)
            d[price] = qty
        elif d.pop(price, None) is not None:
            del k[bisect_left(k, key)]

    def best(self) -> tuple[float, float] | None:
        return (self.keys[0][-1], -self.keys[1][-1]) if self.keys[0] and self.keys[1] else None
