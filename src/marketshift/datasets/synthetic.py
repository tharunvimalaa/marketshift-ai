"""Deterministic SYNTHETIC order-flow generator for tests and the demo. Never a source of research results."""
from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np

T0 = 1_700_000_000_000_000


def generate_events(seconds: int, seed: int = 0, rate: int = 40, mid0: float = 30_000.0, start: int = T0) -> dict[str, np.ndarray]:
    """Order-book updates and trades around a random-walk mid with a slow liquidity cycle (tick 0.01).

    Cost is made predictable on purpose (mean-reverting log depth) so a pipeline test can detect learning.
    """
    g = np.random.default_rng(seed)
    cols: list[tuple[int, int, int, float, float]] = []
    book: list[dict[int, float]] = [{}, {}]
    mid = int(mid0 * 100)
    liq = 0.0

    def level_qty() -> float:
        return float(np.round(np.exp(g.normal(liq, 0.6)) * 0.4, 8))

    for i in range(1, 121):
        for s in (0, 1):
            p = mid + (i * 7 if s else -i * 7)
            book[s][p] = level_qty()
            cols.append((start, 1, s, p / 100, book[s][p]))
    for sec in range(seconds):
        liq = 0.985 * liq + g.normal(0, 0.08)
        mid += int(g.normal(0, 25))
        n = int(g.poisson(rate))
        for t in np.sort(g.integers(1, 1_000_000, n)):
            ts = start + sec * 1_000_000 + int(t)
            s = int(g.integers(2))
            if g.random() < 0.08:
                cols.append((ts, 2, s, mid / 100, float(np.round(g.exponential(0.05) + 1e-4, 8))))
                continue
            # Remove anything the moving mid has crossed, then refresh one level.
            for side in (0, 1):
                for p in [p for p in book[side] if (p >= mid if side == 0 else p <= mid)]:
                    del book[side][p]
                    cols.append((ts, 0, side, p / 100, 0.0))
            p = mid + (1 if s else -1) * int(1 + g.exponential(250))
            if len(book[s]) > 140:
                far = min(book[s]) if s == 0 else max(book[s])
                del book[s][far]
                cols.append((ts, 0, s, far / 100, 0.0))
            book[s][p] = level_qty()
            cols.append((ts, 0, s, p / 100, book[s][p]))
    a = np.array(cols, dtype=object)
    return {"ts": a[:, 0].astype(np.int64), "type": a[:, 1].astype(np.uint8), "side": a[:, 2].astype(np.uint8),
            "price": a[:, 3].astype(float), "qty": a[:, 4].astype(float)}


def write_tardis_csv(ev: dict[str, np.ndarray], book_path: Path, trades_path: Path, symbol: str = "SYNTH-USD") -> None:
    """Writes events in the Tardis schema so synthetic runs exercise the same native decoder as real data."""
    head = "exchange,symbol,timestamp,local_timestamp,{},side,price,amount\n"
    book_path.parent.mkdir(parents=True, exist_ok=True)
    trades_path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(book_path, "wt", compresslevel=1) as b, gzip.open(trades_path, "wt", compresslevel=1) as t:
        b.write(head.format("is_snapshot"))
        t.write(head.format("id"))
        for i in range(len(ev["ts"])):
            ts, k, s, p, q = (ev[c][i] for c in ("ts", "type", "side", "price", "qty"))
            if k == 2:
                t.write(f"synthetic,{symbol},{ts},{ts},{i},{'sell' if s else 'buy'},{p:.2f},{q:.8f}\n")
            else:
                b.write(f"synthetic,{symbol},{ts},{ts},{'true' if k == 1 else 'false'},{'ask' if s else 'bid'},{p:.2f},{q:.8f}\n")
