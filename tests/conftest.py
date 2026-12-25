import csv
import gzip
from pathlib import Path

import pytest

from marketshift.config import ROOT
from marketshift.datasets.synthetic import generate_events

RAW = ROOT / "data/raw/tardis/coinbase"


@pytest.fixture(scope="session")
def synth():
    return generate_events(400, seed=3)


def real_events(n_book: int, day: str = "2024-01-01", sym: str = "BTC-USD"):
    """First n_book real book rows merged with trades by receipt time; None when raw data is absent."""
    paths = [RAW / k / day / f"{sym}.csv.gz" for k in ("incremental_book_L2", "trades")]
    if not all(p.exists() for p in paths):
        return None

    def rows(path: Path, trades: bool):
        with gzip.open(path, "rt") as f:
            for r in csv.DictReader(f):
                if trades:
                    yield int(r["local_timestamp"]), 2, int(r["side"] == "sell"), float(r["price"]), float(r["amount"])
                else:
                    yield (int(r["local_timestamp"]), int(r["is_snapshot"] == "true"), int(r["side"] == "ask"),
                           float(r["price"]), float(r["amount"]))

    out = []
    trades = rows(paths[1], True)
    tr = next(trades, None)
    for i, b in enumerate(rows(paths[0], False)):
        if i >= n_book:
            break
        while tr and tr[0] < b[0]:
            out.append(tr)
            tr = next(trades, None)
        out.append(b)
    return out
