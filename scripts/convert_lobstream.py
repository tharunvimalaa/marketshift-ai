"""Converts Crypto LOB Stream parquet days into the Tardis CSV schema the native engine reads.

The recorder only stores a snapshot when it connects, so the book is carried across midnight within a run of consecutive days. Before
every reconnect the book is marked unknown (an empty snapshot) from MARGIN_MS before the last update received: updates near the best price
were seen to stop up to several seconds before a reconnect. Updates in that interval are dropped.
"""
import argparse
import copy
import datetime as dt
import gzip
import json
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from marketshift.config import ROOT, load_config

MARGIN_MS = 10_000
COLS = ["exchange", "symbol", "timestamp", "local_timestamp", "is_snapshot", "side", "price", "amount"]


def frame(venue: str, asset: str, ex: pl.Series, rx: pl.Series, snap: bool, side: pl.Series, price: pl.Series, qty: pl.Series) -> pl.DataFrame:
    return pl.DataFrame({"timestamp": ex * 1000, "local_timestamp": rx * 1000, "side": side, "price": price, "amount": qty}).with_columns(
        exchange=pl.lit(venue), symbol=pl.lit(asset), is_snapshot=pl.lit("true" if snap else "false")).select(COLS)


def constant(n: int, v: int) -> pl.Series:
    return pl.Series(np.full(n, v, np.int64))


def fold(book: pl.DataFrame, upd: pl.DataFrame) -> pl.DataFrame:
    """Last quantity per level wins; zero removes the level."""
    both = pl.concat([book, upd.select("side", "price", "quantity")])
    return both.group_by("side", "price", maintain_order=True).last().filter(pl.col("quantity") > 0)


def prepare_and_drop(cfg: dict[str, Any], dst: Path, asset: str, day: str) -> str:
    """Features and targets of one day into features/lobstream, then the CSVs just written (and the unused book layer) are removed."""
    from marketshift.preprocessing.sessions import prepare_hf

    c = copy.deepcopy(cfg)
    c["hf"] |= {"source": "lobstream_csv", "assets": [asset], "splits": {"all": [day]}, "reserved_splits": {}}
    q = prepare_hf(c, "lobstream")[0]
    for kind in ("incremental_book_L2", "trades"):
        (dst / kind / day / f"{asset}.csv.gz").unlink()
    (ROOT / cfg["paths"]["features"] / "lobstream/books" / f"{c['hf']['exchange']}_{asset}" / f"{day}.parquet").unlink(missing_ok=True)
    return f", {100 * q['valid'] / q['samples']:.2f}% valid"


def convert_run(job: tuple[Path, Path, str, str, list[str], set[str]], cfg: dict[str, Any] | None = None) -> list[str]:
    src, dst, venue, asset, days, warmup = job
    book: pl.DataFrame | None = None
    log = []
    for day in days:
        midnight = int(dt.datetime.fromisoformat(day).replace(tzinfo=dt.UTC).timestamp()) * 1000
        depth = pl.read_parquet(src / "depth" / asset / f"{day}.parquet", columns=["timestamp_ms", "exchange_ts", "side", "price", "quantity"])
        snaps = pl.read_parquet(src / "snapshots" / asset / f"{day}.parquet", columns=["timestamp_ms", "side", "price", "quantity"])
        assert depth["timestamp_ms"].is_sorted()
        rx = depth["timestamp_ms"].to_numpy()
        parts, lost, start = [], 0.0, 0
        if book is not None:
            parts.append(frame(venue, asset, constant(len(book), midnight), constant(len(book), midnight), True, book["side"], book["price"], book["quantity"]))
        for t in [*snaps["timestamp_ms"].unique().sort().to_list(), None]:
            end = len(rx) if t is None else int(np.searchsorted(rx, t, "left"))
            if t is not None:
                cut = max(start, int(np.searchsorted(rx, (rx[end - 1] if end > start else t) - MARGIN_MS, "left")))
            else:
                cut = end
            u = depth[start:cut]
            if book is not None:
                parts.append(frame(venue, asset, u["exchange_ts"], u["timestamp_ms"], False, u["side"], u["price"], u["quantity"]))
                book = fold(book, u)
            if t is not None:
                s = snaps.filter(pl.col("timestamp_ms") == t)
                if book is not None:
                    at = int(rx[cut - 1]) if cut > start else (int(parts[-1]["local_timestamp"][-1]) // 1000 if len(parts[-1]) else midnight)
                    parts.append(frame(venue, asset, constant(1, at), constant(1, at), True, pl.Series(["bid"]), pl.Series([1e-8]), pl.Series([0.0])))
                    lost += (t - at) / 1000
                parts.append(frame(venue, asset, constant(len(s), t), constant(len(s), t), True, s["side"], s["price"], s["quantity"]))
                book = s.select("side", "price", "quantity")
                start = end
        if day in warmup:
            continue
        trades = pl.read_parquet(src / "trades" / asset / f"{day}.parquet")
        n_dup = len(trades) - trades["trade_id"].n_unique()
        tr = trades.unique("trade_id", keep="first", maintain_order=True).select(
            exchange=pl.lit(venue), symbol=pl.lit(asset), timestamp=pl.col("exchange_ts") * 1000, local_timestamp=pl.col("timestamp_ms") * 1000,
            id="trade_id", side=pl.when("buyer_maker").then(pl.lit("sell")).otherwise(pl.lit("buy")), price="price", amount="quantity")
        for kind, df in (("incremental_book_L2", pl.concat(parts)), ("trades", tr)):
            out = dst / kind / day / f"{asset}.csv.gz"
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_suffix(".csv")
            df.write_csv(tmp, float_precision=8)
            with tmp.open("rb") as f, gzip.open(f"{out}.part", "wb", compresslevel=1) as g:
                shutil.copyfileobj(f, g, 1 << 22)
            tmp.unlink()
            Path(f"{out}.part").replace(out)
        done = prepare_and_drop(cfg, dst, asset, day) if cfg else ""
        log.append(f"{asset} {day}: {len(depth):,} updates, {snaps['timestamp_ms'].n_unique()} reconnects, {lost:.0f} s marked unknown, "
                   f"{len(tr):,} trades, {n_dup} duplicate trades, starts {'carried' if start == 0 or parts[0]['local_timestamp'][0] == midnight * 1000 else 'at first snapshot'}{done}")
        if cfg:
            print(log[-1], flush=True)
    return log


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile", default="multicoin")
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--prepare", action="store_true", help="also build features day by day and delete each day's CSV, to bound disk use")
    a = p.parse_args()
    cfg = load_config(a.profile)
    c, raw = cfg["lobstream"], ROOT / cfg["paths"]["raw"]
    runs: list[list[str]] = []
    warmup = set(map(str, c.get("warmup_days", [])))
    for d in sorted({*map(str, c["days"]), *warmup}):
        if runs and dt.date.fromisoformat(d) - dt.date.fromisoformat(runs[-1][-1]) == dt.timedelta(1):
            runs[-1].append(d)
        else:
            runs.append([d])
    jobs = [(raw / "lobstream" / c["exchange"], raw / "lobstream_csv" / c["exchange"], c["exchange"], s, r, warmup) for s in c["assets"] for r in runs]
    with ProcessPoolExecutor(a.workers) as ex:
        for lines in ex.map(convert_run, jobs, [cfg if a.prepare else None] * len(jobs)):
            if not a.prepare:
                print("\n".join(lines), flush=True)
    if a.prepare:
        q = [json.loads(f.read_text()) for f in sorted((ROOT / cfg["paths"]["features"] / "lobstream/quality").glob("*.json"))]
        out = ROOT / "artifacts" / a.profile / "data_quality/lobstream.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(q, indent=1))
        print(f"{len(q)} sessions, {sum(x['valid'] for x in q)}/{sum(x['samples'] for x in q)} valid samples")
