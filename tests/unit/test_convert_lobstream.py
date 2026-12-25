"""Converter from Crypto LOB Stream parquet to the Tardis schema: carry-over, outage marking, trade side."""
import datetime as dt
import importlib.util

import polars as pl

from marketshift.config import ROOT

spec = importlib.util.spec_from_file_location("convert_lobstream", ROOT / "scripts/convert_lobstream.py")
conv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(conv)
D1, D2 = "2026-12-13", "2026-12-14"
T1, T2 = (int(dt.datetime.fromisoformat(d).replace(tzinfo=dt.UTC).timestamp()) * 1000 for d in (D1, D2))


def _write(root, kind, day, rows, schema):
    p = root / kind / "X-USD" / f"{day}.parquet"
    p.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(rows, schema=schema, orient="row").write_parquet(p)


def replay(df):
    """Reference book: a snapshot run replaces everything; returns states after each row."""
    book, snap, states = {}, False, []
    for r in df.iter_rows(named=True):
        if r["is_snapshot"]:
            if not snap:
                book = {}
            snap = True
        else:
            snap = False
        if r["amount"] > 0:
            book[(r["side"], r["price"])] = r["amount"]
        else:
            book.pop((r["side"], r["price"]), None)
        states.append((r["local_timestamp"] // 1000, snap, dict(book)))
    return states


def test_carry_over_outage_and_sides(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    ds = {"timestamp_ms": pl.Int64, "exchange_ts": pl.Int64, "side": pl.String, "price": pl.Float64, "quantity": pl.Float64}
    ss = {"timestamp_ms": pl.Int64, "side": pl.String, "price": pl.Float64, "quantity": pl.Float64}
    ts = {"timestamp_ms": pl.Int64, "exchange_ts": pl.Int64, "trade_id": pl.Int64, "price": pl.Float64, "quantity": pl.Float64, "buyer_maker": pl.Boolean}
    _write(src, "snapshots", D1, [(T1 + 1000, "bid", 99.0, 1.0), (T1 + 1000, "ask", 101.0, 2.0)], ss)
    _write(src, "depth", D1, [(T1 + 500, T1 + 450, "bid", 98.0, 9.0), (T1 + 2000, T1 + 1950, "bid", 99.0, 0.0), (T1 + 2000, T1 + 1950, "bid", 98.5, 3.0)], ds)
    _write(src, "trades", D1, [(T1 + 1500, T1 + 1400, 7, 99.0, 1.0, True), (T1 + 1500, T1 + 1400, 7, 99.0, 1.0, True), (T1 + 1600, T1 + 1500, 8, 101.0, 1.0, False)], ts)
    # Second day: updates, a silent feed failure, then a reconnect 60 s in.
    _write(src, "snapshots", D2, [(T2 + 60_000, "bid", 90.0, 5.0), (T2 + 60_000, "ask", 91.0, 5.0)], ss)
    _write(src, "depth", D2, [(T2 + 10_000, T2 + 9_950, "ask", 101.0, 7.0), (T2 + 45_000, T2 + 44_950, "ask", 100.5, 1.0), (T2 + 50_000, T2 + 49_950, "ask", 100.0, 1.0),
                              (T2 + 61_000, T2 + 60_950, "bid", 90.0, 6.0)], ds)
    _write(src, "trades", D2, [(T2 + 1, T2, 9, 1.0, 1.0, True)], ts)
    conv.convert_run((src, dst, "coinbase", "X-USD", [D1, D2], set()))
    b1, b2 = (pl.read_csv(dst / "incremental_book_L2" / d / "X-USD.csv.gz") for d in (D1, D2))
    s1, s2 = replay(b1), replay(b2)
    assert s1[-1][2] == {("ask", 101.0): 2.0, ("bid", 98.5): 3.0}  # update before the first snapshot is ignored
    assert s2[1][2] == s1[-1][2] and s2[0][0] == T2  # carried across midnight as a snapshot
    assert not any(k == ("ask", 100.0) or k == ("ask", 100.5) for _, _, b in s2 for k in b)  # inside the 10 s margin: dropped
    unknown = [t for t, snap, b in s2 if snap and not b]
    assert unknown and unknown[0] <= T2 + 40_000  # book marked unknown before the feed failed
    assert s2[-1][2] == {("bid", 90.0): 6.0, ("ask", 91.0): 5.0} and not s2[-1][1]
    assert b2["local_timestamp"].is_sorted()
    t = pl.read_csv(dst / "trades" / D1 / "X-USD.csv.gz")
    assert t["id"].to_list() == [7, 8] and t["side"].to_list() == ["sell", "buy"]
