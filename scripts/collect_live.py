"""Records public Coinbase data for a bounded time, in the Tardis CSV schema so the normal pipeline can read it."""
import argparse
import asyncio
import contextlib
import datetime as dt
import gzip
import json
import os
import time

from marketshift.config import ROOT
from marketshift.ingestion.coinbase import FeedStatus, stream

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--products", nargs="+", default=["BTC-USD", "ETH-USD", "SOL-USD"])
p.add_argument("--minutes", type=float, default=10)
p.add_argument("--max-mb", type=float, default=500, help="stop when compressed output reaches this size")
a = p.parse_args()
root = ROOT / "data/raw/live/coinbase"
tag = dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H%M%SZ")
files, status, counts = {}, FeedStatus(), {}
for s in a.products:
    for kind, col in (("incremental_book_L2", "is_snapshot"), ("trades", "id")):
        d = root / kind / tag
        d.mkdir(parents=True, exist_ok=True)
        path = d / f"{s}.csv.gz"
        f = gzip.open(path.with_suffix(".part"), "wt", compresslevel=3)
        f.write(f"exchange,symbol,timestamp,local_timestamp,{col},side,price,amount\n")
        files[(s, kind)] = (f, path)


async def main() -> None:
    end, check = time.time() + 60 * a.minutes, time.time()
    async for b in stream(a.products, status):
        if b.kind == "reset":  # an empty snapshot clears the book on replay, as the live engine does on a disconnect
            files[(b.product, "incremental_book_L2")][0].write(f"coinbase,{b.product},{b.receipt_us},{b.receipt_us},true,bid,1.00000000,0.00000000\n")
        else:
            tr = b.kind == "trades"
            f, _ = files[(b.product, "trades" if tr else "incremental_book_L2")]
            flag = "" if tr else ("true" if b.kind == "snapshot" else "false")
            names = ("buy", "sell") if tr else ("bid", "ask")
            for i in range(len(b.price)):
                f.write(f"coinbase,{b.product},{b.exchange_us[i]},{b.receipt_us},{flag},{names[b.side[i]]},{b.price[i]:.8f},{b.qty[i]:.8f}\n")
            counts[(b.product, b.kind)] = counts.get((b.product, b.kind), 0) + len(b.price)
        if time.time() > end:
            return
        if time.time() - check > 5:
            check = time.time()
            if sum(q.with_suffix(".part").stat().st_size for _, q in files.values()) > a.max_mb * 1e6:
                print("size limit reached")
                return


with contextlib.suppress(KeyboardInterrupt):
    asyncio.run(main())
for f, path in files.values():
    f.close()
    os.replace(path.with_suffix(".part"), path)
info = {"session": tag, "source": "Coinbase Advanced Trade public websocket", "minutes": a.minutes, "reconnects": status.reconnects,
        "sequence_gaps": status.gaps, "events": {f"{k[0]}:{k[1]}": v for k, v in counts.items()}}
(root / f"{tag}.json").write_text(json.dumps(info, indent=1))
print(json.dumps(info))
