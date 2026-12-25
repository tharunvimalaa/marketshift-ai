"""Marks outages in recordings made before the recorder wrote them itself (reconnects > 0 in the session file).

After a reconnect the exchange resends full snapshots. The book was unknown from some moment after the last update
received before that, so an empty snapshot is inserted directly after that update: a conservative choice. The
original file is kept next to the recording as *.original.
"""
import argparse
import gzip
import os
from pathlib import Path

from marketshift.config import ROOT

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("session")
a = p.parse_args()
for f in sorted((ROOT / "data/raw/live/coinbase/incremental_book_L2" / a.session).glob("*.csv.gz")):
    keep = Path(f"{f}.original")
    if keep.exists():
        print(f"{f.name}: already repaired")
        continue
    n, gaps, prev = 0, [], None
    with gzip.open(f, "rt") as src, gzip.open(f"{f}.part", "wt", compresslevel=3) as dst:
        dst.write(next(src))
        for line in src:
            c = line.split(",", 5)
            if prev and c[4] == "true" and prev[4] == "false":
                dst.write(f"{c[0]},{c[1]},{prev[2]},{prev[3]},true,bid,1.00000000,0.00000000\n")
                gaps.append((int(c[3]) - int(prev[3])) / 1e6)
                n += 1
            dst.write(line)
            prev = c
    os.replace(f, keep)
    os.replace(f"{f}.part", f)
    print(f"{f.name}: {n} outages marked, {sum(gaps):.1f} s in total, longest {max(gaps, default=0):.1f} s")
