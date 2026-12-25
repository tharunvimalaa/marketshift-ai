"""Bounded, resumable, checksummed acquisition of public datasets with provenance manifests."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from marketshift.config import ROOT

TARDIS = "https://datasets.tardis.dev/v1"
ZENODO = "https://zenodo.org/api/records"
SCHEMA_VERSION = 1


@dataclass(frozen=True)
class Item:
    """One remote file and the provenance we must keep with it."""

    url: str
    dest: Path
    meta: dict[str, Any] = field(default_factory=dict)
    md5: str | None = None
    sha256_url: str | None = None  # publisher's "<hash>  <name>" file


def tardis_items(cfg: dict[str, Any], raw: Path) -> list[Item]:
    hf = cfg["hf"]
    jobs: list[tuple[str, str, str]] = []
    # Evaluation days first so that a partial download is still a usable experiment.
    for split in ("train", "val", "calib", "test", "forward"):
        for day in hf["splits"].get(split, []):
            if "T" in str(day):  # recorded live, not downloadable
                continue
            jobs += [(str(day), a, split) for a in hf["assets"]]
    for split, days in hf.get("reserved_splits", {}).items():
        jobs += [(str(day), hf["reserved_asset"], f"reserved_{split}") for day in days]
    items = []
    for day, sym, split in jobs:
        y, m, d = day.split("-")
        for kind in ("trades", "incremental_book_L2"):
            items.append(Item(
                f"{TARDIS}/{hf['exchange']}/{kind}/{y}/{m}/{d}/{sym}.csv.gz",
                raw / "tardis" / hf["exchange"] / kind / day / f"{sym}.csv.gz",
                {"dataset": "tardis", "venue": hf["exchange"], "instrument": sym, "kind": kind, "date": day,
                 "partition": split, "license": hf.get("license", "Tardis.dev free sample (first day of month); no redistribution"),
                 "docs": "https://docs.tardis.dev/downloadable-csv-files"}))
    return items


def tardis_extra_items(cfg: dict[str, Any], raw: Path) -> list[Item]:
    """Other venues from the same Tardis trial, named explicitly in the profile."""
    c = cfg["tardis_extra"]
    return [Item(f"{TARDIS}/{ex}/{kind}/{str(d).replace('-', '/')}/{sym}.csv.gz", raw / "tardis" / ex / kind / str(d) / f"{sym}.csv.gz",
                 {"dataset": "tardis", "venue": ex, "instrument": sym, "kind": kind, "date": str(d), "license": c["license"],
                  "docs": "https://docs.tardis.dev/downloadable-csv-files"})
            for d in c["days"] for ex in c["exchanges"] for sym in c["symbols"] for kind in c["kinds"]]


def lobstream_items(cfg: dict[str, Any], raw: Path) -> list[Item]:
    """Parquet order-book recordings from Hugging Face, pinned to one dataset revision."""
    c = cfg["lobstream"]
    base = f"https://huggingface.co/datasets/{c['repo']}/resolve/{c['revision']}/v2"
    return [Item(f"{base}/{kind}/{c['exchange']}/{a}/{d}.parquet", raw / "lobstream" / c["exchange"] / kind / a / f"{d}.parquet",
                 {"dataset": "lobstream", "venue": c["exchange"], "instrument": a, "kind": kind, "date": str(d), "revision": c["revision"],
                  "license": "CC BY-NC-SA 4.0; does not grant the exchange's own rights", "doi": "10.57967/hf/12530"})
            for d in [*c["days"], *c.get("warmup_days", [])] for a in c["assets"] for kind in ("snapshots", "trades", "depth")]


def binance_items(cfg: dict[str, Any], raw: Path) -> list[Item]:
    """Official Binance daily aggregate trades, verified against Binance's own checksums."""
    c, out = cfg["binance"], []
    for d in c["days"]:
        for market, path in (("futures", "futures/um"), ("spot", "spot")):
            for sym in c["symbols"].values():
                url = f"https://data.binance.vision/data/{path}/daily/aggTrades/{sym}/{sym}-aggTrades-{d}.zip"
                out.append(Item(url, raw / "binance" / market / sym / f"{d}.zip",
                                {"dataset": "binance_vision", "venue": f"binance_{market}", "instrument": sym, "kind": "aggTrades", "date": str(d),
                                 "license": "CC BY-NC-SA 4.0 and Binance Vision Dataset Terms 1.1 (non-commercial, attribution)"},
                                sha256_url=url + ".CHECKSUM"))
    return out


def zenodo_items(cfg: dict[str, Any], raw: Path, client: httpx.Client) -> list[Item]:
    rec = cfg["hourly"]["record"]
    info = client.get(f"{ZENODO}/{rec}").raise_for_status().json()
    lic = info["metadata"].get("license", {}).get("id", "unknown")
    return [Item(f"{ZENODO}/{rec}/files/{f['key']}/content", raw / "zenodo" / str(rec) / f["key"],
                 {"dataset": "zenodo", "record": rec, "title": info["metadata"]["title"], "license": lic,
                  "doi": info["metadata"].get("doi"), "partition": "chronological (see config)"},
                 f["checksum"].removeprefix("md5:")) for f in info["files"]]


def tardis_key() -> str | None:
    """Optional Tardis key from the environment or the git-ignored .env file. Never logged or written to manifests."""
    if key := os.environ.get("TARDIS_API_KEY", "").strip():
        return key
    env = ROOT / ".env"
    for line in env.read_text().splitlines() if env.exists() else ():
        name, _, value = line.partition("=")
        if name.strip() == "TARDIS_API_KEY":
            return value.strip().strip("'\"") or None
    return None


def auth_headers(url: str, key: str | None) -> dict[str, str]:
    """The key goes to Tardis only; httpx drops it if Tardis redirects to another host."""
    return {"Authorization": f"Bearer {key}"} if key and url.startswith(TARDIS + "/") else {}


def require_tardis_permission(items: list[Item]) -> None:
    """Tardis restricts its Coinbase data, including machine-learning use, so whoever runs a download must confirm that they may use it."""
    if any(i.meta["dataset"] == "tardis" and i.meta["venue"].startswith("coinbase") for i in items) and os.environ.get("MARKETSHIFT_TARDIS_COINBASE_PERMISSION") != "yes":
        raise SystemExit("stopped: Tardis's terms restrict its Coinbase data, including machine-learning use (docs/data_licensing.md). "
                         "Read them, get any permission you need, then set MARKETSHIFT_TARDIS_COINBASE_PERMISSION=yes.")


def _digest(path: Path, algo: str) -> str:
    h = hashlib.new(algo)
    with path.open("rb") as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    return h.hexdigest()


def remote_size(client: httpx.Client, url: str) -> int | None:
    r = client.head(url, headers=auth_headers(url, tardis_key()))
    if r.status_code != 200:
        return None
    return int(r.headers.get("content-length", 0)) or None


def fetch(client: httpx.Client, item: Item, manifests: Path, retries: int, size: int | None) -> dict[str, Any]:
    """Download one file: cached if manifested, resumed via Range, published atomically."""
    name = "_".join(item.dest.parts[-4:]).replace("/", "_")
    man_path = manifests / f"{name}.json"
    if item.dest.exists() and man_path.exists():
        man = json.loads(man_path.read_text())
        if man["bytes"] == item.dest.stat().st_size:
            return man | {"cached": True}
    item.dest.parent.mkdir(parents=True, exist_ok=True)
    part = item.dest.with_suffix(item.dest.suffix + ".part")
    for attempt in range(retries + 1):
        try:
            have = part.stat().st_size if part.exists() else 0
            if size is None or have < size:
                headers = auth_headers(item.url, tardis_key()) | ({"Range": f"bytes={have}-"} if have else {})
                with client.stream("GET", item.url, headers=headers) as r:
                    r.raise_for_status()
                    with part.open("ab" if r.status_code == 206 else "wb") as f:
                        for chunk in r.iter_bytes(1 << 20) if not r.headers.get("content-encoding") else r.iter_raw(1 << 20):
                            f.write(chunk)
            got = part.stat().st_size
            if size is not None and got != size:
                if got > size:
                    part.unlink()
                raise OSError(f"size mismatch: {got} != {size}")
            break
        except (httpx.HTTPError, OSError) as e:
            wait = min(60.0, 2.0**attempt)
            if isinstance(e, httpx.HTTPStatusError) and e.response.status_code == 429:
                wait = float(e.response.headers.get("retry-after", wait))
            if attempt == retries or wait > 300:  # a long Retry-After is a quota, not congestion: stop, do not hammer
                raise
            time.sleep(wait)
    if item.md5 and _digest(part, "md5") != item.md5:
        part.unlink()
        raise OSError(f"checksum mismatch for {item.url}")
    sha = _digest(part, "sha256")
    if item.sha256_url and client.get(item.sha256_url).raise_for_status().text.split()[0].lower() != sha:
        part.unlink()
        raise OSError(f"checksum mismatch for {item.url}")
    os.replace(part, item.dest)
    dest = item.dest.relative_to(ROOT) if item.dest.is_relative_to(ROOT) else item.dest
    man = {"schema_version": SCHEMA_VERSION, "file": str(dest), "source_url": item.url, "sha256": sha,
           "bytes": item.dest.stat().st_size, "downloaded_at": dt.datetime.now(dt.UTC).isoformat(), **item.meta}
    manifests.mkdir(parents=True, exist_ok=True)
    tmp = man_path.with_suffix(f".{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(man, indent=2))
    os.replace(tmp, man_path)
    return man


def run(cfg: dict[str, Any], which: str = "all", dry_run: bool = False, day: str | None = None) -> int:
    """Size preflight, budget check, then bounded-concurrency download. Returns number of failures."""
    dl = cfg["download"]
    raw, manifests = ROOT / cfg["paths"]["raw"], ROOT / cfg["paths"]["manifests"]
    with httpx.Client(follow_redirects=True, timeout=dl["timeout_s"],
                      headers={"Accept-Encoding": "identity"}) as client:
        items: list[Item] = []
        if which in ("all", "zenodo"):
            items += zenodo_items(cfg, raw, client)
        if which in ("all", "tardis"):
            items += [i for i in tardis_items(cfg, raw) if day in (None, i.meta["date"])]
        if which in ("all", "lobstream") and "lobstream" in cfg:
            items += [i for i in lobstream_items(cfg, raw) if day in (None, i.meta["date"])]
        if which in ("all", "tardis_extra") and "tardis_extra" in cfg:
            items += [i for i in tardis_extra_items(cfg, raw) if day in (None, i.meta["date"])]
        if which in ("all", "binance") and "binance" in cfg:
            items += [i for i in binance_items(cfg, raw) if day in (None, i.meta["date"])]
        require_tardis_permission(items)
        with ThreadPoolExecutor(8) as ex:
            sizes = list(ex.map(lambda i: remote_size(client, i.url), items))
        total = sum(s or 0 for s in sizes)
        have = sum(i.dest.stat().st_size for i in items if i.dest.exists())
        free = shutil.disk_usage(ROOT).free
        print(f"{len(items)} files, {total / 1e9:.1f} GB total, {have / 1e9:.1f} GB cached, {free / 1e9:.0f} GB free")
        if total > dl["max_total_gb"] * 1e9:
            raise SystemExit("refusing: exceeds download.max_total_gb")
        if free - (total - have) < dl["min_free_gb"] * 1e9:
            raise SystemExit("refusing: would leave less than download.min_free_gb free")
        if dry_run:
            return 0
        failed = 0
        with ThreadPoolExecutor(dl["concurrency"]) as ex:
            futs = {ex.submit(fetch, client, i, manifests, dl["retries"], s): i for i, s in zip(items, sizes, strict=True)}
            for n, fut in enumerate(as_completed(futs), 1):
                try:
                    man = fut.result()
                    print(f"[{n}/{len(items)}] {man['file']} {man['bytes'] / 1e6:.0f} MB"
                          f"{' (cached)' if man.get('cached') else ''}", flush=True)
                except Exception as e:  # report every failure, keep the others going
                    failed += 1
                    print(f"[{n}/{len(items)}] FAILED {futs[fut].url}: {e}", flush=True)
        return failed
