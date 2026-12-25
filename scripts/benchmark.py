"""Runs every performance measurement and writes artifacts/benchmarks/{engine,inference}.json."""
import argparse
import datetime as dt
import json
import os
import platform
import subprocess
import sys
import time

import numpy as np

from marketshift.config import ART, ROOT
from marketshift.native import native
from marketshift.preprocessing.sessions import raw_dir

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--date", default="2024-01-01")
p.add_argument("--asset", default="BTC-USD")
p.add_argument("--reps", type=int, default=7)
p.add_argument("--events", type=int, default=10_000_000, help="decoded events for in-memory runs")
p.add_argument("--python-events", type=int, default=250_000)
p.add_argument("--iters", type=int, default=20_000)
a = p.parse_args()
from marketshift.config import load_config

raw = raw_dir(load_config("local"))
book, trades = (raw / k / a.date / f"{a.asset}.csv.gz" for k in ("incremental_book_L2", "trades"))
if not book.exists():
    raise SystemExit(f"{book} is missing; run `make download` first")
B = ROOT / "build/release"
CLI = str(B / "marketshift")
out = ART / "benchmarks"
out.mkdir(parents=True, exist_ok=True)


def sh(*c: str) -> str:
    r = subprocess.run(c, check=False, capture_output=True, text=True)
    if r.returncode:
        print(r.stderr[-3000:], file=sys.stderr)
        r.check_returncode()
    return r.stdout


def cli(*c: str) -> list[dict]:
    return [json.loads(x) for x in sh(CLI, *c).splitlines()]


def power() -> str:
    """Laptop speed depends on this, so it is stored with every result."""
    try:
        src = sh("pmset", "-g", "batt").splitlines()[0].split("'")[1]
        low = any(x.split()[0] == "lowpowermode" and x.split()[1] == "1" for x in sh("pmset", "-g").splitlines() if x.split())
        return f"{src}, Low Power Mode {'on' if low else 'off'}"
    except (OSError, subprocess.CalledProcessError, IndexError):
        return "unknown"


def sysctl(k: str) -> str:
    try:
        return sh("sysctl", "-n", k).strip()
    except (OSError, subprocess.CalledProcessError):
        return platform.processor()


meta = {"date": dt.datetime.now(dt.UTC).isoformat(), "cpu": sysctl("machdep.cpu.brand_string"), "cores": os.cpu_count(), "memory_gb": round(int(sysctl("hw.memsize") or 0) / 2**30),
        "os": platform.platform(), "compiler": sh("clang++", "--version").splitlines()[0], "build_type": "Release", "flags": "-O3 -DNDEBUG -std=c++20",
        "python": platform.python_version(), "dataset": f"{a.asset} {a.date} Tardis incremental L2 + trades", "repetitions": a.reps, "load_average_before": os.getloadavg(), "power_before": power()}
F = ("--book", str(book), "--trades", str(trades))
print("containers", flush=True)
containers = cli("containers", "--book", str(book), "--max-events", str(a.events), "--reps", str(a.reps))
if len({c["checksum"] for c in containers}) != 1:
    raise SystemExit("containers disagree: benchmark is invalid")
print("features", flush=True)
features = cli("features", *F, "--max-events", str(a.events), "--reps", str(a.reps))[0]
print("replay", flush=True)
runs = {"1": [], "2": []}
for _ in range(max(3, a.reps // 2)):  # interleaved so drift in machine load hits both settings
    for th in runs:
        runs[th].append(cli("replay", *F, "--threads", th)[0])
if len({r["feature_hash"] for v in runs.values() for r in v}) != 1:
    raise SystemExit("replay is not deterministic")
replay = [{**sorted(v, key=lambda r: r["seconds"])[len(v) // 2], "min_s": min(r["seconds"] for r in v), "max_s": max(r["seconds"] for r in v), "reps": len(v)} for v in runs.values()]

print("python reference", flush=True)
sys.path.insert(0, str(ROOT))
from tests.conftest import real_events

from marketshift.reference.engine import run_reference
from marketshift.reference.fast_book import FastBook

ev = real_events(a.python_events, a.date, a.asset)
cols = [np.array(c) for c in zip(*ev, strict=True)]
args = (cols[0].astype(np.int64), cols[1].astype(np.uint8), cols[2].astype(np.uint8), cols[3].astype(float), cols[4].astype(float))


def clock(f, n: int) -> float:
    t = []
    for _ in range(n):
        s = time.perf_counter()
        f()
        t.append(time.perf_counter() - s)
    return float(np.median(t))


def py_book() -> float:
    b, c = FastBook(), 0.0
    for _, k, s, px, q in ev:
        if k != 2:
            b.apply(k, s, px, q)
            t = b.best()
            if t:
                c += t[0] + t[1]
    return c


def native_engine() -> None:
    e = native.StreamingEngine(top_k=0)
    e.on_events(*args)


empty = tuple(x[:1] for x in args)
warm = native.StreamingEngine(top_k=0)
nat_book = cli("containers", "--book", str(book), "--max-events", str(a.python_events), "--reps", str(a.reps))
tick = next(c for c in nat_book if c["container"] == "tick_array")
native_full = clock(native_engine, a.reps)
versus = [
    {"task": "Book replay with best quotes after every event", "fair": True, "events": tick["events"], "python_s": clock(py_book, 5), "native_s": tick["median_s"],
     "note": "Fair comparison: the Python book keeps sorted lists with bisect. Both start from decoded events in memory."},
    {"task": "Full features and labels vs the naive Python reference", "fair": False, "events": len(ev), "python_s": clock(lambda: run_reference(ev), 1), "native_s": native_full,
     "note": "Not a fair speedup: the reference exists to check correctness and rescans the book on every event."},
]
for v in versus:
    v["speedup"] = v["python_s"] / v["native_s"]
binding = {"single_event_call_us": 1e6 * clock(lambda: [warm.on_events(*empty) for _ in range(10_000)], 3) / 10_000,
           "batched_per_event_us": 1e6 * native_full / len(ev)}

print("google benchmark", flush=True)
g = json.loads(sh(str(B / "marketshift_bench"), "--benchmark_format=json", "--benchmark_repetitions=5", "--benchmark_report_aggregates_only=true", "--benchmark_min_time=0.1s"))
agg: dict[str, dict] = {}
for r in g["benchmarks"]:
    d = agg.setdefault(r["run_name"], {"name": r["run_name"], "unit": r["time_unit"]})
    if r["aggregate_name"] == "median":
        d |= {"median": r["cpu_time"], "items_per_second": r.get("items_per_second")}
    elif r["aggregate_name"] == "cv":
        d["cv"] = r["cpu_time"]
opt = json.loads((ROOT / "docs/optimizations.json").read_text()) if (ROOT / "docs/optimizations.json").exists() else []
meta |= {"load_average_after": os.getloadavg(), "power_after": power()}
(out / "engine.json").write_text(json.dumps({"meta": meta, "containers": containers, "features": features, "replay": replay, "python_vs_native": versus, "binding": binding,
                                             "micro": list(agg.values()), "optimizations": opt}, indent=1))

sel = ART / "selection_hf.json"
if sel.exists():
    print("inference", flush=True)
    s = json.loads(sel.read_text())
    d = ART / "onnx/hf"
    rows = []
    for c in s["candidates"]:
        par = json.loads((d / f"{c['name']}.parity.json").read_text())
        common = {"name": c["name"], "size_bytes": par["size_bytes"], "val_pinball": c["val_pinball"], "max_rel_err": par["max_rel_err_cpp"], "deployed": c["name"] == s["deployed"]}
        for th in (1, 4):
            r = cli("bench-infer", "--model", str(d / f"{c['name']}.onnx"), "--input", str(d / "bench_input.f32"), "--iters", str(a.iters), "--threads", str(th))[0]
            rows.append(common | {"runtime": "cpp"} | {k: r[k] for k in ("threads", "iters", "load_ms", "first_us", "p50_us", "p95_us", "p99_us", "batch", "batched_rows_per_s", "peak_rss_mb")})
        r = json.loads(sh(sys.executable, "-W", "ignore", str(ROOT / "scripts/bench_python_inference.py"), c["name"], str(a.iters // 10)))
        rows += [common | x for x in r]
    (out / "inference.json").write_text(json.dumps({"meta": meta, "rows": rows}, indent=1))
print("wrote", out)
