"""Freezes the released model set from VALIDATION results and native latency, following docs/experimental_protocol.md."""
import argparse
import datetime as dt
import json
import subprocess
import sys

from marketshift.config import ART, ROOT
from marketshift.registry import DIR

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--profile", default="local")
p.add_argument("--dataset", default="hf", choices=["hf", "hourly"])
p.add_argument("--iters", type=int, default=5000)
p.add_argument("--add-post-hoc", nargs="+", help="register baselines trained after the freeze; selection itself is unchanged")
a = p.parse_args()
sel_file = ART / f"selection_{a.dataset}.json"
if a.add_post_hoc:
    sel = json.loads(sel_file.read_text())
    sel["post_hoc"] = sorted({*sel.get("post_hoc", []), *a.add_post_hoc})
    sel_file.write_text(json.dumps(sel, indent=1))
    raise SystemExit(0)
if (ART / "predictions" / a.dataset / "test").exists():
    raise SystemExit("test predictions exist, so the selection is frozen; nothing was changed")
runs = [json.loads(f.read_text()) for f in DIR.glob(f"{a.dataset}-*.json")]
runs = [r for r in runs if r["kind"] in ("baseline", "neural")]
val = {r["model"]: r["val"]["pinball"] for r in runs}
families: dict[str, list[str]] = {}
for r in runs:
    if r["kind"] == "neural":
        families.setdefault(r["family"], []).append(r["model"])
statistical = {m: v for m, v in val.items() if m != "lightgbm" and m not in {x for f in families.values() for x in f}}
best_stat = min(statistical, key=statistical.get)
# One representative per neural family: its best validation seed. Family-level results use all seeds.
candidates = {"lightgbm": "baseline"} if "lightgbm" in val else {}
candidates |= {min(ms, key=val.get): "neural" for ms in families.values()}
for fam in ("baseline", "neural"):
    ms = [m for m, f in candidates.items() if f == fam]
    if ms:
        subprocess.run([sys.executable, str(ROOT / "scripts/export_onnx.py"), "--profile", a.profile, "--dataset", a.dataset, "--family", fam, "--models", *ms], check=True)
cli, d = ROOT / "build/release/marketshift", ART / "onnx" / a.dataset
rows = []
for m in candidates:
    r = subprocess.run([str(cli), "bench-infer", "--model", str(d / f"{m}.onnx"), "--input", str(d / "bench_input.f32"), "--iters", str(a.iters)],
                       check=True, capture_output=True, text=True)
    rows.append({"name": m, "val_pinball": val[m], "size_bytes": (d / f"{m}.onnx").stat().st_size, **json.loads(r.stdout)})
best = min(r["val_pinball"] for r in rows)
ok = [r for r in rows if r["val_pinball"] <= 1.01 * best]
chosen = min(ok, key=lambda r: r["p50_us"])["name"]
sel = {"dataset": a.dataset, "frozen_at": dt.datetime.now(dt.UTC).isoformat(), "rule": "lowest native p50 among models within 1% of best validation pinball",
       "deployed": chosen, "best_statistical": best_stat, "candidates": rows, "families": families, "val": val}
sel_file.write_text(json.dumps(sel, indent=1))
for r in sorted(rows, key=lambda r: r["val_pinball"]):
    print(f"{r['name']:18s} val {r['val_pinball']:.5f} p50 {r['p50_us']:.0f}us p99 {r['p99_us']:.0f}us {r['size_bytes'] / 1e6:.2f}MB")
print("deployed:", chosen, "| best statistical baseline:", best_stat)
