"""Raw file to forecast in one native process, compared with the Python pipeline (prepared features + ONNX Runtime)."""
import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import onnxruntime as ort

from marketshift.config import ART, ROOT, load_config
from marketshift.datasets.panel import load_panel
from marketshift.preprocessing.sessions import raw_file

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--profile", default="local")
p.add_argument("--split", default="val")
p.add_argument("--models", nargs="*", help="default: every selected candidate")
p.add_argument("--no-write", action="store_true", help="check only; keep the saved benchmark file")
a = p.parse_args()
cfg = load_config(a.profile)
panel = load_panel(cfg, "hf", a.split)
names = a.models or [c["name"] for c in json.loads((ART / "selection_hf.json").read_text())["candidates"]]
s = panel.sessions[0]
sub = panel.subset(panel.sid == 0)
book, trades = (raw_file(cfg, k, s.date, s.asset) for k in ("incremental_book_L2", "trades"))
rows = []
for n in names:
    onnx = ART / f"onnx/hf/{n}.onnx"
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "f.csv"
        r = subprocess.run([str(ROOT / "build/release/marketshift"), "forecast", "--model", str(onnx), "--book", str(book), "--trades", str(trades),
                            "--output", str(out), "--stride", "5"], check=True, capture_output=True, text=True)
        cpp = np.loadtxt(out, delimiter=",", skiprows=1)
    at = dict(zip(cpp[:, 0].astype(np.int64).tolist(), range(len(cpp)), strict=True))
    pick = np.array([i for i, t in enumerate(sub.ts.tolist()) if t in at])
    if len(pick) < 0.99 * len(sub):
        raise SystemExit(f"{n}: only {len(pick)} of {len(sub)} decisions were produced natively")
    sess = ort.InferenceSession(str(onnx), providers=["CPUExecutionProvider"])
    ref = np.concatenate([sess.run(None, {"x": sub.windows(b)})[0] for b in np.array_split(pick, max(1, len(pick) // 1024))]).reshape(len(pick), -1)
    got = cpp[[at[t] for t in sub.ts[pick].tolist()], 1:]
    err = float(np.max(np.abs(got - ref) / np.maximum(np.abs(ref), 1e-6)))
    rows.append({"model": n, "session": f"{s.asset} {s.date}", "decisions": len(pick), "max_relative_error": err, **json.loads(r.stdout)})
    print(f"{n:16s} {len(pick)} decisions, max relative error {err:.1e}, {rows[-1]['events']:,} events in {rows[-1]['seconds']} s")
    if not (np.isfinite(got).all() and err <= 1e-3):
        raise SystemExit("native and Python forecasts differ")
if not a.no_write:
    (ART / "benchmarks").mkdir(exist_ok=True)
    (ART / "benchmarks/native_forecast.json").write_text(json.dumps(rows, indent=1))
