"""Exports checkpoints to ONNX and verifies Python-ORT and native C++ parity on real validation windows.

LightGBM and torch cannot share a process on macOS (two OpenMP runtimes), hence --family.
"""
import argparse
import json
import pickle
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from marketshift.config import ART, ROOT, load_config
from marketshift.datasets.panel import load_panel
from marketshift.export.onnx_export import export_lightgbm, export_torch, metadata
from marketshift.native import native

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--profile", default="local")
p.add_argument("--dataset", default="hf")
p.add_argument("--family", required=True, choices=["baseline", "neural"])
p.add_argument("--models", nargs="+", required=True)
p.add_argument("--rows", type=int, default=2048)
a = p.parse_args()
cfg = load_config(a.profile)
va = load_panel(cfg, a.dataset, "val")
idx = np.linspace(0, len(va) - 1, min(a.rows, len(va))).astype(int)
sub = va.subset(idx)
x = sub.windows(np.arange(len(sub)))
out = ART / "onnx" / a.dataset
out.mkdir(parents=True, exist_ok=True)
x.astype("<f4").tofile(out / "bench_input.f32")
CLI = ROOT / "build/release/marketshift"
# Relative tolerance on bps quantiles. exp() of float32 logs amplifies rounding to roughly |log q| * 1e-7 * depth.
TOL = 1e-3
for name in a.models:
    path = out / f"{name}.onnx"
    meta = metadata(f"{a.dataset}-{name}", va.features, va.targets, va.context, va.horizon, native.FEATURE_SCHEMA_VERSION)
    ck = ART / "checkpoints" / a.dataset
    if a.family == "baseline":
        m = pickle.loads((ck / f"{name}.pkl").read_bytes())
        ref = m.predict(sub)
        export_lightgbm(m, path, meta)
    else:
        import torch

        from marketshift.training.trainer import load_checkpoint

        m, _ = load_checkpoint(ck / f"{name}.pt")
        with torch.no_grad():
            ref = np.concatenate([m(torch.from_numpy(b)).numpy() for b in np.array_split(x, 16)])
        export_torch(m, path, meta)
    import onnxruntime as ort

    py = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
    with tempfile.TemporaryDirectory() as td:
        o = Path(td) / "y.f32"
        subprocess.run([str(CLI), "infer", "--model", str(path), "--input", str(out / "bench_input.f32"), "--output", str(o)],
                       check=True, capture_output=True)
        cpp = np.fromfile(o, "<f4").reshape(py.shape)
    rel = lambda u, v: float(np.max(np.abs(u - v) / np.maximum(np.abs(v), 1e-6)))
    rep = {"model": name, "rows": len(x), "max_rel_err_python_ort": rel(py, ref), "max_rel_err_cpp": rel(cpp, ref),
           "max_abs_err_cpp_bps": float(np.max(np.abs(cpp - ref))), "cpp_equals_python_ort": bool(np.array_equal(cpp, py)), "tolerance_rel": TOL,
           "size_bytes": path.stat().st_size, "meta": meta}
    rep["passed"] = rep["max_rel_err_cpp"] <= TOL and rep["max_rel_err_python_ort"] <= TOL
    path.with_suffix(".parity.json").write_text(json.dumps(rep, indent=1))
    print(f"{name}: rel err python {rep['max_rel_err_python_ort']:.2e} c++ {rep['max_rel_err_cpp']:.2e} {'PASS' if rep['passed'] else 'FAIL'}")
    if not rep["passed"]:
        raise SystemExit(f"{name}: native output differs from the reference beyond tolerance")
