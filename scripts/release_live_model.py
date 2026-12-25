"""Exports the 44-day model and checks it on our own recording (protocol deviations 9 and 10). Never changes which model is served."""
import json
import pickle
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

import moredays as md
from marketshift.calibration.conformal import StaticCQR, run_online, scores, seeds
from marketshift.config import ART, ROOT, load_config
from marketshift.datasets.panel import Panel, load_panel
from marketshift.drift.detectors import DRIFT_FEATURES, Abstainer, DriftDetector, regime_edges
from marketshift.evaluation.metrics import block_bootstrap, pinball
from marketshift.export.onnx_export import export_torch, metadata
from marketshift.native import native
from marketshift.registry import clean
from marketshift.training.trainer import load_checkpoint, predict

NAME, DATASET, TOL, CPU = "lstm-dense-s1", "lobstream", 1e-3, torch.device("cpu")
MAX_ABSTENTION = 0.20  # share of decisions marked unreliable, for the worst asset


def keys(p: Panel) -> np.ndarray:
    return np.array([s.key for s in p.sessions])[p.sid]


val = {f.stem: json.loads(f.read_text())["best_val_pinball"] for f in (ART / "experiments").glob("lobstream-lstm-dense-s*.json")}
assert min(val, key=val.get) == f"{DATASET}-{NAME}", "not the seed with the lowest validation loss"
tr, ca, va = md.panel("train"), md.panel("calib"), md.panel("val")
model = load_checkpoint(md.CK / f"{NAME}.pt")[0]
meta = metadata(f"{DATASET}-{NAME}", tr.features, tr.targets, tr.context, tr.horizon, native.FEATURE_SCHEMA_VERSION)
path = ART / "onnx" / DATASET / f"{NAME}.onnx"
export_torch(model, path, meta)
x = va.windows(np.linspace(0, len(va) - 1, 2048).astype(int))
with torch.no_grad():
    ref = np.concatenate([model(torch.from_numpy(b)).numpy() for b in np.array_split(x, 16)])
py = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
with tempfile.TemporaryDirectory() as td:
    i, o = Path(td) / "x.f32", Path(td) / "y.f32"
    x.astype("<f4").tofile(i)
    subprocess.run([str(ROOT / "build/release/marketshift"), "infer", "--model", str(path), "--input", str(i), "--output", str(o)], check=True, capture_output=True)
    cpp = np.fromfile(o, "<f4").reshape(py.shape)
parity = {k: float(np.max(np.abs(v - ref) / np.maximum(np.abs(ref), 1e-6))) for k, v in (("python_ort", py), ("native", cpp))}

live = load_panel(load_config("local"), "hf", "forward")
base = pickle.loads((md.CK / "decayed_mean.pkl").read_bytes())
old = load_checkpoint(ART / "checkpoints/hf/lstm-s1.pt")[0]
old_init = {k: np.array(v, dtype=float) for k, v in json.loads((ART / "calibration_hf.json").read_text())["init_scores"].items()}
qc = predict(model, ca, CPU)
init = seeds(scores(ca.y, qc), keys(ca), ca.ts)
runs = {NAME: (predict(model, live, CPU), init), "lstm-s1": (predict(old, live, CPU), old_init),
        "decayed_mean": (base.predict(live), seeds(scores(ca.y, base.predict(ca)), keys(ca), ca.ts))}
q = {n: run_online("aci", live.y, r, live.ts, keys(live), md.H, s)[0] for n, (r, s) in runs.items()}
hour = live.ts // 3_600_000_000
cmp = {f"{NAME} vs {n}": block_bootstrap(pinball(live.y, q[NAME]), pinball(live.y, q[n]), live.asset, hour) for n in ("lstm-s1", "decayed_mean")}
ok = np.isfinite(live.y)
cov = {n: float(((live.y >= v[..., 0]) & (live.y <= v[..., 2]))[ok].mean()) for n, v in q.items()}
drift = DriftDetector.fit(tr, ca)
ab = Abstainer.fit(qc, drift)
cal = {"width_max": ab.width_max.tolist(), "drift_max": drift.threshold, "drift_mu": drift.mu.tolist(), "drift_prec": drift.prec.tolist(), "drift_features": list(DRIFT_FEATURES),
       "regime_edges": regime_edges(tr), "cqr_shift": StaticCQR().fit(ca.y, qc).shift.tolist(), "init_scores": {k: v.tolist() for k, v in init.items()}, "model": NAME, "targets": tr.targets}
(ART / f"calibration_{DATASET}.json").write_text(json.dumps(clean(cal)))
raw = runs[NAME][0]
z = np.nan_to_num(np.stack([live.last[:, live.features.index(f)] for f in DRIFT_FEATURES], 1).astype(float)) - drift.mu
flagged = (np.log(raw[..., 2] / raw[..., 0]) > ab.width_max) | (np.sqrt(np.einsum("ij,jk,ik->i", z, drift.prec, z) / z.shape[1]) > drift.threshold)[:, None]
abstains = {a: float(flagged[live.asset == a].mean()) for a in np.unique(live.asset)}
passed = max(abstains.values()) <= MAX_ABSTENTION and max(parity.values()) <= TOL and cmp[f"{NAME} vs lstm-s1"]["rel"] <= 0.01 and 0.88 <= cov[NAME] <= 0.92
out = {"model": NAME, "decisions": len(live), "sessions": [s.key + "/" + s.date for s in live.sessions], "parity_max_rel_err": parity, "aci": cmp, "coverage_aci": cov, "abstention": abstains, "max_abstention": MAX_ABSTENTION, "passed": bool(passed)}
(ART / "metrics/live_release_check.json").write_text(json.dumps(clean(out), indent=1))
print(len(live), "decisions; parity", parity, "; coverage", {k: round(v, 4) for k, v in cov.items()}, "; abstention", {k: round(v, 3) for k, v in abstains.items()})
print({k: f"{100 * v['rel']:+.2f}% [{100 * v['rel_lo']:+.2f}, {100 * v['rel_hi']:+.2f}]" for k, v in cmp.items()}, "PASS" if passed else "FAIL")
if not passed:
    raise SystemExit("release check failed; the candidate must not be served")
print("passed. To make it the default, add its assets to `live` in artifacts/serving.json; see docs/model_card.md")
