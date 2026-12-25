"""Training loop, pretraining targets and ONNX parity on tiny panels (CPU)."""
import json
import subprocess
import sys

import numpy as np
import torch
from test_scoring import H, L, make_panel

from marketshift.config import ROOT
from marketshift.evaluation.metrics import pinball
from marketshift.export.onnx_export import export_torch, metadata
from marketshift.pretraining import ssl
from marketshift.training import trainer as T

CPU = torch.device("cpu")
HP = {"width": 16, "dropout": 0.0, "layers": 1}


def test_log_space_loss_is_the_pinball_loss_of_log_costs():
    p = make_panel(120)
    a = [p.features.index(f"log_cost60_{t}") for t in p.targets]
    torch.manual_seed(0)
    m = T.QuantileForecaster("tcn", T.fit_normalizer(p), a, L, HP).eval()
    torch.nn.init.normal_(m.head.weight, std=0.3)
    d = T.DevicePanel(p, CPU)
    x = d.x(torch.arange(d.n))
    q = m(x).detach().numpy().astype(float)
    got = float(T.quantile_loss(m, x, d.y, torch.tensor([0.05, 0.5, 0.95]), "log").detach())
    assert np.isclose(got, np.nanmean(pinball(np.log(p.y), np.log(q))), rtol=1e-4)


def test_normaliser_uses_decision_rows_only():
    p = make_panel(200)
    q = p.subset(np.flatnonzero(p.row < 100))
    for s in q.sessions:
        s.X[100:] = 1e6
    assert float(T.fit_normalizer(q).mean.abs().max()) < 10


def test_training_returns_the_best_validation_epoch(monkeypatch):
    p, v = make_panel(200), make_panel(120, 1)
    values = iter([0.5, 0.2, 0.9, 0.8])
    states = []

    def fake(_p, _q):
        return next(values)

    real = T.predict
    monkeypatch.setattr(T, "predict", lambda m, *a: (states.append({k: w.clone() for k, w in m.state_dict().items()}), real(m, *a))[1])
    m, info = T.train(p, v, "tcn", HP, {"epochs": 4, "patience": 5, "batch": 64}, 0, CPU, verbose=False, score=fake)
    assert info["best_val_pinball"] == 0.2
    for k, w in m.state_dict().items():
        assert torch.equal(w, states[1][k])
    assert not torch.equal(m.head.weight, states[3]["head.weight"])


def test_activity_targets_cover_exactly_the_next_horizon(monkeypatch):
    monkeypatch.setattr(ssl, "ACTIVITY", ("a", "b"))
    p = make_panel(100, assets=("AAA",))
    y = ssl.activity_targets(p)
    X = np.nan_to_num(p.sessions[0].X.astype(float))
    for i in (0, 11, len(p) - 1):
        r = p.row[i]
        np.testing.assert_allclose(y[i, 0], X[r + 1 : r + 1 + H, 0].mean(), rtol=1e-4, atol=1e-5)


def test_exported_network_matches_pytorch(tmp_path):
    import onnxruntime as ort

    p = make_panel(150)
    x = p.windows(np.arange(len(p)))
    for arch in ("tcn", "transformer", "lstm"):
        m, _ = T.train(p, p, arch, HP, {"epochs": 1, "batch": 64}, 0, CPU, verbose=False)
        f = tmp_path / f"{arch}.onnx"
        export_torch(m.eval(), f, metadata(arch, p.features, p.targets, L, H, 1))
        got = ort.InferenceSession(str(f), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
        with torch.no_grad():
            np.testing.assert_allclose(got, m(torch.from_numpy(x)).numpy(), rtol=1e-4)


LGBM = """
import pathlib, sys, numpy as np, onnxruntime as ort
sys.path.insert(0, "tests/unit")
from test_scoring import make_panel, L, H
from marketshift.models.baselines import LGBMQuantile
from marketshift.export.onnx_export import export_lightgbm, metadata
p = make_panel(1500)
m = LGBMQuantile({"num_leaves": 31, "learning_rate": 0.1, "min_data_in_leaf": 5}).fit(p, None, 60)
export_lightgbm(m, pathlib.Path(sys.argv[1]), metadata("lgbm", p.features, p.targets, L, H, 1))
got = ort.InferenceSession(sys.argv[1], providers=["CPUExecutionProvider"]).run(None, {"x": p.windows(np.arange(len(p)))})[0]
print(float(np.abs(got / m.predict(p) - 1).max()))
"""


def test_exported_lightgbm_matches_python_on_every_row(tmp_path):
    # A separate process: LightGBM and PyTorch must not share one.
    r = subprocess.run([sys.executable, "-W", "ignore", "-c", LGBM, str(tmp_path / "m.onnx")], capture_output=True, text=True, cwd=ROOT, check=False)
    assert r.returncode == 0, r.stderr[-2000:]
    assert json.loads(r.stdout) < 1e-4
