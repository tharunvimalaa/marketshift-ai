"""Single-row latency of the same model through Python ONNX Runtime and its training framework (one model per process)."""
import json
import pickle
import sys
import time

import numpy as np

from marketshift.config import ART

name, iters = sys.argv[1], int(sys.argv[2])
d, ck = ART / "onnx/hf", ART / "checkpoints/hf"
par = json.loads((d / f"{name}.parity.json").read_text())["meta"]
F, L = len(par["features"].split(",")), par["context"]
x = np.fromfile(d / "bench_input.f32", "<f4").reshape(-1, L, F)


def stats(f, runtime: str) -> dict:
    for k in range(50):
        f(x[k % len(x) :][:1])
    t = []
    for k in range(iters):
        b = x[k % len(x) :][:1]
        s = time.perf_counter()
        f(b)
        t.append(1e6 * (time.perf_counter() - s))
    return {"runtime": runtime, "threads": 1, "iters": iters, **{f"p{q}_us": float(np.percentile(t, q)) for q in (50, 95, 99)}}


out = []
if (ck / f"{name}.pt").exists():
    import torch

    from marketshift.training.trainer import load_checkpoint

    torch.set_num_threads(1)
    m, _ = load_checkpoint(ck / f"{name}.pt")
    with torch.inference_mode():
        note = "default backend"
        try:
            m(torch.from_numpy(x[:1]))
        except RuntimeError:  # oneDNN cannot build an LSTM primitive for one row on this platform
            torch.backends.mkldnn.enabled = False
            note = "oneDNN disabled: it fails for a single row"
        out.append(stats(lambda b: m(torch.from_numpy(b)).numpy(), "pytorch") | {"note": note})
else:
    m = pickle.loads((ck / f"{name}.pkl").read_bytes())
    bs = [b for _, b in sorted(m.boosters.items())]

    def lgb(b):  # same tabular summary as the exported graph
        t = np.concatenate([b[:, -1], np.nanmean(b, 1), b[:, -1] - b[:, L - 1 - L // 2]], 1)
        return [q.predict(t, num_threads=1) for q in bs]

    out.append(stats(lgb, "lightgbm"))
import onnxruntime as ort

o = ort.SessionOptions()
o.intra_op_num_threads = 1
s = ort.InferenceSession(str(d / f"{name}.onnx"), o, providers=["CPUExecutionProvider"])
out.append(stats(lambda b: s.run(None, {"x": b}), "python_ort"))
print(json.dumps(out))
