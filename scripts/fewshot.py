"""E07b: adaptation to the reserved asset. Labels come from its first hours only; testing starts after a one-hour gap."""
import argparse
import json

import numpy as np

from marketshift.config import ART, load_config
from marketshift.datasets.panel import load_panel
from marketshift.evaluation.metrics import summarize
from marketshift.registry import record
from marketshift.training.trainer import load_checkpoint, pick_device, predict, train

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--profile", default="local")
p.add_argument("--hours", nargs="+", type=int, default=[1, 2, 6])
p.add_argument("--seeds", type=int, default=3)
a = p.parse_args()
cfg, dev = load_config(a.profile), pick_device()
sol = load_panel(cfg, "hf", "test", reserved=True)
sol = sol.subset(np.array([s.date for s in sol.sessions])[sol.sid] == "2026-01-01")
hour = (sol.ts // 1_000_000 % 86_400) / 3600
end = hour + sol.horizon / 3600
start = hour - sol.context / 3600
test = sol.subset(start >= max(a.hours) + 1)
sel = json.loads((ART / "selection_hf.json").read_text())
arch_of = {m: f for f, ms in sel["families"].items() for m in ms}
src = min(arch_of, key=lambda m: sel["val"][m])  # best neural model on BTC/ETH validation
model, ck = load_checkpoint(ART / f"checkpoints/hf/{src}.pt")
state = {k: v.clone() for k, v in model.state_dict().items()}
rows = []


def add(variant: str, hours: int, seed: int, q: np.ndarray) -> None:
    s = summarize(test.y, q, test.asset, test.targets)
    rows.append({"variant": variant, "hours": hours, "seed": seed, "pinball": s["pinball"], "mae": s["mae"], "coverage": s["coverage"]})
    print(f"{variant:28s} h={hours} s{seed} pinball {s['pinball']:.5f} mae {s['mae']:.5f}", flush=True)


add("zero-shot", 0, 0, predict(model.to(dev), test, dev))
for h in a.hours:
    ad = sol.subset(end <= h)
    cut = ad.ts[int(0.8 * len(ad))]
    tr = ad.subset(ad.ts + sol.horizon * 1_000_000 < cut)  # early stopping uses the last fifth of the labelled hours
    va = ad.subset(ad.ts - sol.context * 1_000_000 >= cut)
    for seed in range(a.seeds):
        base = {"batch": 64, "epochs": 15, "patience": 4}
        m, _ = train(tr, va, ck["arch"], ck["hp"], base | {"lr": 1e-4}, seed, dev, normalizer=model.norm, init_state=state, verbose=False)
        add("fine-tuned from BTC/ETH", h, seed, predict(m, test, dev))
        m, _ = train(tr, va, ck["arch"], ck["hp"], base | {"lr": 1e-3}, seed, dev, verbose=False)
        add("trained from scratch", h, seed, predict(m, test, dev))
agg = []
for v, h in dict.fromkeys((r["variant"], r["hours"]) for r in rows):
    x = [r for r in rows if (r["variant"], r["hours"]) == (v, h)]
    agg.append({"variant": v, "hours": h, **{k: float(np.mean([r[k] for r in x])) for k in ("pinball", "mae", "coverage")}, "sd": float(np.std([r["pinball"] for r in x]))})
record("hf-fewshot", "transfer", {"dataset": "hf", "source": src, "n_test": len(test), "rows": agg, "runs": rows}, vars(a))
