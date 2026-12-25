"""Supervised quantile training on device-resident session tensors (windows are gathered, never materialised)."""
from __future__ import annotations

import math
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from marketshift.datasets.panel import Panel
from marketshift.evaluation.metrics import QUANTILES, pinball
from marketshift.models.neural import Normalizer, QuantileForecaster, count_params

DEFAULT_TRAIN = {"lr": 1e-3, "weight_decay": 0.01, "batch": 1024, "epochs": 12, "patience": 3, "clip": 1.0, "warmup": 0.05,
                 "loss": "log", "epoch_samples": 100_000}


def pick_device(name: str | None = None) -> torch.device:
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def fit_normalizer(p: Panel) -> Normalizer:
    """Mean and sd over the rows used as decision points of the TRAINING panel only."""
    X = p.last.astype(np.float64)
    sd = np.nanstd(X, 0)
    return Normalizer(torch.tensor(np.nan_to_num(np.nanmean(X, 0))), torch.tensor(np.where(sd > 1e-6, sd, 1.0)))


class DevicePanel:
    """All sessions concatenated on the device; a batch is a gather of absolute row indices."""

    def __init__(self, p: Panel, device: torch.device) -> None:
        off = np.cumsum([0] + [len(s.ts) for s in p.sessions])
        self.X = torch.from_numpy(np.concatenate([s.X for s in p.sessions])).to(device)
        self.row = torch.from_numpy(off[p.sid] + p.row).to(device)
        self.y = torch.from_numpy(p.y.astype(np.float32)).to(device)
        self.off = torch.arange(-p.context + 1, 1, device=device)
        self.n = len(p)

    def x(self, idx: Tensor) -> Tensor:
        return self.X[self.row[idx][:, None] + self.off]


def quantile_loss(model: QuantileForecaster, x: Tensor, y: Tensor, taus: Tensor, space: str) -> Tensor:
    """Pinball loss relative to the anchor, in log space or in ratio space; unfillable targets are masked."""
    q, a = model.log_quantiles(x)
    m = ~torch.isnan(y)
    t = torch.log(torch.where(m, y, torch.ones_like(y)).clamp_min(1e-4)) - a
    if space == "ratio":
        q, t = torch.exp(q.clamp(max=6)), torch.exp(t.clamp(max=6))
    d = t[..., None] - q
    loss = torch.maximum(taus * d, (taus - 1) * d).mean(-1)
    return (loss * m).sum() / m.sum().clamp_min(1)


@torch.no_grad()
def predict(model: nn.Module, p: Panel, device: torch.device, batch: int = 4096) -> np.ndarray:
    model.eval()
    d = DevicePanel(p, device)
    return np.concatenate([model(d.x(torch.arange(i, min(i + batch, d.n), device=device))).float().cpu().numpy()
                           for i in range(0, d.n, batch)]).astype(np.float64)


def cell_score(p: Panel, q: np.ndarray) -> float:
    """Primary metric: bps pinball averaged equally over asset x target cells."""
    pl, a = pinball(p.y, q), p.asset
    return float(np.mean([np.nanmean(pl[a == k, j]) for k in np.unique(a) for j in range(p.y.shape[1]) if np.isfinite(pl[a == k, j]).any()]))


def relative_cell_score(p: Panel, q: np.ndarray) -> float:
    """As cell_score, but each cell is divided by its mean cost, so thin assets with large costs do not dominate."""
    pl, a = pinball(p.y, q), p.asset
    return float(np.mean([np.nanmean(pl[a == k, j]) / np.nanmean(p.y[a == k, j]) for k in np.unique(a) for j in range(p.y.shape[1])
                          if np.isfinite(pl[a == k, j]).any()]))


def seed_all(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def train(train_p: Panel, val_p: Panel, arch: str, hp: dict[str, Any], tr: dict[str, Any] | None = None, seed: int = 0,
          device: torch.device | None = None, encoder_state: dict[str, Tensor] | None = None, freeze: bool = False,
          normalizer: Normalizer | None = None, init_state: dict[str, Tensor] | None = None,
          verbose: bool = True, score: Callable[[Panel, np.ndarray], float] = cell_score) -> tuple[QuantileForecaster, dict[str, Any]]:
    """Returns the best-validation model and its history. Selection uses the primary metric on `val_p` only."""
    tr = {**DEFAULT_TRAIN, **(tr or {})}
    device = device or pick_device()
    seed_all(seed)
    anchor = [train_p.features.index(f"log_cost60_{t}") for t in train_p.targets]
    model = QuantileForecaster(arch, normalizer or fit_normalizer(train_p), anchor, train_p.context, hp).to(device)
    if init_state is not None:  # fine-tuning keeps the source scaler and head
        model.load_state_dict(init_state)
    if encoder_state is not None:
        model.encoder.load_state_dict(encoder_state)
    if freeze:
        for w in model.encoder.parameters():
            w.requires_grad_(False)
    data = DevicePanel(train_p, device)
    taus = torch.tensor(QUANTILES, device=device, dtype=torch.float32)
    opt = torch.optim.AdamW([w for w in model.parameters() if w.requires_grad], lr=tr["lr"], weight_decay=tr["weight_decay"])
    n_ep = min(data.n, tr["epoch_samples"])  # neighbouring decisions overlap heavily; draw a fresh subset per epoch
    per = max(1, math.ceil(n_ep / tr["batch"]))
    total = tr["epochs"] * per
    warm = max(1, int(tr["warmup"] * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    gen = torch.Generator().manual_seed(seed)
    best, best_state, bad = math.inf, None, 0
    hist: list[dict[str, float]] = []
    t0 = time.time()
    for ep in range(tr["epochs"]):
        model.train()
        perm = torch.randperm(data.n, generator=gen)[:n_ep].to(device)
        run = torch.zeros((), device=device)
        for i in range(0, n_ep, tr["batch"]):
            idx = perm[i : i + tr["batch"]]
            loss = quantile_loss(model, data.x(idx), data.y[idx], taus, tr["loss"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), tr["clip"])
            opt.step()
            sched.step()
            run += loss.detach() * len(idx)
        tl = float(run) / n_ep
        if not math.isfinite(tl):
            raise FloatingPointError(f"training diverged at epoch {ep}")
        v = score(val_p, predict(model, val_p, device))
        hist.append({"epoch": ep, "train_loss": tl, "val_pinball": v, "seconds": time.time() - t0})
        if verbose:
            print(f"  {arch} s{seed} ep{ep} train {tl:.5f} val {v:.5f} {time.time() - t0:.0f}s", flush=True)
        if v < best - 1e-6:
            best, bad = v, 0
            best_state = {k: w.detach().cpu().clone() for k, w in model.state_dict().items()}
        else:
            bad += 1
            if bad >= tr["patience"]:
                break
    assert best_state is not None
    model.load_state_dict(best_state)
    return model, {"history": hist, "best_val_pinball": best, "train_seconds": time.time() - t0, "params": count_params(model),
                   "device": device.type, "train_config": tr, "hp": hp, "seed": seed, "arch": arch}


def save_checkpoint(path: Path, model: QuantileForecaster, p: Panel, info: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": model.state_dict(), "arch": info["arch"], "hp": info["hp"], "features": p.features, "targets": p.targets,
                "context": p.context, "horizon": p.horizon, "seed": info["seed"]}, path)


def load_checkpoint(path: Path) -> tuple[QuantileForecaster, dict[str, Any]]:
    """weights_only=True: checkpoints are tensors and plain containers, never arbitrary pickles."""
    c = torch.load(path, map_location="cpu", weights_only=True)
    n = len(c["features"])
    m = QuantileForecaster(c["arch"], Normalizer(torch.zeros(n), torch.ones(n)),
                           [c["features"].index(f"log_cost60_{t}") for t in c["targets"]], c["context"], c["hp"])
    m.load_state_dict(c["state"])
    return m.eval(), c
