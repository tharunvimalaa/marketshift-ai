"""Self-supervised pretraining of the sequence encoder.

Masked reconstruction hides contiguous time blocks (interpolation from both neighbours is hard inside a block)
and whole feature groups. Only values that were observed and then hidden on purpose enter the loss. Activity
forecasting predicts aggregates over the NEXT horizon from the pooled representation; those targets are computed
from the training sessions only. Inspired by LOBRE (arXiv 2612.30442), adapted from L3 messages to L2 samples:
this is not a reproduction.
"""
from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from marketshift.datasets.panel import Panel
from marketshift.models.neural import build_encoder
from marketshift.training.trainer import DevicePanel, fit_normalizer, seed_all

ACTIVITY = ("ofi_1", "log_trades_1", "log_spread_bps", "log_usd_bid_10bps", "log_usd_ask_10bps", "ret_1_bps")


def activity_targets(p: Panel) -> np.ndarray:
    """N x len(ACTIVITY): next-horizon mean flow and trades, change in mean spread/depth, log realised volatility."""
    out = np.empty((len(p), len(ACTIVITY)), np.float32)
    h = p.horizon
    for i, s in enumerate(p.sessions):
        m = p.sid == i
        r = p.row[m]
        for j, name in enumerate(ACTIVITY):
            x = np.nan_to_num(s.X[:, p.features.index(name)].astype(np.float64))
            v = x**2 if name == "ret_1_bps" else x
            c = np.concatenate([[0], np.cumsum(v)])
            fut = (c[r + 1 + h] - c[r + 1]) / h
            if name == "ret_1_bps":
                fut = 0.5 * np.log(np.maximum(fut, 0) + 1e-4)
            elif name.startswith(("log_spread", "log_usd")):
                fut = fut - x[r]
            out[m, j] = fut
    return out


def block_mask(b: int, n: int, f: int, gen: torch.Generator, block: int = 8, p_time: float = 0.3, p_feat: float = 0.15) -> Tensor:
    """True = hidden. Time blocks hide all features; feature masks hide one column for the whole window."""
    nb = math.ceil(n / block)
    t = (torch.rand(b, nb, generator=gen) < p_time).repeat_interleave(block, 1)[:, :n]
    return t[:, :, None] | (torch.rand(b, 1, f, generator=gen) < p_feat)


class Pretrainer(nn.Module):
    def __init__(self, arch: str, n_in: int, context: int, hp: dict[str, Any]) -> None:
        super().__init__()
        self.encoder = build_encoder(arch, n_in, context, hp)
        w = self.encoder.width
        self.mask_token = nn.Parameter(torch.zeros(n_in))
        self.recon = nn.Linear(w, n_in)
        self.activity = nn.Linear(2 * w, len(ACTIVITY))

    def masked_loss(self, z: Tensor, observed: Tensor, mask: Tensor) -> Tensor:
        h = self.recon(self.encoder(torch.where(mask, self.mask_token.expand_as(z), z)))
        hit = mask & observed
        return (F.smooth_l1_loss(h, z, reduction="none") * hit).sum() / hit.sum().clamp_min(1)

    def activity_loss(self, z: Tensor, y: Tensor) -> Tensor:
        h = self.encoder(z)
        return F.smooth_l1_loss(self.activity(torch.cat([h[:, -1], h.mean(1)], -1)), y)


def interpolation_error(z: np.ndarray, mask: np.ndarray) -> float:
    """Smooth-L1 of linear interpolation across the hidden cells: the trivial solution the encoder must beat."""
    n = z.shape[1]
    err, cnt = 0.0, 0
    t = np.arange(n)
    for b in range(len(z)):
        for f in range(z.shape[2]):
            m = mask[b, :, f]
            if m.any() and not m.all():
                d = np.abs(np.interp(t[m], t[~m], z[b, ~m, f]) - z[b, m, f])
                err += np.where(d < 1, 0.5 * d**2, d - 0.5).sum()
                cnt += int(m.sum())
    return err / max(cnt, 1)


def pretrain(tr: Panel, va: Panel, arch: str, hp: dict[str, Any], *, w_mask: float, w_activity: float, epochs: int = 8,
             samples: int = 100_000, batch: int = 1024, lr: float = 1e-3, seed: int = 0,
             device: torch.device | None = None) -> tuple[dict[str, Tensor], dict[str, Any]]:
    """Returns the encoder weights with the best held-out pretraining loss (validation panel) and the history."""
    device = device or torch.device("cpu")
    seed_all(seed)
    norm = fit_normalizer(tr).to(device)
    n_in = len(tr.features)
    model = Pretrainer(arch, n_in, tr.context, hp).to(device)
    data, vdata = DevicePanel(tr, device), DevicePanel(va, device)
    ya, yv = activity_targets(tr), activity_targets(va)
    mu, sd = ya.mean(0), ya.std(0) + 1e-6
    ya_t, yv_t = (torch.from_numpy(((a - mu) / sd).clip(-8, 8)).to(device) for a in (ya, yv))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    n_ep = min(samples, data.n)
    total = epochs * math.ceil(n_ep / batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=total, pct_start=0.05)
    gen = torch.Generator().manual_seed(seed)

    def losses(d: DevicePanel, y: Tensor, idx: Tensor, g: torch.Generator) -> tuple[Tensor, Tensor]:
        x = d.x(idx)
        z, obs = norm(x), ~torch.isnan(x)
        zero = torch.zeros((), device=device)
        m = model.masked_loss(z, obs, block_mask(len(idx), z.shape[1], n_in, g).to(device)) if w_mask else zero
        return m, model.activity_loss(z, y[idx]) if w_activity else zero

    vi = torch.linspace(0, vdata.n - 1, min(8192, vdata.n), device=device).long()
    hist, best, state, t0 = [], math.inf, None, time.time()
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(data.n, generator=gen)[:n_ep].to(device)
        for i in range(0, n_ep, batch):
            lm, la = losses(data, ya_t, perm[i : i + batch], gen)
            loss = w_mask * lm + w_activity * la
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        model.eval()
        with torch.no_grad():
            g = torch.Generator().manual_seed(123)
            parts = [losses(vdata, yv_t, vi[i : i + batch], g) for i in range(0, len(vi), batch)]
        lm, la = (float(torch.stack([x[k] for x in parts]).mean()) for k in (0, 1))
        hist.append({"epoch": ep, "val_mask": lm, "val_activity": la, "seconds": time.time() - t0})
        print(f"  pretrain mask={w_mask} act={w_activity} ep{ep} val mask {lm:.4f} activity {la:.4f} {time.time() - t0:.0f}s", flush=True)
        if w_mask * lm + w_activity * la < best:
            best = w_mask * lm + w_activity * la
            state = {k: v.detach().cpu().clone() for k, v in model.encoder.state_dict().items()}
    info: dict[str, Any] = {"history": hist, "seconds": time.time() - t0, "activity_zero_loss": float(F.smooth_l1_loss(yv_t, torch.zeros_like(yv_t)))}
    if w_mask:
        g = torch.Generator().manual_seed(123)
        z = norm(vdata.x(vi[:256])).cpu().numpy()
        info["interpolation_loss"] = interpolation_error(z, block_mask(len(z), z.shape[1], n_in, g).numpy())
    assert state is not None
    return state, info
