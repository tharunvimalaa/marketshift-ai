"""Compact causal sequence models with a shared input normaliser and ordered quantile head.

forward(x): batch x context x features of RAW engine features -> batch x targets x 3 in basis points.
Everything needed at inference (scaling, missing-value handling, cost anchor) is inside the module.
"""
from __future__ import annotations

import math
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class Normalizer(nn.Module):
    """Standardises with training statistics, clips to +-8 sd, and maps missing values to the mean."""

    def __init__(self, mean: Tensor, std: Tensor) -> None:
        super().__init__()
        self.register_buffer("mean", mean.float())
        self.register_buffer("std", std.float())

    def forward(self, x: Tensor) -> Tensor:
        z = (x - self.mean) / self.std
        z = torch.where(torch.isnan(z), torch.zeros_like(z), z)
        return z.clamp(-8.0, 8.0)


class CausalConv(nn.Module):
    def __init__(self, ch: int, kernel: int, dilation: int, dropout: float) -> None:
        super().__init__()
        self.pad = (kernel - 1) * dilation
        self.c1 = nn.Conv1d(ch, ch, kernel, dilation=dilation)
        self.c2 = nn.Conv1d(ch, ch, 1)
        self.norm = nn.GroupNorm(1, ch)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        h = F.gelu(self.c1(F.pad(x, (self.pad, 0))))
        return x + self.drop(self.c2(self.norm(h)))


class TCNEncoder(nn.Module):
    """Residual dilated causal convolutions; receptive field = 1 + (kernel-1) * sum(dilations).

    GroupNorm mixes time steps inside the (fully historical) window, so causality holds at window level: the
    encoder never receives anything after the decision row.
    """

    def __init__(self, n_in: int, width: int = 64, kernel: int = 5, dilations: tuple[int, ...] = (1, 2, 4, 8), dropout: float = 0.1) -> None:
        super().__init__()
        self.inp = nn.Conv1d(n_in, width, 1)
        self.blocks = nn.ModuleList([CausalConv(width, kernel, d, dropout) for d in dilations])
        self.width = width
        self.receptive_field = 1 + (kernel - 1) * sum(dilations)

    def forward(self, x: Tensor) -> Tensor:
        h = self.inp(x.transpose(1, 2))
        for b in self.blocks:
            h = b(h)
        return h.transpose(1, 2)


class Block(nn.Module):
    """Pre-norm transformer block. Attention is bidirectional within the historical window."""

    def __init__(self, d: int, heads: int, ff: int, dropout: float) -> None:
        super().__init__()
        self.heads = heads
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.out = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(ff, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        b, n, d = x.shape
        q, k, v = self.qkv(self.n1(x)).reshape(b, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4).unbind(0)
        a = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, d)
        x = x + self.drop(self.out(a))
        return x + self.drop(self.ff(self.n2(x)))


class TransformerEncoder(nn.Module):
    def __init__(self, n_in: int, context: int, width: int = 96, layers: int = 4, heads: int = 4, ff: int = 384, dropout: float = 0.1) -> None:
        super().__init__()
        self.inp = nn.Linear(n_in, width)
        pos = torch.arange(context).float()[:, None]
        div = torch.exp(torch.arange(0, width, 2).float() * (-math.log(1e4) / width))
        pe = torch.zeros(context, width)
        pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
        self.register_buffer("pe", pe)
        self.blocks = nn.ModuleList([Block(width, heads, ff, dropout) for _ in range(layers)])
        self.norm = nn.LayerNorm(width)
        self.width = width

    def forward(self, x: Tensor) -> Tensor:
        h = self.inp(x) + self.pe
        for b in self.blocks:
            h = b(h)
        return self.norm(h)


class LSTMEncoder(nn.Module):
    def __init__(self, n_in: int, width: int = 64, layers: int = 1, dropout: float = 0.1) -> None:
        super().__init__()
        self.rnn = nn.LSTM(n_in, width, layers, batch_first=True, dropout=dropout if layers > 1 else 0.0)
        self.width = width

    def forward(self, x: Tensor) -> Tensor:
        return self.rnn(x)[0]


def build_encoder(arch: str, n_in: int, context: int, hp: dict[str, Any]) -> nn.Module:
    hp = dict(hp)
    if arch == "tcn":
        return TCNEncoder(n_in, hp.get("width", 64), hp.get("kernel", 5), tuple(hp.get("dilations", (1, 2, 4, 8))), hp.get("dropout", 0.1))
    if arch == "transformer":
        w = hp.get("width", 96)
        return TransformerEncoder(n_in, context, w, hp.get("layers", 4), hp.get("heads", 4), hp.get("ff", 4 * w), hp.get("dropout", 0.1))
    if arch == "lstm":
        return LSTMEncoder(n_in, hp.get("width", 64), hp.get("layers", 1), hp.get("dropout", 0.1))
    raise ValueError(f"unknown architecture {arch}")


class QuantileForecaster(nn.Module):
    """Encoder + pooled representation + linear skip from the last observation + ordered quantile head.

    Predicts log(y / anchor); anchor is the trailing 60-sample mean cost of the same (size, side). The median
    head starts at zero, so an untrained model equals the rolling-mean baseline.
    """

    def __init__(self, arch: str, normalizer: Normalizer, anchor_idx: list[int], context: int, hp: dict[str, Any]) -> None:
        super().__init__()
        n_in = normalizer.mean.numel()
        self.norm = normalizer
        self.encoder = build_encoder(arch, n_in, context, hp)
        self.register_buffer("anchor_idx", torch.tensor(anchor_idx))
        self.register_buffer("anchor_default", normalizer.mean[anchor_idx].clone())
        self.targets = len(anchor_idx)
        d = 2 * self.encoder.width
        self.drop = nn.Dropout(hp.get("dropout", 0.1))
        self.head = nn.Linear(d, 3 * self.targets)
        self.skip = nn.Linear(n_in, 3 * self.targets, bias=False)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.skip.weight)
        with torch.no_grad():
            self.head.bias.zero_()

    def represent(self, z: Tensor) -> Tensor:
        h = self.encoder(z)
        return torch.cat([h[:, -1], h.mean(1)], -1)

    def log_quantiles(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """(log quantiles relative to the anchor, log anchor)."""
        z = self.norm(x)
        a = x[:, -1].index_select(1, self.anchor_idx)
        a = torch.where(torch.isnan(a), self.anchor_default.expand_as(a), a)
        o = (self.head(self.drop(self.represent(z))) + self.skip(z[:, -1])).reshape(-1, self.targets, 3)
        med = o[..., 1]
        lo, hi = med - F.softplus(o[..., 0]), med + F.softplus(o[..., 2])
        return torch.stack([lo, med, hi], -1), a

    def forward(self, x: Tensor) -> Tensor:
        q, a = self.log_quantiles(x)
        return torch.exp(q + a[..., None])


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
