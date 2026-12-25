"""Response models for the parts of the API that carry forecasts and market state."""
from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class Mode(StrEnum):
    live = "live"
    historical = "historical"
    synthetic = "synthetic"


class SideName(StrEnum):
    buy = "buy"
    sell = "sell"


class Snapshot(BaseModel):
    mode: Mode
    instrument: str
    exchange: str
    observation_ts: int = Field(description="Grid time in microseconds; the row holds all events received up to it")
    valid: bool
    freshness_s: float | None
    mid: float | None
    spread_bps: float | None = None
    imbalance: float | None = None
    ofi: float | None = None
    rv_bps: float | None = None
    costs: dict[str, float | None] = {}
    regime: dict[str, str] = {}


class Prediction(BaseModel):
    mode: Mode
    instrument: str
    exchange: str
    observation_ts: int
    available_ts: int = Field(description="When the forecast could first be used")
    freshness_s: float | None
    model_version: str
    horizon_s: int
    side: SideName
    notional: float
    quantity: float | None
    cost_now_bps: float | None
    median_bps: float
    lower_bps: float
    upper_bps: float
    nominal_coverage: float
    calibration: str
    regime: dict[str, str]
    abstain: bool
    abstain_reasons: list[str]
    note: str | None = None
    experimental: bool = Field(False, description="Made by an unreleased candidate model that was switched on by hand")


class Book(BaseModel):
    mode: Mode
    instrument: str
    ts: int
    bids: list[tuple[float, float]]
    asks: list[tuple[float, float]]


class JobRequest(BaseModel):
    template: str


class Job(BaseModel):
    id: str
    template: str
    status: str
    started: float
    finished: float | None = None
    returncode: int | None = None
    log_tail: list[str] = []


JSON = dict[str, Any]
