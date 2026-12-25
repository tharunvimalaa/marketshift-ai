"""Versioned local API. Binds to localhost by default and exposes no trading, shell or account functionality."""
from __future__ import annotations

import asyncio
import collections
import contextlib
import json
import logging
import math
import os
import subprocess
import sys
import time
import uuid
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import polars as pl
import psutil
from fastapi import FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.datastructures import Headers

from marketshift.api.live import MIN_MATURED_TIMES, Forecaster, Instrument, LiveService, candidate
from marketshift.api.schemas import Book, Job, JobRequest, Mode, Prediction, SideName, Snapshot
from marketshift.api.store import NotFound, NotReady, Store
from marketshift.config import ROOT
from marketshift.drift.detectors import REGIMES
from marketshift.registry import clean

LOGS: collections.deque[dict[str, Any]] = collections.deque(maxlen=300)


class _Ring(logging.Handler):
    def emit(self, r: logging.LogRecord) -> None:
        LOGS.append({"ts": r.created, "level": r.levelname, "logger": r.name, "message": r.getMessage()[:500]})


log = logging.getLogger("marketshift")
log.setLevel(logging.INFO)
if not any(isinstance(h, _Ring) for h in log.handlers):
    log.addHandler(_Ring())

STORES = {Mode.historical: Store("local", ROOT / "artifacts"), Mode.synthetic: Store("smoke", ROOT / "artifacts/smoke")}
_hf = STORES[Mode.historical].hf
LIVE = LiveService(ROOT / "artifacts", [*_hf["assets"], _hf["reserved_asset"]], [float(x) for x in _hf["notionals"]],
                   sorted({_hf["horizon_s"], *_hf["secondary_horizons_s"]}))
STARTED = time.time()
LATENCY: collections.deque[float] = collections.deque(maxlen=2000)
REQUESTS: collections.Counter[str] = collections.Counter()


@contextlib.asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    log.info("api started")
    try:
        yield
        await LIVE.stop()
    finally:
        for j in JOBS.values():
            j.cancel()


app = FastAPI(title="MarketShift AI", version="1.0", lifespan=lifespan)


def foreign(h: Headers) -> bool:
    """True if a browser sent this request for a page of another site or port. Reads count too: opening a live view starts the feed.
    The Vite servers proxy the API and keep the Host header, so their pages are same-origin. Tools like curl send neither header."""
    origin = h.get("origin")
    if origin is not None and origin.split("//")[-1] != h.get("host"):
        return True
    return h.get("sec-fetch-site", "none") not in ("none", "same-origin")


@app.middleware("http")
async def timing(request: Request, call_next: Any) -> Any:
    t = time.perf_counter()
    if request.url.path not in ("/", "/health") and not request.url.path.startswith("/assets/") and foreign(request.headers):
        r = JSONResponse({"error": "forbidden", "detail": "requests from other sites are refused"}, 403)
    else:
        try:
            r = await call_next(request)
        except Exception as e:
            log.exception("%s %s failed", request.method, request.url.path)
            r = JSONResponse({"error": "internal", "detail": f"Internal error ({type(e).__name__}); see the server log."}, 500)
    r.headers["X-Frame-Options"] = "DENY"  # another local page could otherwise frame the app and get its buttons clicked
    r.headers["Content-Security-Policy"] = "frame-ancestors 'none'"
    LATENCY.append(1e3 * (time.perf_counter() - t))
    REQUESTS["not_ready" if r.status_code == 503 else f"{r.status_code // 100}xx"] += 1
    if r.status_code >= 500 and r.status_code != 503:  # 503 means "not produced yet", an expected answer
        log.error("%s %s -> %s", request.method, request.url.path, r.status_code)
    return r


# Added last, so it runs first: a hostname rebound to 127.0.0.1 is refused before anything else.
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])


@app.exception_handler(NotFound)
async def _nf(_: Request, e: NotFound) -> JSONResponse:
    return JSONResponse({"error": "not_found", "detail": str(e)}, 404)


@app.exception_handler(NotReady)
async def _nr(_: Request, e: NotReady) -> JSONResponse:
    return JSONResponse({"error": "not_ready", "detail": str(e)}, 503)


def store(mode: Mode) -> Store:
    # Research artifacts shown next to live data come from the real-data store.
    return STORES[Mode.historical if mode == Mode.live else mode]


ModeQ = Annotated[Mode, Query()]
DateQ = Annotated[str | None, Query(pattern=r"^\d{4}-\d{2}-\d{2}(T\d{6}Z)?$")]


def live_inst(asset: str) -> Any:
    LIVE.ensure()
    if asset not in LIVE.inst:
        raise NotFound(f"{asset} is not collected live")
    return LIVE.inst[asset]


def need_date(date: str | None) -> str:
    if date is None:
        raise HTTPException(422, "date is required outside live mode")
    return date


def row_at(ts: np.ndarray, t: int | None) -> int:
    """Latest row at or before t (never after it)."""
    if t is None:
        return len(ts) - 1
    i = int(np.searchsorted(ts, t, "right")) - 1
    if i < 0:
        raise NotFound("timestamp precedes the session")
    return i


# ---- service -------------------------------------------------------------------------------------------------
@app.get("/health")
async def health() -> dict[str, Any]:
    return {"status": "ok", "uptime_s": time.time() - STARTED}


@app.get("/ready")
async def ready() -> JSONResponse:
    out: dict[str, Any] = {}
    for m, s in STORES.items():
        checks = {"features": any(a["sessions"] for a in s.assets()), "selection": (s.art / "selection_hf.json").exists(),
                  "metrics": (s.art / "metrics/hf.json").exists(), "simulations": (s.art / "simulations/summary.json").exists()}
        try:
            Instrument("ready", Forecaster(s.art), [float(x) for x in s.hf["notionals"]], sorted({s.hf["horizon_s"], *s.hf["secondary_horizons_s"]}))
            checks["model"] = True
        except (OSError, RuntimeError, KeyError, ValueError):
            checks["model"] = False
        out[m] = checks | {"ready": all(checks.values())}
    return JSONResponse({"modes": out}, 200 if any(v["ready"] for v in out.values()) else 503)


# ---- market --------------------------------------------------------------------------------------------------
@app.get("/api/v1/assets")
def assets(mode: ModeQ = Mode.historical) -> dict[str, Any]:
    s = store(mode)
    a = [{"id": x, "exchange": "coinbase", "reserved": x == _hf["reserved_asset"], "sessions": []} for x in LIVE.products] if mode == Mode.live else s.assets()
    return {"mode": mode, "assets": a, "notionals": s.hf["notionals"], "horizon_s": s.horizon, "horizons_s": sorted({s.horizon, *s.hf["secondary_horizons_s"]})}


def _regime(s: Store, row: dict[str, Any]) -> dict[str, str]:
    try:
        e = s.json("calibration_hf.json")["regime_edges"]
    except NotReady:
        return {}
    return {k: ("low", "mid", "high")[int(np.searchsorted(e[k], row[f"f_{f}"]))] for k, f in REGIMES.items()}


@app.get("/api/v1/market/snapshot")
async def snapshot(asset: str, mode: ModeQ = Mode.historical, date: DateQ = None, ts: int | None = None) -> Snapshot:
    if mode == Mode.live:
        i = live_inst(asset)
        if not i.rows:
            raise NotReady("waiting for the first live snapshot")
        r = i.rows[-1]
        return Snapshot(mode=mode, instrument=asset, exchange="coinbase", observation_ts=r["ts"], valid=r["valid"], mid=r["mid"],
                        freshness_s=(time.time() - i.last_event_us / 1e6) if i.last_event_us else None,
                        **{k: r.get(k) for k in ("spread_bps", "imbalance", "ofi", "rv_bps")},
                        costs=clean(dict(zip(store(mode).targets, r.get("cost", []), strict=False))), regime=i.pred["regime"] if i.pred else {})
    s = store(mode)
    f = s.frame(asset, need_date(date))
    r = f.row(row_at(f["ts"].to_numpy(), ts), named=True)
    ok = r["valid"]
    return Snapshot(mode=mode, instrument=asset, exchange=s.hf["exchange"], observation_ts=r["ts"], valid=ok, freshness_s=r["f_staleness_s"] if ok else None,
                    mid=r["mid"] if ok else None, **(clean({"spread_bps": math.exp(r["f_log_spread_bps"]), "imbalance": r["f_imb_l10"], "ofi": r["f_ofi_10"],
                    "rv_bps": math.exp(r["f_log_rv_60"])}) if ok else {}), costs=clean({t: r[f"cost_{t}"] for t in s.targets}), regime=_regime(s, r) if ok else {})


@app.get("/api/v1/market/history")
async def history(asset: str, mode: ModeQ = Mode.historical, date: DateQ = None, start: int | None = None, end: int | None = None,
                  points: Annotated[int, Query(ge=10, le=5000)] = 1000) -> dict[str, Any]:
    """Columnar series, bucketed to at most `points`. Values are last-in-bucket except OHLC; `ofi` is the engine's
    trailing 10-sample signed-log normalised flow."""
    if mode == Mode.live:
        rows = [r for r in live_inst(asset).rows if (start is None or r["ts"] >= start) and (end is None or r["ts"] <= end)][-points:]
        cols = ("spread_bps", "imbalance", "ofi", "rv_bps")
        return clean({"mode": mode, "step_s": 1, "ts": [r["ts"] for r in rows], "open": [r["mid"] for r in rows], "high": [r["mid"] for r in rows],
                      "low": [r["mid"] for r in rows], "close": [r["mid"] for r in rows], **{c: [r.get(c) for r in rows] for c in cols},
                      "cost": {t: [r["cost"][j] if "cost" in r else None for r in rows] for j, t in enumerate(store(mode).targets)}})
    s = store(mode)
    f = s.frame(asset, need_date(date))
    f = f.filter((pl.col("ts") >= (start or 0)) & (pl.col("ts") <= (end or 2**62)))
    if f.is_empty():
        raise NotFound("no samples in that range")
    step = max(1, -(-len(f) // points))
    g = (f.with_columns(pl.col("mid").fill_nan(None), b=pl.int_range(len(f)) // step).group_by("b", maintain_order=True)
         .agg(pl.col("ts").last(), open=pl.col("mid").first(), high=pl.col("mid").max(), low=pl.col("mid").min(), close=pl.col("mid").last(),
              spread_bps=pl.col("f_log_spread_bps").exp().last(), imbalance=pl.col("f_imb_l10").last(), ofi=pl.col("f_ofi_10").last(),
              rv_bps=pl.col("f_log_rv_60").exp().last(), **{f"c_{t}": pl.col(f"cost_{t}").last() for t in s.targets}))
    d = {k: g[k].to_list() for k in ("ts", "open", "high", "low", "close", "spread_bps", "imbalance", "ofi", "rv_bps")}
    return clean({"mode": mode, "step_s": step, **d, "cost": {t: g[f"c_{t}"].to_list() for t in s.targets}})


@app.get("/api/v1/orderbook")
async def orderbook(asset: str, mode: ModeQ = Mode.historical, date: DateQ = None, ts: int | None = None,
                    levels: Annotated[int, Query(ge=1, le=100)] = 25) -> Book:
    if mode == Mode.live:
        i = live_inst(asset)
        if not i.eng.valid:
            raise NotReady("live book is not synchronised")
        b, a = i.eng.depth(levels)
        return Book(mode=mode, instrument=asset, ts=i.last_event_us, bids=b, asks=a)
    s = store(mode)
    bk, f = s.books(asset, need_date(date)), s.frame(asset, need_date(date))
    i = row_at(bk["ts"].to_numpy(), ts)
    r, mid = bk.row(i, named=True), f["mid"][i]
    if not f["valid"][i]:
        raise NotReady("the recorded book is invalid at that time")
    side = lambda n: [(mid * (1 + r[f"{n}_bps_{k}"] / 1e4), r[f"{n}_qty_{k}"]) for k in range(min(levels, 25)) if math.isfinite(r[f"{n}_bps_{k}"])]
    return Book(mode=mode, instrument=asset, ts=r["ts"], bids=side("bid"), asks=side("ask"))


@app.get("/api/v1/market/heatmap")
def heatmap(asset: str, start: int, end: int, mode: ModeQ = Mode.historical, date: DateQ = None, columns: Annotated[int, Query(ge=10, le=400)] = 200,
            bins: Annotated[int, Query(ge=10, le=80)] = 40) -> dict[str, Any]:
    """Resting notional by distance from mid. Only the 25 recorded levels per side are visible."""
    if mode == Mode.live:
        raise NotFound("heatmap is available for recorded sessions")
    s = store(mode)
    bk, f = s.books(asset, need_date(date)), s.frame(asset, need_date(date))
    t = bk["ts"].to_numpy()
    ix = np.flatnonzero((t >= start) & (t <= end))
    if not len(ix):
        raise NotFound("no samples in that range")
    ix = ix[np.linspace(0, len(ix) - 1, min(columns, len(ix))).astype(int)]
    sub, mid = bk[ix], f["mid"].to_numpy()[ix]
    px = np.stack([sub[f"{n}_bps_{k}"].to_numpy() for n in ("bid", "ask") for k in range(25)], 1)
    qt = np.stack([sub[f"{n}_qty_{k}"].to_numpy() for n in ("bid", "ask") for k in range(25)], 1)
    lim = float(np.nanquantile(np.abs(px), 0.9)) or 1.0
    edges = np.linspace(-lim, lim, bins + 1)
    z = np.zeros((bins, len(ix)))
    b = np.digitize(px, edges) - 1
    ok = (b >= 0) & (b < bins) & np.isfinite(px)
    c = np.broadcast_to(np.arange(len(ix))[:, None], px.shape)
    np.add.at(z, (b[ok], c[ok]), (qt * mid[:, None])[ok])
    return clean({"ts": t[ix], "bps": (edges[:-1] + edges[1:]) / 2, "usd": np.round(z, 0), "levels_per_side": 25})


@app.get("/api/v1/market/trades")
async def trades(asset: str, mode: ModeQ = Mode.historical, date: DateQ = None, ts: int | None = None, limit: Annotated[int, Query(ge=1, le=500)] = 60) -> dict[str, Any]:
    if mode == Mode.live:
        return {"trades": list(live_inst(asset).trades)[-limit:][::-1]}
    t = store(mode).trades(asset, need_date(date))
    n = int(np.searchsorted(t["ts"].to_numpy(), ts, "right")) if ts is not None else len(t)
    return {"trades": t[max(0, n - limit): n].reverse().to_dicts()}


UNSEEN = "The model was not trained on this asset. In tests it showed no advantage here over a simple average of recent costs."


# ---- forecasts -----------------------------------------------------------------------------------------------
def _target(s: Store, side: SideName, notional: float) -> tuple[int, str]:
    name = f"{side.value}_{int(notional)}"
    if name not in s.targets:
        raise HTTPException(422, f"notional must be one of {s.hf['notionals']}")
    return s.targets.index(name), name


def _bits(s: Store, asset: str, date: str, raw: np.ndarray, rows: np.ndarray, j: int) -> list[list[str]]:
    """Abstention reasons, recomputed exactly as in evaluation from calibration thresholds."""
    c, f = s.json("calibration_hf.json"), s.frame(asset, date)
    z = np.nan_to_num(np.stack([f[f"f_{n}"].to_numpy()[rows] for n in c["drift_features"]], 1).astype(float)) - np.array(c["drift_mu"])
    d = np.sqrt(np.einsum("ij,jk,ik->i", z, np.array(c["drift_prec"]), z) / z.shape[1])
    w = np.log(raw[:, j, 2] / raw[:, j, 0]) > c["width_max"][j]
    return [(["interval_too_wide"] if a else []) + (["unusual_market_state"] if b else []) for a, b in zip(w, d > c["drift_max"], strict=True)]


@app.get("/api/v1/predictions/latest")
async def latest(asset: str, side: SideName = SideName.buy, notional: float = 100_000, mode: ModeQ = Mode.historical, date: DateQ = None,
                 ts: int | None = None) -> Prediction:
    s = store(mode)
    j, name = _target(s, side, notional)
    sel = s.selection()
    base = {"mode": mode, "instrument": asset, "horizon_s": s.horizon, "side": side, "notional": notional, "model_version": f"hf-{sel['deployed']}", "nominal_coverage": 0.9,
            "note": UNSEEN if mode != Mode.synthetic and asset == s.hf["reserved_asset"] else None}
    if mode == Mode.live:
        i = live_inst(asset)
        if LIVE.model_error:
            raise NotReady(f"model unavailable: {LIVE.model_error}")
        if i.pred is None:
            raise NotReady(f"collecting context: {sum(i.ok)}/{i.fc.context} valid seconds")
        p, r = i.pred["targets"][j], i.rows[-1]
        base |= {"model_version": i.fc.version, "experimental": LIVE.is_experimental(asset)}
        fresh = time.time() - i.last_event_us / 1e6
        why = p["reasons"] + (["stale_data"] if fresh > 10 else []) + (["few_matured_outcomes"] if i.matured < MIN_MATURED_TIMES * len(i.fc.targets) else [])
        return Prediction(**base, exchange="coinbase", observation_ts=i.pred["ts"], available_ts=i.pred["ts"], freshness_s=fresh, quantity=notional / r["mid"] if r["mid"] else None,
                          cost_now_bps=clean(r["cost"][j]) if "cost" in r else None, median_bps=p["median"], lower_bps=p["lower"], upper_bps=p["upper"],
                          calibration=f"adaptive conformal, {i.matured} matured outcomes this session", regime=i.pred["regime"], abstain=bool(why), abstain_reasons=why)
    d = need_date(date)
    fc, f = s.forecasts(asset, d), s.frame(asset, d)
    k = row_at(fc["ts"], ts)
    if ts is not None and ts - fc["ts"][k] > 60_000_000:
        raise NotReady("no forecast within the last minute of that time")
    t = int(fc["ts"][k])
    row = row_at(f["ts"].to_numpy(), t)
    r, q = f.row(row, named=True), fc["q"][k, j]
    why = _bits(s, asset, d, fc["raw"][k : k + 1], np.array([row]), j)[0]
    return Prediction(**base, exchange=s.hf["exchange"], observation_ts=t, available_ts=t, freshness_s=r["f_staleness_s"], quantity=notional / r["mid"],
                      cost_now_bps=clean(r[f"cost_{name}"]), median_bps=q[1], lower_bps=q[0], upper_bps=q[2],
                      calibration="adaptive conformal (delayed feedback)" if fc["calibrated"] else "uncalibrated quantiles", regime=_regime(s, r), abstain=bool(why), abstain_reasons=why)


@app.get("/api/v1/predictions/series")
async def series(asset: str, side: SideName = SideName.buy, notional: float = 100_000, mode: ModeQ = Mode.historical, date: DateQ = None, start: int | None = None,
           end: int | None = None, retrospective: bool = False, points: Annotated[int, Query(ge=10, le=5000)] = 1000) -> dict[str, Any]:
    """Forecasts by issue time. Realised outcomes are returned only when `retrospective` is set explicitly."""
    s = store(mode)
    j, name = _target(s, side, notional)
    if mode == Mode.live:
        rows = [r for r in live_inst(asset).rows if "forecast" in r][-points:]
        g = lambda k: [r["forecast"][j][k] for r in rows]
        return clean({"ts": [r["ts"] for r in rows], "lower": g("lower"), "median": g("median"), "upper": g("upper"), "cost_now": [r["cost"][j] for r in rows],
                      "abstain": g("abstain"), "horizon_s": s.horizon, "retrospective": False})
    d = need_date(date)
    fc, f = s.forecasts(asset, d), s.frame(asset, d)
    m = np.flatnonzero((fc["ts"] >= (start or 0)) & (fc["ts"] <= (end or 2**62)))
    if not len(m):
        raise NotFound("no forecasts in that range")
    m = m[:: max(1, -(-len(m) // points))]
    t = fc["ts"][m]
    rows_ = np.searchsorted(f["ts"].to_numpy(), t)
    q, why = fc["q"][m, j], _bits(s, asset, d, fc["raw"][m], rows_, j)
    out = {"ts": t, "lower": q[:, 0], "median": q[:, 1], "upper": q[:, 2], "cost_now": f[f"cost_{name}"].to_numpy()[rows_], "abstain": [bool(w) for w in why],
           "reasons": why, "horizon_s": s.horizon, "retrospective": retrospective}
    if retrospective:
        out["actual"] = s.labels(asset, d, f"y{s.horizon}_{name}")[rows_]
    return clean(out)


# ---- research artifacts --------------------------------------------------------------------------------------
@app.get("/api/v1/models")
def models(mode: ModeQ = Mode.historical) -> dict[str, Any]:
    s = store(mode)
    sel = s.selection()
    par = {f.name.removesuffix(".parity.json"): json.loads(f.read_text()) for f in (s.art / "onnx/hf").glob("*.parity.json")}
    ex = {e.get("model"): e for e in s.experiments() if e.get("dataset") == "hf" and e.get("model")}
    keep = ("arch", "params", "hp", "train_config", "train_seconds", "history", "created", "code", "config_hash", "importance", "context", "horizon")
    return {"deployed": sel["deployed"], "rule": sel["rule"], "best_statistical": sel["best_statistical"], "frozen_at": sel["frozen_at"],
            "models": [c | {"parity": par.get(c["name"]), **{k: ex.get(c["name"], {}).get(k) for k in keep}} for c in sel["candidates"]]}


@app.get("/api/v1/experiments")
def experiments(mode: ModeQ = Mode.historical) -> dict[str, Any]:
    out = []
    for e in store(mode).experiments():
        v = e.get("val") or {}
        out.append({k: e.get(k) for k in ("id", "kind", "dataset", "model", "family", "created", "code", "config_hash", "synthetic", "train_seconds", "params", "seed", "n_train", "checkpoint")}
                   | {"val": {k: v.get(k) for k in ("pinball", "mae", "rmse", "corr", "coverage", "width")} if v else None})
    return {"experiments": out}


@app.get("/api/v1/experiments/{exp_id}")
def experiment(exp_id: str, mode: ModeQ = Mode.historical) -> dict[str, Any]:
    for e in store(mode).experiments():
        if e["id"] == exp_id:
            return e
    raise NotFound(f"unknown experiment {exp_id}")


@app.get("/api/v1/evaluation/{dataset}")
def evaluation(dataset: str, mode: ModeQ = Mode.historical) -> dict[str, Any]:
    if dataset not in ("hf", "hourly"):
        raise NotFound("dataset must be hf or hourly")
    return store(mode).json(f"metrics/{dataset}.json")


@app.get("/api/v1/benchmarks")
def benchmarks(mode: ModeQ = Mode.historical) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for f in sorted((STORES[Mode.historical].art / "benchmarks").glob("*.json")):
        out[f.stem] = json.loads(f.read_text())
    if not out:
        raise NotReady("no benchmark results; run `make benchmark`")
    with contextlib.suppress(NotReady):
        out["candidates"] = STORES[Mode.historical].selection()["candidates"]
    return out


@app.get("/api/v1/simulations")
def simulations(mode: ModeQ = Mode.historical) -> dict[str, Any]:
    return store(mode).json("simulations/summary.json")


@app.get("/api/v1/simulations/parents")
def sim_parents(asset: str, date: DateQ = None, mode: ModeQ = Mode.historical) -> dict[str, Any]:
    r = _sim(mode, "results").filter((pl.col("asset") == asset) & (pl.col("date") == need_date(date)))
    if r.is_empty():
        raise NotFound("no simulated orders for that session")
    first = r["latency_ms"][0]
    r = r.filter((pl.col("policy") == 0) & (pl.col("latency_ms") == first))
    return {"parents": clean(r.select("parent", "side", "arrival", "arrival_mid", "qty", "started").to_dicts())}


@app.get("/api/v1/simulations/{sim_id}")
def simulation(sim_id: str, mode: ModeQ = Mode.historical) -> dict[str, Any]:
    """sim_id = <asset>_<date>_<parent>: every policy's result, decisions and fills for one parent order."""
    parts = sim_id.rsplit("_", 2)
    if len(parts) != 3 or not parts[2].isdigit():
        raise HTTPException(422, "id must look like BTC-USD_2025-09-01_12")
    m = (pl.col("asset") == parts[0]) & (pl.col("date") == parts[1]) & (pl.col("parent") == int(parts[2]))
    r = _sim(mode, "results").filter(m)
    if r.is_empty():
        raise NotFound(f"unknown simulation {sim_id}")
    s = store(mode).json("simulations/summary.json")
    return clean({"id": sim_id, "policies": s["policies"], "config": s["config"], "results": r.to_dicts(), "decisions": _sim(mode, "decisions").filter(m).to_dicts(),
                  "fills": _sim(mode, "fills").filter(m).to_dicts()})


def _sim(mode: Mode, name: str) -> pl.DataFrame:
    f = store(mode).art / "simulations" / f"{name}.parquet"
    if not f.exists():
        raise NotReady("no simulations yet; run `make simulate`")
    return pl.read_parquet(f, memory_map=True)


@app.get("/api/v1/data-quality")
def data_quality(mode: ModeQ = Mode.historical) -> dict[str, Any]:
    s = store(mode)
    out = {}
    for d in ("hf", "hourly"):
        with contextlib.suppress(NotReady):
            out[d] = s.json(f"data_quality/{d}.json")
    if not out:
        raise NotReady("no data-quality report; run `make prepare`")
    return {"reports": out, "splits": {"hf": clean(s.hf["splits"]), "hf_reserved": clean(s.hf["reserved_splits"]), "hourly": clean(s.cfg.get("hourly", {}).get("splits", {}))}}


@app.get("/api/v1/manifests")
def manifests() -> dict[str, Any]:
    return {"manifests": [json.loads(f.read_text()) for f in sorted((ROOT / "data/manifests").glob("*.json"))]}


@app.get("/api/v1/features/distribution")
def distribution(asset: str, column: str, mode: ModeQ = Mode.historical, date: DateQ = None, bins: Annotated[int, Query(ge=5, le=200)] = 60) -> dict[str, Any]:
    """Histogram of one feature (f_*), current cost (cost_*) or label (y*) over a session."""
    s, d = store(mode), need_date(date)
    f = s.frame(asset, d)
    if column in f.columns and column not in ("ts", "valid"):
        x = f[column].to_numpy()
    elif column in {f"y{h}_{t}" for h in (s.horizon, *s.hf["secondary_horizons_s"]) for t in s.targets}:
        x = s.labels(asset, d, column)
    else:
        raise NotFound(f"unknown column {column}")
    x = x[np.isfinite(x)]
    if not len(x):
        raise NotFound("column has no finite values")
    lo, hi = np.quantile(x, [0.001, 0.999])
    c, e = np.histogram(x, bins, (lo, hi if hi > lo else lo + 1))
    return clean({"column": column, "counts": c, "edges": e, "n": len(x), "mean": x.mean(), "sd": x.std(), "p5": np.quantile(x, 0.05), "p50": np.median(x), "p95": np.quantile(x, 0.95)})


@app.get("/api/v1/features/columns")
def columns(asset: str, mode: ModeQ = Mode.historical, date: DateQ = None) -> dict[str, Any]:
    s = store(mode)
    c = s.frame(asset, need_date(date)).columns
    return {"features": [x for x in c if x.startswith("f_")], "costs": [x for x in c if x.startswith("cost_")], "labels": [f"y{s.horizon}_{t}" for t in s.targets]}


# ---- jobs ----------------------------------------------------------------------------------------------------
TEMPLATES: dict[str, dict[str, Any]] = {
    "smoke": {"title": "Synthetic end-to-end pipeline", "minutes": 2, "cmd": ["scripts/smoke.py"]},
    "prepare": {"title": "Prepare downloaded sessions and refresh the quality report", "minutes": 5, "cmd": ["scripts/prepare_data.py"]},
    "benchmark": {"title": "Native versus Python benchmark suite", "minutes": 10, "cmd": ["scripts/benchmark.py"]},
}


class RunningJob:
    def __init__(self, template: str) -> None:
        self.id, self.template, self.started, self.finished = uuid.uuid4().hex[:8], template, time.time(), None
        d = ROOT / "artifacts/jobs"
        d.mkdir(parents=True, exist_ok=True)
        self.log = d / f"{self.id}.log"
        env = {k: v for k, v in os.environ.items() if k != "MARKETSHIFT_ARTIFACTS"}
        with self.log.open("w") as f:
            self.proc = subprocess.Popen([sys.executable, "-W", "ignore", *TEMPLATES[template]["cmd"]], cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
        self.cancelled = False

    def view(self) -> Job:
        rc = self.proc.poll()
        if rc is not None and self.finished is None:
            self.finished = time.time()
        st = "running" if rc is None else "cancelled" if self.cancelled else "succeeded" if rc == 0 else "failed"
        return Job(id=self.id, template=self.template, status=st, started=self.started, finished=self.finished, returncode=rc,
                   log_tail=self.log.read_text(errors="replace").splitlines()[-30:])

    def cancel(self) -> None:
        if self.proc.poll() is None:
            self.cancelled = True
            with contextlib.suppress(ProcessLookupError):
                os.killpg(self.proc.pid, 15)  # start_new_session made the job its own group leader


JOBS: dict[str, RunningJob] = {}


@app.get("/api/v1/jobs")
def jobs() -> dict[str, Any]:
    return {"templates": [{"id": k, "title": v["title"], "minutes": v["minutes"]} for k, v in TEMPLATES.items()],
            "jobs": [j.view().model_dump() for j in sorted(JOBS.values(), key=lambda j: -j.started)]}


@app.post("/api/v1/jobs", status_code=201)
def start_job(req: JobRequest) -> Job:
    if req.template not in TEMPLATES:
        raise HTTPException(422, "unknown template")
    if any(j.proc.poll() is None for j in JOBS.values()):
        raise HTTPException(409, "another job is running")
    j = RunningJob(req.template)
    JOBS[j.id] = j
    log.info("job %s started: %s", j.id, req.template)
    return j.view()


@app.delete("/api/v1/jobs/{job_id}")
def cancel_job(job_id: str) -> Job:
    if job_id not in JOBS:
        raise NotFound("unknown job")
    JOBS[job_id].cancel()
    with contextlib.suppress(subprocess.TimeoutExpired):
        JOBS[job_id].proc.wait(3)
    return JOBS[job_id].view()


# ---- monitoring ----------------------------------------------------------------------------------------------
@app.get("/api/v1/system/metrics")
def system() -> dict[str, Any]:
    pr, vm = psutil.Process(), psutil.virtual_memory()
    lat = np.array(LATENCY) if LATENCY else np.array([0.0])
    st = LIVE.status
    now = time.time()
    return clean({
        "api": {"uptime_s": now - STARTED, "requests": dict(REQUESTS), "latency_ms": {"p50": np.quantile(lat, 0.5), "p95": np.quantile(lat, 0.95), "p99": np.quantile(lat, 0.99)}},
        "process": {"rss_mb": pr.memory_info().rss / 1e6, "cpu_percent": pr.cpu_percent(), "threads": pr.num_threads()},
        "host": {"cpu_percent": psutil.cpu_percent(), "memory_percent": vm.percent, "memory_total_gb": vm.total / 1e9, "disk_free_gb": psutil.disk_usage(str(ROOT)).free / 1e9},
        "live": {"running": LIVE.running, "connected": st.connected, "messages": st.messages, "reconnects": st.reconnects, "sequence_gaps": st.gaps, "last_error": st.last_error,
                 "last_message_age_s": now - st.last_message_us / 1e6 if st.last_message_us else None, "history": st.history, "dropped_messages": LIVE.dropped,
                 "events": dict(LIVE.counts), "model_error": LIVE.model_error, "model_note": LIVE.model_note,
                 "instruments": {p: {"model": i.fc.version if i.fc else None, "engine": i.eng.stats, "book_valid": i.eng.valid, "context": sum(i.ok), "matured": i.matured, "interval_hit_rate": i.covered / i.matured if i.matured else None,
                                     "last_event_age_s": now - i.last_event_us / 1e6 if i.last_event_us else None} for p, i in LIVE.inst.items()}},
        "logs": list(LOGS)[-100:]})


@app.post("/api/v1/live/{action}")
async def live_control(action: str) -> dict[str, Any]:
    if action == "start":
        LIVE.ensure()
    elif action == "stop":
        await LIVE.stop()
    else:
        raise HTTPException(422, "action must be start or stop")
    return {"running": LIVE.running}


def _model_choice() -> dict[str, Any]:
    c = candidate(LIVE.art)
    ok = c is not None and (LIVE.art / f"onnx/{c['dataset']}/{c['name']}.onnx").exists()
    return {"experimental": LIVE.experimental, "note": LIVE.model_note,
            "candidate": c and {"version": f"{c['dataset']}-{c['name']}", "assets": c["assets"], "available": ok, "caution": c["caution"]}}


@app.get("/api/v1/live/model")
async def live_model() -> dict[str, Any]:
    return _model_choice()


@app.post("/api/v1/live/model/{choice}")
async def set_live_model(choice: str) -> dict[str, Any]:
    """Switches the candidate's assets between the served model and the candidate, for this run of the server only."""
    if choice not in ("served", "experimental"):
        raise HTTPException(422, "choice must be served or experimental")
    if choice == "experimental" and not (_model_choice()["candidate"] or {}).get("available"):
        raise NotReady("the experimental model file is not on this machine")
    LIVE.set_experimental(choice == "experimental")
    return _model_choice()


# ---- streaming -----------------------------------------------------------------------------------------------

@app.websocket("/api/v1/stream")
async def ws_stream(ws: WebSocket, asset: str, mode: Mode = Mode.live, date: str | None = None, start: int | None = None, speed: float = 1.0) -> None:
    """One JSON message per sample. Replay is paced by the server and only ever sends rows up to the replay clock."""
    if foreign(ws.headers):  # browsers do not apply CORS to websockets
        await ws.close(4403)
        return
    await ws.accept()
    q = gone = None
    try:
        if mode == Mode.live:
            live_inst(asset)
            q = LIVE.subscribe()
            gone = asyncio.create_task(ws.receive())  # clients send nothing, so this completes only when they leave
            while True:
                item = asyncio.create_task(q.get())
                await asyncio.wait({item, gone}, return_when=asyncio.FIRST_COMPLETED)
                if gone.done():  # without this a stopped feed would keep a closed page's handler, and the server, waiting forever
                    item.cancel()
                    return
                m = item.result()
                if m["product"] == asset:
                    await ws.send_json(clean({k: v for k, v in m.items() if k != "forecast"} | {"forecast": m.get("forecast")}))
        else:
            s = store(mode)
            f = await asyncio.to_thread(s.frame, asset, need_date(date))
            t = f["ts"].to_numpy()
            i, speed = row_at(t, start) if start else 0, min(max(speed, 0.1), 200.0)
            chunk = max(1, round(speed / 10))  # at most ~10 messages per second
            while i < len(t):
                r = f.row(i, named=True)
                ok = r["valid"]
                await ws.send_json(clean({"product": asset, "ts": r["ts"], "valid": ok, "mid": r["mid"] if ok else None, "spread_bps": math.exp(r["f_log_spread_bps"]) if ok else None,
                                          "imbalance": r["f_imb_l10"], "ofi": r["f_ofi_10"], "rv_bps": math.exp(r["f_log_rv_60"]) if ok else None, "cost": [r[f"cost_{x}"] for x in s.targets]}))
                i += chunk
                await asyncio.sleep(chunk / speed)
            await ws.close(1000, "end of session")
    except WebSocketDisconnect:
        pass
    except (NotFound, NotReady, HTTPException) as e:
        await ws.close(4404, str(getattr(e, "detail", e))[:120])
    finally:
        if gone is not None:
            gone.cancel()
        if q is not None:
            LIVE.unsubscribe(q)


DIST = Path(ROOT / "frontend/dist")
if DIST.exists():
    app.mount("/", StaticFiles(directory=DIST, html=True), name="ui")
