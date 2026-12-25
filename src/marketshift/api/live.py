"""Live state: native streaming engine per product, ONNX forecasts, and delayed-feedback calibration."""
from __future__ import annotations

import asyncio
import json
import logging
import math
import time
from collections import Counter, deque
from pathlib import Path
from typing import Any

import numpy as np

from marketshift.calibration.conformal import POOLED, OnlineCalibrator, apply, scores
from marketshift.ingestion.coinbase import Batch, FeedStatus, stream
from marketshift.native import native

log = logging.getLogger("marketshift.live")


def _session(ort: Any, path: Path, so: Any) -> Any:
    try:
        return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
    except Exception as e:  # its exception types derive directly from Exception
        raise RuntimeError(f"unreadable model file {path.name}") from e


class Forecaster:
    """An ONNX model plus its calibration artifact; by default the study's deployed model. Refuses mismatched feature schemas."""

    def __init__(self, art: Path, name: str | None = None, dataset: str = "hf") -> None:
        import onnxruntime as ort

        self.cal = json.loads((art / f"calibration_{dataset}.json").read_text())
        self.name = name or json.loads((art / "selection_hf.json").read_text())["deployed"]
        self.version = f"{dataset}-{self.name}"
        if self.cal["model"] != self.name:
            raise RuntimeError("calibration artifact belongs to a different model")
        path = art / f"onnx/{dataset}/{self.name}.onnx"
        if not path.exists():  # model files are not in Git; ONNX Runtime's own error for this is not an OSError
            raise FileNotFoundError(path)
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        self.sess = _session(ort, path, so)
        self.meta = self.sess.get_modelmeta().custom_metadata_map
        self.features = self.meta["features"].split(",")
        self.context = int(self.meta["context"])
        self.targets = self.cal["targets"]
        self.horizon = int(self.meta["horizon"])
        if int(self.meta["feature_schema_version"]) != native.FEATURE_SCHEMA_VERSION:
            raise RuntimeError("model was trained on another feature schema version")
        self.width_max = np.array(self.cal["width_max"])
        self.mu, self.prec = np.array(self.cal["drift_mu"]), np.array(self.cal["drift_prec"])
        self.drift_ix = [self.features.index(f) for f in self.cal["drift_features"]]
        self.init = {k: np.array(v, dtype=float) for k, v in self.cal["init_scores"].items()}
        q = self.predict(np.zeros((self.context, len(self.features))))  # a file can load and still fail to run
        if q.shape != (len(self.targets), 3) or not np.isfinite(q).all():
            raise RuntimeError("model output does not match its targets")

    def predict(self, x: np.ndarray) -> np.ndarray:
        try:
            return self.sess.run(None, {"x": x[None].astype(np.float32)})[0][0].astype(float)
        except Exception as e:  # ONNX Runtime's exception types derive directly from Exception
            raise RuntimeError("the model could not be run") from e

    def drift(self, row: np.ndarray) -> float:
        z = np.nan_to_num(row[self.drift_ix].astype(float)) - self.mu
        return float(math.sqrt(max(z @ self.prec @ z, 0) / len(z)))

    def regime(self, row: np.ndarray) -> dict[str, str]:
        from marketshift.drift.detectors import REGIMES

        return {k: ("low", "mid", "high")[int(np.searchsorted(self.cal["regime_edges"][k], row[self.features.index(f)]))] for k, f in REGIMES.items()}

    def abstain(self, q: np.ndarray, j: int, drift: float) -> list[str]:
        why = []
        if math.log(q[j, 2] / q[j, 0]) > self.width_max[j]:
            why.append("interval_too_wide")
        if drift > self.cal["drift_max"]:
            why.append("unusual_market_state")
        return why


def load_forecasters(art: Path, products: list[str]) -> tuple[dict[str, Forecaster], str | None]:
    """The model for each product: serving.json where it names one, else the study's model. Any fallback is reported, never silent."""
    default = Forecaster(art)
    live, damaged = {}, None
    if (f := art / "serving.json").exists():
        try:
            live = {p: {"dataset": v["dataset"], "name": v["name"]} for p, v in json.loads(f.read_text())["live"].items()}
        except (ValueError, KeyError, TypeError, AttributeError):
            damaged = "serving.json is damaged, so the standard model is used"
    loaded: dict[tuple[str, str], Forecaster] = {}
    failed: dict[tuple[str, str], str] = {}
    out = {}
    for p in products:
        out[p] = default
        if p in live:
            k = (live[p]["dataset"], live[p]["name"])
            if k not in loaded and k not in failed:
                try:
                    loaded[k] = Forecaster(art, k[1], k[0])
                except (OSError, RuntimeError, KeyError, ValueError) as e:
                    failed[k] = type(e).__name__
                    log.warning("model %s-%s not loaded (%s); using %s", *k, type(e).__name__, default.version)
            out[p] = loaded.get(k, default)
    note = "; ".join(f"{d}-{n} could not be loaded ({e}), so {default.version} is used instead" for (d, n), e in failed.items()) or damaged
    return out, note


def candidate(art: Path) -> dict[str, Any] | None:
    """The unserved model that serving.json offers for trial in Live mode, if any."""
    try:
        c = json.loads((art / "serving.json").read_text())["candidates"][0]
        return {"assets": list(c["assets"]), "dataset": str(c["dataset"]), "name": str(c["name"]), "caution": str(c.get("why_not_served", ""))}
    except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError):
        return None


# Distinct forecast times that must mature before live intervals are trusted: about five minutes at one forecast per 5 s.
MIN_MATURED_TIMES = 50


class Instrument:
    def __init__(self, product: str, fc: Forecaster | None, notionals: list[float], horizons: list[int]) -> None:
        self.product, self.fc = product, fc
        self.eng = native.StreamingEngine(1_000_000, notionals, horizons, 25)
        self.names = list(self.eng.feature_names)
        if fc and fc.features != self.names:
            raise RuntimeError("model expects other features, or another order")
        self.h_ix = horizons.index(fc.horizon) if fc else 0
        self.horizons = horizons
        n = max(fc.context if fc else 1, 64)
        self.X: deque[np.ndarray] = deque(maxlen=n)
        self.ok: deque[bool] = deque(maxlen=n)
        self.rows: deque[dict[str, Any]] = deque(maxlen=3600)
        self.trades: deque[dict[str, Any]] = deque(maxlen=200)
        self.pred: dict[str, Any] | None = None
        self.last_event_us = 0
        self._start_calibration()

    def _start_calibration(self) -> None:
        fc = self.fc
        init = fc.init.get(f"coinbase_{self.product}", fc.init[POOLED]) if fc else np.empty((0, 0, 2))
        self.cals = [[OnlineCalibrator("aci", init[:, j, k]) for k in (0, 1)] for j in range(init.shape[1])]
        self.pending: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self.matured = self.covered = 0

    def check(self, fc: Forecaster) -> None:
        if self.fc is None or (fc.features, fc.context, fc.horizon, fc.targets) != (self.fc.features, self.fc.context, self.fc.horizon, self.fc.targets):
            raise RuntimeError("model expects other inputs or predicts other targets")

    def use(self, fc: Forecaster) -> None:
        """Changes the model and keeps the book and context. Calibration restarts and the other model's forecasts are dropped, so the two never mix."""
        self.check(fc)
        self.fc, self.pred = fc, None
        self._start_calibration()
        for r in self.rows:
            r.pop("forecast", None)
        if self.rows and self._has_context():  # forecast at once, so the page has no gap after a switch
            self.rows[-1]["forecast"] = self._forecast(self.rows[-1]["ts"], self.X[-1])

    def _has_context(self) -> bool:
        n = self.fc.context if self.fc else 1
        return len(self.ok) >= n and all(list(self.ok)[-n:])

    def on_batch(self, b: Batch) -> None:
        if b.kind == "reset":
            self.eng.invalidate()
            return
        self.last_event_us = b.receipt_us
        kind = {"snapshot": 1, "update": 0, "trades": 2}[b.kind]
        self.eng.on_events(np.full(len(b.price), b.receipt_us, np.int64), np.full(len(b.price), kind, np.uint8), b.side, b.price, b.qty)
        if b.kind == "snapshot":
            self.eng.end_snapshot()
        elif b.kind == "trades":
            for i in range(len(b.price)):
                self.trades.append({"ts": int(b.exchange_us[i]), "side": "sell" if b.side[i] else "buy", "price": float(b.price[i]), "qty": float(b.qty[i])})

    def tick(self, now_us: int) -> list[dict[str, Any]]:
        """Emits all grid rows up to now, matures old forecasts, then issues new ones."""
        self.eng.advance_to(now_us)
        t = self.eng.take()
        out = []
        for i in range(len(t["ts"])):
            ts, ok, x = int(t["ts"][i]), bool(t["valid"][i]), t["features"][i]
            self.X.append(x)
            self.ok.append(ok)
            f = dict(zip(self.names, x.tolist(), strict=True))
            row: dict[str, Any] = {"ts": ts, "valid": ok, "mid": float(t["mid"][i]) if ok else None}
            if ok:
                row |= {"spread_bps": math.exp(f["log_spread_bps"]), "imbalance": f["imb_l10"], "ofi": f["ofi_10"], "rv_bps": math.exp(f["log_rv_60"]),
                        "cost": t["cost"][i].ravel().tolist()}
            if self.fc:
                self._mature(ts, t["matured"][i, self.h_ix].ravel())
                if self._has_context():
                    row["forecast"] = self._forecast(ts, x)
                else:
                    self.pred = None
            self.rows.append(row)
            out.append(row)
        return out

    def _mature(self, ts: int, y: np.ndarray) -> None:
        issued = self.pending.pop(ts - self.fc.horizon * 1_000_000, None)  # type: ignore[union-attr]
        if issued is None:
            return
        q, shift = issued
        s = scores(y, q)
        for j, tails in enumerate(self.cals):
            if math.isfinite(y[j]):
                for k, c in enumerate(tails):
                    c.observe(float(s[j, k]), float(shift[j, k]))
                self.matured += 1
                self.covered += bool((s[j] <= shift[j]).all())

    def _forecast(self, ts: int, x: np.ndarray) -> list[dict[str, Any]]:
        fc = self.fc
        assert fc is not None
        q = fc.predict(np.stack(list(self.X)[-fc.context:]))
        shift = np.array([[c.issue() for c in tails] for tails in self.cals])
        cal = apply(q, shift)
        if ts % 5_000_000 == 0:  # calibrate at the decision stride used in research
            self.pending[ts] = (q, shift)
        d, reg = fc.drift(x), fc.regime(x)
        out = []
        for j, name in enumerate(fc.targets):
            side, usd = name.split("_")
            why = fc.abstain(q, j, d)
            out.append({"side": side, "notional": float(usd), "median": q[j, 1], "lower": cal[j, 0], "upper": cal[j, 2],
                        "abstain": bool(why), "reasons": why})
        self.pred = {"ts": ts, "targets": out, "drift_score": d, "regime": reg}
        return out


class LiveService:
    """Owns the feed task. Starts on first use and stops itself after `idle_s` without readers."""

    def __init__(self, art: Path, products: list[str], notionals: list[float], horizons: list[int], idle_s: float = 300) -> None:
        self.art, self.products, self.notionals, self.horizons, self.idle_s = art, products, notionals, horizons, idle_s
        self.status = FeedStatus()
        self.inst: dict[str, Instrument] = {}
        self.model_error: str | None = None
        self.model_note: str | None = None
        self.experimental = False  # never stored: every start of the server begins with the served model
        self._served: dict[str, Forecaster] = {}
        self.dropped = 0
        self.counts: Counter[str] = Counter()
        self._task: asyncio.Task[None] | None = None
        self._subs: set[asyncio.Queue[dict[str, Any]]] = set()
        self._last_use = 0.0

    def ensure(self) -> None:
        self._last_use = time.time()
        if self._task is None or self._task.done():
            self.model_note = None
            try:
                fcs, self.model_note = load_forecasters(self.art, self.products)
                self.inst = {p: Instrument(p, fcs[p], self.notionals, self.horizons) for p in self.products}
                self._served, self.model_error = fcs, None
            except (OSError, RuntimeError, KeyError, ValueError) as e:
                log.warning("live model not loaded: %s: %s", type(e).__name__, e)
                self.model_error = (f"{Path(str(e.filename or e.args[0])).name} is not on this machine; prices and the order book still work. Use Synthetic mode for forecasts" if isinstance(e, FileNotFoundError)
                                    else f"model failed to load ({type(e).__name__}); see the server log")
                self.inst = {p: Instrument(p, None, self.notionals, self.horizons) for p in self.products}
                self._served = {}
            if self.experimental:
                self._apply_experimental()
            self.status = FeedStatus()
            self._task = asyncio.create_task(self._run())

    def _apply_experimental(self) -> None:
        """Puts the candidate or the served model on the candidate's assets. Everything that can fail happens before any instrument is touched."""
        c, on = candidate(self.art), self.experimental
        self.experimental = False
        if not self._served:
            self.model_note = "the standard model is not loaded, so there is nothing to switch from"
            return
        if c is None:
            return
        assets = [a for a in c["assets"] if a in self.inst]
        if on:
            try:
                fc = Forecaster(self.art, c["name"], c["dataset"])
                for a in assets:
                    self.inst[a].check(fc)
            except (OSError, RuntimeError, KeyError, ValueError, TypeError) as e:
                log.warning("experimental model not loaded: %s: %s", type(e).__name__, e)
                self.model_note = f"{c['dataset']}-{c['name']} could not be loaded ({type(e).__name__}), so the standard model stays on"
                return
        for a in assets:
            self.inst[a].use(fc if on else self._served[a])
        self.experimental = on

    def set_experimental(self, on: bool) -> None:
        self.ensure()
        if on != self.experimental:
            self.model_note, self.experimental = None, on
            self._apply_experimental()
            log.info("experimental live model %s", "on" if self.experimental else "off")

    def is_experimental(self, product: str) -> bool:
        i, s = self.inst.get(product), self._served.get(product)
        return bool(i and i.fc and s and i.fc is not s)

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            except Exception:  # the service had already failed; stopping it must still work
                log.exception("live service had failed before it was stopped")
            self._task = None
        self.status.connected = False

    @property
    def running(self) -> bool:
        return self._task is not None and not self._task.done()

    def subscribe(self) -> asyncio.Queue[dict[str, Any]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=16)
        self._subs.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue[dict[str, Any]]) -> None:
        self._subs.discard(q)

    async def _run(self) -> None:
        async def consume() -> None:
            async for b in stream(self.products, self.status):
                self.inst[b.product].on_batch(b)
                self.counts[b.kind] += len(b.price)

        task = asyncio.create_task(consume())
        try:
            while True:
                await asyncio.sleep(1.02 - time.time() % 1)  # shortly after each second boundary
                if task.done():
                    task.result()
                now = time.time_ns() // 1000
                for p, i in self.inst.items():
                    for row in i.tick(now - 10_000):
                        self._publish({"product": p, **row})
                if self._subs:
                    self._last_use = time.time()
                if time.time() - self._last_use > self.idle_s:
                    log.info("live feed idle; disconnecting")
                    return
        except Exception:
            log.exception("live service failed")
            raise
        finally:
            task.cancel()
            self.status.connected = False

    def _publish(self, msg: dict[str, Any]) -> None:
        for q in self._subs:
            if q.full():  # slow reader: drop its oldest message, never stall the feed
                q.get_nowait()
                self.dropped += 1
            q.put_nowait(msg)


__all__ = ["Forecaster", "LiveService"]
