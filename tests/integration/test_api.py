"""API contract on the synthetic store. Requires `make smoke` to have produced artifacts/smoke."""
import asyncio

import numpy as np
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from marketshift.api.app import STORES, app
from marketshift.api.schemas import Mode
from marketshift.config import ROOT

pytestmark = pytest.mark.skipif(not (ROOT / "artifacts/smoke/simulations/summary.json").exists(), reason="run `make smoke` first")
S = {"mode": "synthetic"}
A = {**S, "asset": "SYNA-USD", "date": "2025-09-01"}


@pytest.fixture(scope="module")
def c():
    with TestClient(app, base_url="http://localhost") as client:
        yield client


@pytest.mark.parametrize("path", ["assets", "models", "experiments", "evaluation/hf", "simulations", "data-quality", "system/metrics", "manifests", "jobs"])
def test_collections(c, path):
    r = c.get(f"/api/v1/{path}", params=S)
    assert r.status_code == 200, r.text


def test_health_and_ready(c):
    assert c.get("/health").json()["status"] == "ok"
    assert c.get("/ready").json()["modes"]["synthetic"]["ready"]


def test_prediction_contract(c):
    p = c.get("/api/v1/predictions/latest", params={**A, "side": "sell", "notional": 100000}).json()
    assert p["mode"] == "synthetic" and p["lower_bps"] <= p["median_bps"] <= p["upper_bps"]
    assert {"model_version", "horizon_s", "calibration", "regime", "abstain", "abstain_reasons", "freshness_s", "available_ts", "quantity"} <= p.keys()


def test_replay_never_reveals_the_future(c):
    ts = STORES[Mode.synthetic].forecasts("SYNA-USD", "2025-09-01")["ts"]
    t = int(ts[50]) + 2_000_000
    assert c.get("/api/v1/predictions/latest", params={**A, "ts": t}).json()["observation_ts"] <= t
    assert c.get("/api/v1/orderbook", params={**A, "ts": t}).json()["ts"] <= t
    assert c.get("/api/v1/market/snapshot", params={**A, "ts": t}).json()["observation_ts"] <= t
    assert all(x["ts"] <= t for x in c.get("/api/v1/market/trades", params={**A, "ts": t}).json()["trades"])
    assert max(c.get("/api/v1/market/history", params={**A, "end": t}).json()["ts"]) <= t
    s = c.get("/api/v1/predictions/series", params=A).json()
    assert "actual" not in s
    assert "actual" in c.get("/api/v1/predictions/series", params={**A, "retrospective": True}).json()


def test_errors_are_explicit(c):
    assert c.get("/api/v1/predictions/latest", params={**A, "notional": 123}).status_code == 422
    assert c.get("/api/v1/market/snapshot", params={**A, "asset": "NOPE"}).status_code == 404
    assert c.get("/api/v1/market/snapshot", params={**A, "date": "../../etc"}).status_code == 422
    assert c.get("/api/v1/predictions/latest", params={**A, "date": "2024-01-01"}).json()["error"] == "not_ready"
    assert c.post("/api/v1/jobs", json={"template": "rm -rf /"}).status_code == 422


def test_heatmap_simulation_and_distribution(c):
    h = c.get("/api/v1/market/history", params=A).json()
    z = c.get("/api/v1/market/heatmap", params={**A, "start": h["ts"][0], "end": h["ts"][-1]}).json()
    assert np.array(z["usd"]).shape == (len(z["bps"]), len(z["ts"]))
    pid = c.get("/api/v1/simulations/parents", params=A).json()["parents"][0]["parent"]
    d = c.get(f"/api/v1/simulations/SYNA-USD_2025-09-01_{pid}", params=S).json()
    assert len(d["policies"]) == 6 and d["fills"] and d["decisions"]
    assert c.get("/api/v1/features/distribution", params={**A, "column": "f_imb_l1"}).json()["n"] > 0


def test_replay_stream_is_ordered(c):
    with c.websocket_connect("ws://localhost/api/v1/stream?mode=synthetic&asset=SYNA-USD&date=2025-09-01&speed=200") as ws:
        ts = [ws.receive_json()["ts"] for _ in range(5)]
    assert ts == sorted(ts)


def test_live_instrument_matures_only_after_the_horizon(synth):
    from marketshift.api.live import Forecaster, Instrument
    from marketshift.ingestion.coinbase import Batch

    i = Instrument("X", Forecaster(ROOT / "artifacts/smoke"), [10_000.0, 100_000.0, 500_000.0], [5, 30, 60])
    ts, typ = synth["ts"], synth["type"]
    first = int(ts[0] // 1_000_000)
    log = []
    for sec in range(first, first + 200):
        m = (ts > sec * 1_000_000 - 1_000_000) & (ts <= sec * 1_000_000)
        for k, kind in ((1, "snapshot"), (0, "update"), (2, "trades")):
            b = m & (typ == k)
            if b.any():
                i.on_batch(Batch("X", kind, int(ts[b].max()), synth["side"][b], synth["price"][b], synth["qty"][b], ts[b]))
        i.tick(sec * 1_000_000)
        log.append((sec - first, i.matured, i.pred is not None))
    assert next(s for s, _, p in log if p) >= 63
    issued = next(s for s, _, p in log if p)
    assert next(s for s, n, _ in log if n > 0) >= issued + 30


def test_coinbase_reconnects_and_resets_on_gap():
    import json

    import websockets

    from marketshift.ingestion.coinbase import FeedStatus, stream

    def l2(seq, typ):
        return json.dumps({"channel": "l2_data", "sequence_num": seq, "events": [{"type": typ, "product_id": "P", "updates": [
            {"side": "offer", "event_time": "2026-01-01T00:00:00.5Z", "price_level": "2", "new_quantity": "1"}]}]})

    async def server(ws):
        await ws.send(l2(0, "snapshot"))
        await ws.send(l2(1, "update"))
        await ws.send(l2(3, "update"))  # 2 is missing
        await asyncio.sleep(1)

    async def main():
        st, kinds = FeedStatus(), []
        async with websockets.serve(server, "127.0.0.1", 0) as srv:
            port = srv.sockets[0].getsockname()[1]
            async for b in stream(["P"], st, url=f"ws://127.0.0.1:{port}"):
                kinds.append(b.kind)
                if len(kinds) == 4:
                    break
        return st, kinds

    st, kinds = asyncio.run(main())
    assert kinds == ["snapshot", "update", "reset", "snapshot"] and st.gaps == 1


def test_coinbase_trade_side_is_flipped_to_the_aggressor():
    from marketshift.ingestion.coinbase import parse

    t = {"product_id": "P", "price": "1", "size": "2", "time": "2026-01-01T00:00:00Z", "side": "SELL"}
    b = parse({"channel": "market_trades", "events": [{"type": "update", "trades": [t]}]}, 5)[0]
    assert b.side[0] == 0  # maker sold, so the taker bought


def test_live_models_are_routed_per_product_and_fallback_is_reported(tmp_path):
    import json
    import shutil

    from marketshift.api.live import load_forecasters

    smoke = ROOT / "artifacts/smoke"
    name = json.loads((smoke / "selection_hf.json").read_text())["deployed"]
    (tmp_path / "onnx").mkdir()
    for d in ("hf", "other"):
        shutil.copytree(smoke / "onnx/hf", tmp_path / "onnx" / d)
        shutil.copy(smoke / "calibration_hf.json", tmp_path / f"calibration_{d}.json")
    shutil.copy(smoke / "selection_hf.json", tmp_path)
    fcs, note = load_forecasters(tmp_path, ["A", "B"])
    assert {f.version for f in fcs.values()} == {f"hf-{name}"} and note is None  # no serving file: the study's model
    (tmp_path / "serving.json").write_text(json.dumps({"live": {"A": {"dataset": "other", "name": name}}}))
    fcs, note = load_forecasters(tmp_path, ["A", "B"])
    assert (fcs["A"].version, fcs["B"].version, note) == (f"other-{name}", f"hf-{name}", None)
    (tmp_path / f"onnx/other/{name}.onnx").unlink()
    fcs, note = load_forecasters(tmp_path, ["A", "B"])
    assert fcs["A"].version == f"hf-{name}" and f"other-{name}" in note


def test_live_stream_handler_ends_when_the_page_closes_and_no_data_flows(c, monkeypatch):
    import time
    from types import SimpleNamespace

    from marketshift.api import app as m

    monkeypatch.setattr(m, "live_inst", lambda a: SimpleNamespace())  # no feed: nothing is ever published
    with c.websocket_connect("ws://localhost/api/v1/stream?mode=live&asset=BTC-USD"):
        t = time.time()
        while not m.LIVE._subs and time.time() - t < 5:
            time.sleep(0.01)
        assert len(m.LIVE._subs) == 1
    t = time.time()
    while m.LIVE._subs and time.time() - t < 5:
        time.sleep(0.01)
    assert not m.LIVE._subs


HOSTILE = [{"origin": "https://evil.example"}, {"origin": "null"}, {"origin": "http://localhost:3000"}, {"sec-fetch-site": "cross-site"}, {"sec-fetch-site": "same-site"}, {"host": "evil.example"}]


@pytest.mark.parametrize("h", HOSTILE)
def test_other_sites_cannot_read_or_control_anything(c, h, monkeypatch):
    from marketshift.api import app as m

    def fail(*_):
        raise AssertionError("handler reached")

    for name in ("ensure", "stop", "set_experimental"):
        monkeypatch.setattr(m.LIVE, name, fail)
    monkeypatch.setattr(m, "RunningJob", fail)
    for method, path in (("POST", "live/start"), ("POST", "live/stop"), ("POST", "live/model/experimental"), ("POST", "jobs"), ("DELETE", "jobs/x"), ("GET", "market/snapshot?mode=live&asset=BTC-USD"), ("GET", "system/metrics")):
        r = c.request(method, f"/api/v1/{path}", headers=h, json={"template": "smoke"} if path == "jobs" else None)
        assert r.status_code == (400 if "host" in h else 403), (method, path, r.status_code)
    with pytest.raises(WebSocketDisconnect), c.websocket_connect("ws://localhost/api/v1/stream?mode=live&asset=BTC-USD", headers=h):
        pass


def test_own_page_and_command_line_tools_are_allowed(c):
    assert c.get("/api/v1/jobs", headers={"origin": "http://localhost", "sec-fetch-site": "same-origin"}).status_code == 200
    assert c.get("/api/v1/jobs").status_code == 200


@pytest.mark.parametrize("damage", ["missing", "corrupt"])
def test_metadata_without_a_usable_model_file_is_reported_not_a_crash(c, tmp_path, monkeypatch, damage):
    """A fresh clone has selection and calibration JSON but no ONNX file."""
    import json
    import shutil

    from marketshift.api import app as m
    from marketshift.api.live import LiveService
    from marketshift.api.store import Store

    smoke = ROOT / "artifacts/smoke"
    name = json.loads((smoke / "selection_hf.json").read_text())["deployed"]
    for f in ("selection_hf.json", "calibration_hf.json"):
        shutil.copy(smoke / f, tmp_path)
    if damage == "corrupt":
        (tmp_path / "onnx/hf").mkdir(parents=True)
        (tmp_path / f"onnx/hf/{name}.onnx").write_bytes(b"not a model")

    async def silent(*_):
        await asyncio.sleep(60)
        yield

    monkeypatch.setattr("marketshift.api.live.stream", silent)
    monkeypatch.setitem(m.STORES, Mode.historical, Store("local", tmp_path))
    live = LiveService(tmp_path, m.LIVE.products, m.LIVE.notionals, m.LIVE.horizons)
    monkeypatch.setattr(m, "LIVE", live)
    r = c.get("/ready")
    assert r.status_code == 200 and not r.json()["modes"]["historical"]["model"]
    assert c.post("/api/v1/live/start").status_code == 200
    r = c.get("/api/v1/predictions/latest", params={"mode": "live", "asset": "BTC-USD"})
    assert r.status_code == 503 and "model" in r.json()["detail"]
    assert c.get("/api/v1/market/snapshot", params={"mode": "live", "asset": "BTC-USD"}).status_code == 503  # waiting for data, not broken
    assert c.post("/api/v1/live/stop").json() == {"running": False}


def test_unexpected_errors_are_counted_and_answered_as_json(c, monkeypatch):
    from marketshift.api import app as m

    monkeypatch.setattr(m.STORES[Mode.synthetic], "selection", lambda: 1 / 0)
    n = m.REQUESTS["5xx"]
    r = c.get("/api/v1/models", params=S)
    assert r.status_code == 500 and "ZeroDivisionError" in r.json()["detail"] and m.REQUESTS["5xx"] == n + 1


def test_live_forecast_for_an_unseen_asset_says_so(c, monkeypatch):
    import time
    from types import SimpleNamespace

    from marketshift.api import app as m

    pred = {"ts": 1, "regime": {}, "targets": [{"median": 1.0, "lower": 0.5, "upper": 2.0, "reasons": []}] * 6}
    i = SimpleNamespace(pred=pred, rows=[{"mid": 100.0}], fc=SimpleNamespace(version="hf-x", targets=range(6)), last_event_us=time.time() * 1e6, matured=0)
    monkeypatch.setattr(m, "live_inst", lambda a: i)
    monkeypatch.setattr(m.LIVE, "model_error", None)
    monkeypatch.setitem(m.STORES, Mode.historical, SimpleNamespace(hf=m._hf, targets=m.STORES[Mode.historical].targets, horizon=30, selection=lambda: {"deployed": "x"}))
    monkeypatch.setattr(m.LIVE, "is_experimental", lambda a: a == "BTC-USD")
    exp = {a: c.get("/api/v1/predictions/latest", params={"mode": "live", "asset": a}).json()["experimental"] for a in ("BTC-USD", "SOL-USD")}
    assert exp == {"BTC-USD": True, "SOL-USD": False}
    note = {a: c.get("/api/v1/predictions/latest", params={"mode": "live", "asset": a}).json()["note"] for a in ("BTC-USD", "SOL-USD")}
    assert note["BTC-USD"] is None and "not trained" in note["SOL-USD"]


def test_released_configuration_serves_the_study_model_live():
    import json

    s = json.loads((ROOT / "artifacts/serving.json").read_text())
    assert s["live"] == {} and s["candidates"][0]["name"] == "lstm-dense-s1"


def test_experimental_model_can_be_switched_on_and_off_without_mixing(c, tmp_path, monkeypatch):
    import json
    import shutil

    from marketshift.api import app as m
    from marketshift.api.live import LiveService

    smoke = ROOT / "artifacts/smoke"
    name = json.loads((smoke / "selection_hf.json").read_text())["deployed"]
    for d in ("hf", "cand"):
        (tmp_path / "onnx" / d).mkdir(parents=True)
        shutil.copy(smoke / f"onnx/hf/{name}.onnx", tmp_path / "onnx" / d)
        shutil.copy(smoke / "calibration_hf.json", tmp_path / f"calibration_{d}.json")
    shutil.copy(smoke / "selection_hf.json", tmp_path)
    (tmp_path / "serving.json").write_text(json.dumps({"live": {}, "candidates": [{"assets": ["BTC-USD"], "dataset": "cand", "name": name, "why_not_served": "test"}]}))

    async def silent(*_):
        await asyncio.sleep(60)
        yield

    monkeypatch.setattr("marketshift.api.live.stream", silent)
    live = LiveService(tmp_path, ["BTC-USD", "SOL-USD"], [10_000.0, 100_000.0, 500_000.0], [5, 30, 60])
    monkeypatch.setattr(m, "LIVE", live)
    versions = lambda: [live.inst[a].fc.version for a in ("BTC-USD", "SOL-USD")]
    r = c.get("/api/v1/live/model").json()
    assert r["experimental"] is False and r["candidate"]["available"]
    assert c.post("/api/v1/live/start").status_code == 200 and versions() == [f"hf-{name}"] * 2
    btc, engine = live.inst["BTC-USD"], live.inst["BTC-USD"].eng
    btc.rows.append({"ts": 1, "forecast": ["old"]})
    btc.matured, btc.pending[5] = 9, (None, None)
    assert c.post("/api/v1/live/model/experimental").json()["experimental"] is True
    assert versions() == [f"cand-{name}", f"hf-{name}"] and live.is_experimental("BTC-USD") and not live.is_experimental("SOL-USD")
    assert live.inst["BTC-USD"].eng is engine and "forecast" not in btc.rows[-1] and btc.matured == 0 and not btc.pending
    x = np.zeros(len(btc.names), np.float32)
    for k in range(64):
        btc.X.append(x), btc.ok.append(True), btc.rows.append({"ts": k * 1_000_000, "forecast": ["old"]})
    c.post("/api/v1/live/model/served")
    assert btc.pred["ts"] == 63_000_000 and sum("forecast" in r for r in btc.rows) == 1  # a new forecast at once, and only that one
    c.post("/api/v1/live/model/experimental")
    c.post("/api/v1/live/stop")
    c.post("/api/v1/live/start")
    assert versions()[0] == f"cand-{name}"  # survives a feed restart
    assert c.post("/api/v1/live/model/served").json()["experimental"] is False and versions() == [f"hf-{name}"] * 2
    assert c.post("/api/v1/live/model/other").status_code == 422
    (tmp_path / f"onnx/cand/{name}.onnx").write_bytes(b"damaged")
    btc.matured, btc.rows[-1]["forecast"] = 7, ["kept"]
    r = c.post("/api/v1/live/model/experimental").json()
    assert btc.matured == 7 and btc.rows[-1]["forecast"] == ["kept"]  # a failed switch leaves the standard model untouched
    assert r["experimental"] is False and "could not be loaded" in r["note"] and versions() == [f"hf-{name}"] * 2
    (tmp_path / f"onnx/cand/{name}.onnx").unlink()
    assert c.post("/api/v1/live/model/experimental").status_code == 503
    c.post("/api/v1/live/stop")


def test_no_other_page_can_frame_the_app(c):
    for path in ("/", "/health", "/api/v1/jobs", "/api/v1/evaluation/none"):
        h = c.get(path).headers
        assert h["x-frame-options"] == "DENY" and "frame-ancestors 'none'" in h["content-security-policy"], path


def test_a_failed_live_service_can_still_be_stopped():
    from marketshift.api.live import LiveService

    async def go():
        async def broken():
            raise ValueError("feed bug")

        live = LiveService(ROOT / "artifacts/smoke", ["X"], [10_000.0], [30])
        live._task = asyncio.create_task(broken())
        await asyncio.sleep(0)
        await live.stop()
        assert not live.running

    asyncio.run(go())


@pytest.mark.parametrize("text", ["{", "[]", "{}", '{"live": {"BTC-USD": 3}}', '{"live": {}, "candidates": [{}]}', '{"live": {}, "candidates": []}'])
def test_a_damaged_serving_file_never_disables_the_standard_model(tmp_path, text):
    import shutil

    from marketshift.api.live import candidate, load_forecasters

    smoke = ROOT / "artifacts/smoke"
    for f in ("selection_hf.json", "calibration_hf.json"):
        shutil.copy(smoke / f, tmp_path)
    shutil.copytree(smoke / "onnx", tmp_path / "onnx")
    (tmp_path / "serving.json").write_text(text)
    assert load_forecasters(tmp_path, ["BTC-USD"])[0]["BTC-USD"].version.startswith("hf-")
    assert candidate(tmp_path) is None


def test_a_model_with_other_inputs_is_refused_and_forecasts_are_labelled(monkeypatch):
    import copy

    from marketshift.api.live import Forecaster, Instrument

    fc = Forecaster(ROOT / "artifacts/smoke")
    i = Instrument("X", fc, [10_000.0, 100_000.0, 500_000.0], [5, 30, 60])
    other = copy.copy(fc)
    other.targets = [*fc.targets[1:], fc.targets[0]]
    i.pred, i.matured = {"ts": 1}, 4
    with pytest.raises(RuntimeError, match="other inputs"):
        i.use(other)
    assert i.fc is fc and i.matured == 4
    i.use(copy.copy(fc))
    assert i.pred is None and i.matured == 0
