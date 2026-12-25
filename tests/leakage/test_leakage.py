"""Adversarial checks that future information cannot reach features, splits, scalers or evaluation assets."""
import copy

import numpy as np
import polars as pl
import pytest

from marketshift.config import load_config
from marketshift.datasets import panel as P
from marketshift.native import native
from marketshift.preprocessing.sessions import write_session

H, STRIDE, L = 30, 5, 64


@pytest.fixture(scope="module")
def world(tmp_path_factory, synth):
    """Two synthetic sessions written in the production layout."""
    root = tmp_path_factory.mktemp("w")
    cfg = copy.deepcopy(load_config("local"))
    cfg["hf"]["splits"] = {"train": ["2024-01-01"], "val": ["2024-02-01"]}
    cfg["hf"]["assets"] = ["BTC-USD"]
    cfg["paths"]["features"] = str(root)
    for d in ("2024-01-01", "2024-02-01"):
        e = native.StreamingEngine()
        e.on_events(*(synth[c] for c in ("ts", "type", "side", "price", "qty")))
        r = e.take()
        r["feature_names"] = e.feature_names
        write_session(root / "hf", "coinbase_BTC-USD", d, r, cfg["hf"]["notionals"], [5, 30, 60], False)
    return cfg, root


def test_corrupting_the_future_leaves_past_features_identical(synth):
    cut = synth["ts"][len(synth["ts"]) * 2 // 3]
    bad = {k: v.copy() for k, v in synth.items()}
    m = bad["ts"] >= cut
    bad["price"][m] *= 1.5
    bad["qty"][m] += 7
    out = []
    for ev in (synth, bad):
        e = native.StreamingEngine()
        e.on_events(*(ev[c] for c in ("ts", "type", "side", "price", "qty")))
        out.append(e.take())
    past = out[0]["ts"] < cut
    assert past.sum() > 100
    for k in ("features", "cost", "mid", "matured"):
        np.testing.assert_array_equal(out[0][k][past], out[1][k][past])
    assert not np.array_equal(out[0]["features"][~past], out[1]["features"][~past])


def test_labels_equal_the_later_book_and_never_enter_features(world):
    cfg, root = world
    p = P.load_panel(cfg, "hf", "train")
    s = p.sessions[0]
    t = pl.read_parquet(root / "hf/targets/coinbase_BTC-USD/2024-01-01.parquet")
    f = pl.read_parquet(root / "hf/features/coinbase_BTC-USD/2024-01-01.parquet")
    assert not [c for c in f.columns if c.startswith("y")]
    # For the smallest order the quantity change over 30 s is tiny, so the label must track the later cost.
    a, b = t["y30_buy_10000"].to_numpy()[:-H], s.cost[H:, 0]
    assert np.nanmax(np.abs(a / b - 1)) < 0.05
    assert np.isnan(t["y30_buy_10000"].to_numpy()[-H:]).all()


def test_windows_and_targets_stay_inside_boundaries():
    ts = np.arange(1000) * 1_000_000
    valid = np.ones(1000, bool)
    valid[500] = False
    r = P.admissible_rows(valid, ts, L, H, 1_000_000, STRIDE, lo=100_000_000, hi=900_000_000)
    assert (ts[r - L + 1] >= 100_000_000).all() and (ts[r + H] < 900_000_000).all()
    assert not ((r - L + 1 <= 500) & (r >= 500)).any()
    assert 470 not in r and (r % STRIDE == 0).all()
    gap = ts.copy()
    gap[700:] += 3_600_000_000
    r = P.admissible_rows(np.ones(1000, bool), gap, L, H, 1_000_000, STRIDE)
    assert not ((r - L + 1 < 700) & (r + H >= 700)).any()


def test_configured_splits_are_chronological_and_disjoint():
    cfg = load_config("local")
    s = cfg["hf"]["splits"]
    order = [sorted(map(str, s[k])) for k in ("train", "val", "calib", "test", "forward") if s.get(k)]
    for a, b in zip(order, order[1:], strict=False):
        assert a[-1] < b[0]
    assert cfg["hf"]["reserved_asset"] not in cfg["hf"]["assets"]
    r = cfg["hf"]["reserved_splits"]
    assert max(map(str, r["adapt"])) < min(map(str, r["test"]))
    h = cfg["hourly"]["splits"]
    assert h["train"][1] <= h["val"][0] and h["val"][1] <= h["calib"][0] and h["calib"][1] <= h["test"][0]
    assert cfg["hourly"]["reserved_asset"] not in cfg["hourly"]["assets"]


def test_scaler_uses_training_rows_only(world):
    from marketshift.training.trainer import fit_normalizer

    cfg, _ = world
    p = P.load_panel(cfg, "hf", "train")
    before = fit_normalizer(p).mean.clone()
    future = np.setdiff1d(np.arange(len(p.sessions[0].ts)), p.row)
    p.sessions[0].X[future] += 1e6  # rows that are not training decisions
    np.testing.assert_array_equal(before.numpy(), fit_normalizer(p).mean.numpy())


def test_context_window_ends_at_the_decision_row(world):
    cfg, _ = world
    p = P.load_panel(cfg, "hf", "val")
    w = p.windows(np.arange(5))
    np.testing.assert_array_equal(w[:, -1], p.last[:5])
