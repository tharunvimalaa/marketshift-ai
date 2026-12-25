import numpy as np
import pytest

from marketshift.calibration.conformal import (
    POOLED,
    OnlineCalibrator,
    StaticCQR,
    conformal_quantile,
    run_online,
    scores,
)
from marketshift.evaluation.metrics import block_bootstrap, pinball, summarize


def data(n, seed=0, scale=1.0):
    g = np.random.default_rng(seed)
    y = np.exp(g.normal(0, scale, (n, 2)))
    q = np.exp(np.broadcast_to([-0.5, 0.0, 0.5], (n, 2, 3))).copy()
    return y, q


def cov(y, q):
    return ((y >= q[..., 0]) & (y <= q[..., 2])).mean()


def test_conformal_quantile_is_the_finite_sample_order_statistic():
    s = list(range(1, 20))  # n = 19, alpha = 0.1 -> k = ceil(0.9 * 20) = 18
    assert conformal_quantile(s, 0.1) == 18
    assert conformal_quantile(s, 0.05) == 19
    assert conformal_quantile(s, 0.01) == np.inf


def test_scores_are_negative_inside_and_positive_outside():
    q = np.array([[[1.0, 2.0, 4.0]]])
    assert (scores(np.array([[2.0]]), q)[0, 0] < 0).all()
    np.testing.assert_allclose(scores(np.array([[8.0]]), q)[0, 0], [-np.log(8), np.log(2)])


def test_static_cqr_reaches_nominal_coverage_on_exchangeable_data():
    y, q = data(4000)
    c = StaticCQR().fit(y, q)
    y2, q2 = data(20000, 1)
    assert cov(y2, q2) < 0.45
    assert abs(cov(y2, c.predict(q2)) - 0.9) < 0.015


@pytest.mark.parametrize("method", ["rolling", "aci", "dtaci"])
def test_online_methods_recover_from_shift_where_static_fails(method):
    y0, q0 = data(2000)
    y, q = data(8000, 2, scale=2.0)
    static = StaticCQR().fit(y0, q0).predict(q)
    out, _ = run_online(method, y, q, np.arange(8000) * 5, np.zeros(8000), 30, {POOLED: scores(y0, q0)})
    assert cov(y[3000:], static[3000:]) < 0.7
    assert abs(cov(y[3000:], out[3000:]) - 0.9) < 0.03


@pytest.mark.parametrize("method", ["rolling", "aci", "dtaci"])
def test_outcomes_cannot_influence_intervals_before_they_mature(method):
    y, q = data(400, 3)
    init = {POOLED: scores(*data(300, 4))}
    ts = np.arange(400) * 5
    a, _ = run_online(method, y, q, ts, np.zeros(400), 30, init)
    y2 = y.copy()
    y2[200:] *= 1e3  # outcomes of forecasts issued from t = 1000 on; first observable at 1030 (row 206)
    b, _ = run_online(method, y2, q, ts, np.zeros(400), 30, init)
    np.testing.assert_array_equal(a[:206], b[:206])
    assert not np.array_equal(a[206:], b[206:])


def test_aci_update_matches_the_paper():
    c = OnlineCalibrator("aci", np.arange(100.0), alpha=0.1, gamma=0.05)
    c.observe(1e9, 5.0)
    assert np.isclose(c.level(), 0.1 + 0.05 * (0.1 - 1))
    c.observe(-1.0, 5.0)
    assert np.isclose(c.level(), 0.1 + 0.05 * (0.1 - 1) + 0.05 * 0.1)


def test_window_eviction_keeps_sorted_view_consistent():
    c = OnlineCalibrator("rolling", np.empty(0), window=50)
    for x in np.random.default_rng(0).normal(size=500):
        c.observe(float(x), 0.0)
    assert c.sorted == sorted(c.fifo) and len(c.fifo) == 50


def test_pinball_known_values_and_missing_targets():
    y = np.array([[2.0, np.nan]])
    q = np.array([[[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]])
    assert np.isclose(pinball(y, q)[0, 0], (0.05 + 0.5 + 0.95) / 3)
    s = summarize(y, q, np.array(["A"]), ["u", "v"])
    assert s["n"] == 1 and s["missing_targets"] == 1 and s["cells"]["A|v"] == {"n": 0}


def test_block_bootstrap_detects_a_real_difference_only():
    g = np.random.default_rng(0)
    a = g.exponential(1, (4000, 2))
    blk, asset = np.repeat(np.arange(80), 50), np.repeat(["x"], 4000)
    same = block_bootstrap(a, a + g.normal(0, 0.01, a.shape), asset, blk, 300)
    better = block_bootstrap(a * 0.9, a, asset, blk, 300)
    assert same["diff_lo"] < 0 < same["diff_hi"]
    assert better["diff_hi"] < 0 and np.isclose(better["rel"], -0.1)
