"""Each test pins one behaviour whose silent failure would change published numbers. Expected values are brute force."""
import copy
import dataclasses

import numpy as np
import pytest

from marketshift.calibration.conformal import (
    CAP,
    POOLED,
    OnlineCalibrator,
    conformal_quantile,
    run_online,
    scores,
    seeds,
)
from marketshift.datasets.panel import Panel, Session, admissible_rows, tabular
from marketshift.drift.detectors import Abstainer, regimes, risk_coverage
from marketshift.evaluation.metrics import block_bootstrap, pinball, summarize
from marketshift.models.baselines import EMA, DecayedMean, Persistence, RollingMedian, Seasonal

SEC = 1_000_000
L, H = 16, 6


def make_panel(n=900, seed=0, assets=("AAA", "BBB"), start=0):
    g = np.random.default_rng(seed)
    targets = ["buy_1", "sell_1"]
    feats = ["a", "b", "log_cost60_buy_1", "log_cost60_sell_1"]
    ss, ys, sid, rows = [], [], [], []
    for i, a in enumerate(assets):
        cost = np.exp(np.cumsum(g.normal(0, 0.05, (n, 2)), 0) + i)
        X = np.concatenate([g.normal(size=(n, 2)), np.log(cost)], 1).astype(np.float32)
        X[g.random(X.shape) < 0.03] = np.nan
        ts = (start + np.arange(n)) * SEC
        s = Session(f"v_{a}", a, "2024-01-01", ts, np.ones(n, bool), X, np.ones(n), cost)
        r = admissible_rows(s.valid, ts, L, H, SEC, 1, None, None)
        ss.append(s)
        ys.append(cost[r + H])
        sid.append(np.full(len(r), i))
        rows.append(r)
    return Panel("x", feats, targets, L, H, ss, np.concatenate(ys), np.concatenate(sid), np.concatenate(rows))


def corrupt_after(p, row):
    q = copy.deepcopy(p)
    for s in q.sessions:
        s.X[row + 1 :] = 1e3
        s.cost[row + 1 :] = 1e3
    return q


@pytest.mark.parametrize("model", [Persistence(), RollingMedian(), EMA(4), DecayedMean(5)])
def test_baseline_forecasts_ignore_everything_after_the_decision(model):
    p = make_panel()
    model.fit(p)
    cut = 400
    a, b = model.predict(p), model.predict(corrupt_after(p, cut))
    past = p.row <= cut
    np.testing.assert_array_equal(a[past], b[past])
    assert not np.allclose(a[~past], b[~past])


def test_tabular_features_equal_brute_force_and_ignore_the_future():
    p = make_panel(200)
    X, names = tabular(p)
    for i in (0, 7, len(p) - 1):
        w = p.sessions[p.sid[i]].X[p.row[i] - L + 1 : p.row[i] + 1].astype(float)
        want = np.concatenate([w[-1], np.nanmean(w, 0), w[-1] - w[-1 - L // 2]])
        np.testing.assert_allclose(X[i], want, rtol=1e-5, atol=1e-6)
    assert len(names) == X.shape[1]
    Y, _ = tabular(corrupt_after(p, 100))
    np.testing.assert_array_equal(X[p.row <= 100], Y[p.row <= 100])


def test_ema_and_decayed_mean_weights():
    p = make_panel(120)
    i = 40
    c = p.sessions[p.sid[i]].cost[: p.row[i] + 1]
    w = 0.5 ** (np.arange(len(c))[::-1] / 5)
    np.testing.assert_allclose(np.exp(DecayedMean(5).center(p)[i]), (c * w[:, None]).sum(0) / w.sum(), rtol=1e-9)
    c, w = np.log(c[-L:]), 0.5 ** (np.arange(L)[::-1] / 3)
    np.testing.assert_allclose(EMA(3).center(p)[i], (c * w[:, None]).sum(0) / w.sum(), rtol=1e-9)


def test_additive_and_multiplicative_offsets_reach_nominal_training_coverage():
    p = make_panel()
    for additive in (False, True):
        m = DecayedMean(5)
        m.additive = additive
        q = m.fit(p).predict(p)
        assert abs(((p.y >= q[..., 0]) & (p.y <= q[..., 2])).mean() - 0.9) < 0.01


def test_seasonal_table_uses_the_decision_hour():
    p = make_panel(3 * 3600, assets=("AAA",))
    s = Seasonal().fit(p)
    h = 1
    m = (p.ts // (3600 * SEC)) % 24 == h
    np.testing.assert_allclose(s.table[("v_AAA", h)], np.median(np.log(p.y[m]), 0))


def brute_online(method, y, q, ts, horizon, init, alpha=0.05, gamma=0.005, window=1000):
    """Direct transcription: recompute everything from lists at every step (rolling and ACI)."""
    s = scores(y, q)
    out = np.zeros(s.shape)
    for j, k in np.ndindex(s.shape[1:]):
        past = [x for x in init[:, j, k] if np.isfinite(x)]
        level, done, issued = alpha, 0, []
        for i in range(len(ts)):
            while done < i and ts[done] + horizon <= ts[i]:
                if np.isfinite(s[done, j, k]):
                    if method == "aci":
                        level = min(max(level + gamma * (alpha - float(s[done, j, k] > issued[done])), 0), CAP)
                    past.append(s[done, j, k])
                done += 1
            w = np.sort(past[-window:])
            issued.append(conformal_quantile(w, min(max(level, 1 / (len(w) + 1) + 1e-9), CAP)))
            out[i, j, k] = issued[-1]
    e = np.exp(np.minimum(out, 50))
    r = q.copy()
    r[..., 0], r[..., 2] = np.minimum(q[..., 0] / e[..., 0], q[..., 1]), np.maximum(q[..., 2] * e[..., 1], q[..., 1])
    return r


def two_streams(n=500):
    g = np.random.default_rng(5)
    y = np.exp(np.concatenate([g.normal(0, 0.3, (n, 2)), g.normal(1, 1.5, (n, 2))]))
    y[g.random(y.shape) < 0.05] = np.nan
    q = np.exp(np.broadcast_to([-0.5, 0.0, 0.7], (2 * n, 2, 3))).copy()
    return y, q, np.tile(np.arange(n) * 5, 2), np.repeat(["A", "B"], n)


@pytest.mark.parametrize("method", ["rolling", "aci"])
def test_online_calibration_equals_brute_force_with_independent_streams(method):
    y, q, ts, key = two_streams()
    init = seeds(scores(y[:, :], q), key, ts, window=80)
    out, _ = run_online(method, y, q, ts, key, 30, init)
    for k in ("A", "B"):
        m = key == k
        np.testing.assert_allclose(out[m], brute_online(method, y[m], q[m], ts[m], 30, init[k]), rtol=1e-12)


def test_seeds_are_per_stream_time_ordered_and_pooled_for_unknown_streams():
    ts = np.array([3, 1, 2, 1, 2, 3])
    key = np.array(["A", "A", "A", "B", "B", "B"])
    s = (ts + 10.0 * (key == "B"))[:, None, None] * np.ones((1, 1, 2))
    z = seeds(s, key, ts, window=2)
    assert z["A"][:, 0, 0].tolist() == [2, 3] and z["B"][:, 0, 0].tolist() == [12, 13]
    assert sorted(z[POOLED][:, 0, 0].tolist()) == [3, 13]
    y, q, t2, _ = two_streams(50)
    a, _ = run_online("rolling", y[:50], q[:50], t2[:50], np.repeat("new", 50), 30, {POOLED: scores(y, q)})
    assert np.isfinite(a).all()


def test_a_miss_below_the_interval_does_not_move_the_upper_bound():
    n = 300
    q = np.exp(np.broadcast_to([-0.5, 0.0, 0.5], (n, 1, 3))).copy()
    y = np.full((n, 1), 1.0)
    low = y.copy()
    low[50:60] = 1e-3
    init = {POOLED: scores(np.exp(np.random.default_rng(0).normal(0, 0.3, (500, 1))), q[:1].repeat(500, 0))}
    a, _ = run_online("aci", y, q, np.arange(n) * 5, np.zeros(n, int), 30, init)
    b, _ = run_online("aci", low, q, np.arange(n) * 5, np.zeros(n, int), 30, init)
    assert (b[..., 0] < a[..., 0] - 1e-9).any()
    assert (b[..., 2] <= a[..., 2] + 1e-12).all()


def test_dtaci_expert_update_uses_the_supremum_of_covering_levels():
    g = np.random.default_rng(1)
    base = np.sort(g.normal(size=99))
    for x in [*g.normal(size=20), base[93], base[94] + 1e-6, base[94] - 1e-6]:
        c = OnlineCalibrator("dtaci", base)
        beta = max((b for b in np.arange(1, 101) / 100 if x <= conformal_quantile(base, b - 1e-6)), default=0.0)
        d = beta - c.levels
        w = np.exp(-c.eta * (0.05 * d - np.minimum(0, d)))
        w = (1 - c.sigma) * w + c.sigma * w.mean()
        want = np.clip(0.05 + np.array(c.GAMMAS) * (0.05 - float(beta < 0.05)), 0, CAP)
        c.observe(float(x), 0.0)
        np.testing.assert_allclose(c.levels, want)
        np.testing.assert_allclose(c.w, w / w.sum())


def test_dtaci_shifts_weight_to_fast_experts_under_constant_misses():
    c = OnlineCalibrator("dtaci", np.arange(200.0))
    for _ in range(100):
        c.observe(1e9, 0.0)
    assert c.w[-2:].sum() > 0.7 and np.isclose(c.w.sum(), 1)


def test_primary_metric_weights_assets_equally():
    y = np.concatenate([np.full((900, 1), 1.0), np.full((100, 1), 1.0)])
    q = np.ones((1000, 1, 3))
    q[900:] = 3.0
    asset = np.repeat(["A", "B"], [900, 100])
    want = 0.5 * pinball(y[900:], q[900:]).mean()
    assert np.isclose(summarize(y, q, asset, ["t"])["pinball"], want)


def test_bootstrap_is_paired_and_respects_blocks():
    g = np.random.default_rng(0)
    day = np.repeat(np.arange(40), 100)
    level = np.exp(g.normal(0, 1, 40))[day][:, None]  # large shared day effect
    a, b = level * 1.01, level * 1.0
    asset = np.repeat("A", 4000)
    r = block_bootstrap(a, b, asset, day, 300)
    assert np.isclose(r["rel_lo"], 0.01) and np.isclose(r["rel_hi"], 0.01)  # pairing removes the day effect entirely
    noise = g.normal(0, 1, 40)[day][:, None]
    wide = block_bootstrap(5 + noise, np.full((4000, 1), 5.0), asset, day, 300)
    naive = block_bootstrap(5 + noise, np.full((4000, 1), 5.0), asset, np.arange(4000), 300)
    assert wide["diff_hi"] - wide["diff_lo"] > 5 * (naive["diff_hi"] - naive["diff_lo"])


def test_abstention_and_risk_coverage_point_the_right_way():
    q = np.exp(np.array([[[-0.1, 0, 0.1]], [[-2.0, 0, 2.0]]]))
    ab = Abstainer(np.array([1.0]), 3.0)
    assert ab.reasons(q, np.array([0.0, 0.0])).ravel().tolist() == [0, 1]
    assert ab.reasons(q, np.array([5.0, 0.0])).ravel().tolist() == [2, 1]
    u = np.linspace(0, 1, 1000)
    rc = risk_coverage(u, u)
    assert rc[0]["error"] < rc[-1]["error"]


def test_regime_labels_increase_with_the_feature():
    p = make_panel(200, assets=("AAA",))
    p = dataclasses.replace(p, features=["log_rv_300", "log_spread_bps", "log_usd_ask_10bps", "z"])
    e = {"volatility": [-0.5, 0.5], "spread": [-0.5, 0.5], "depth": [0.0, 1.0]}
    r = regimes(p, e)["volatility"]
    x = p.last[:, 0]
    ok = np.isfinite(x)
    assert (r[ok & (x < -0.5)] == 0).all() and (r[ok & (x > 0.5)] == 2).all()
