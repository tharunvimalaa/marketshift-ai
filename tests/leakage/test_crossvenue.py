"""Binance inputs: no trade from the last second or later may reach a row, and simple values are right."""
import numpy as np
import polars as pl

from marketshift.datasets import crossvenue as cv

DAY_US = 1_730_419_200_000_000


def _trades(rng, n=40_000):
    t = np.sort(rng.integers(0, 3_600_000_000, n)) + DAY_US
    return pl.DataFrame({"id": np.arange(n), "price": 100 * np.exp(np.cumsum(rng.normal(0, 1e-5, n))), "qty": rng.exponential(1, n), "t": t, "sell": rng.random(n) < 0.5})


def test_only_trades_older_than_one_second_are_used():
    rng = np.random.default_rng(0)
    df, at, mid = _trades(rng), np.arange(3600), np.full(3600, 100.0)
    a = cv.features(cv.seconds(df, DAY_US), at, mid)
    for T in (400, 1234, 3000):
        cut = DAY_US + (T - 1) * 1_000_000
        changed = df.with_columns(pl.when(pl.col("t") >= cut).then(pl.col("price") * 3).otherwise(pl.col("price")).alias("price"),
                                  pl.when(pl.col("t") >= cut).then(pl.col("qty") * 9).otherwise(pl.col("qty")).alias("qty"))
        b = cv.features(cv.seconds(changed, DAY_US), at, mid)
        np.testing.assert_array_equal(a[: T + 1], b[: T + 1])
        assert not np.array_equal(a[T + 1], b[T + 1])  # the very next row does see it, so the delay is not longer than stated


def test_values_against_direct_calculation():
    df = _trades(np.random.default_rng(1))
    T, X = 2000, cv.features(cv.seconds(df, DAY_US), np.arange(3600), np.full(3600, 100.0))
    end = DAY_US + (T - 1) * 1_000_000
    w = df.filter((pl.col("t") < end) & (pl.col("t") >= end - 30_000_000))
    usd, sign = (w["price"] * w["qty"]).to_numpy(), np.where(w["sell"].to_numpy(), -1, 1)
    before = df.filter(pl.col("t") < end - 30_000_000)["price"][-1]
    got = dict(zip([n.removeprefix("bn_futures_") for n in cv.names()[: X.shape[1]]], X[T], strict=True))
    np.testing.assert_allclose([got["ret_30"], got["logusd_30"], got["imb_30"]],
                               [1e4 * np.log(w["price"][-1] / before), np.log1p(usd.sum()), (usd * sign).sum() / usd.sum()], rtol=1e-4)
    assert np.isnan(X[100, cv.names().index("bn_futures_ret_300")])  # not enough history yet
