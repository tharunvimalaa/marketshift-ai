"""The native engine must reproduce the independent Python reference on synthetic and real events."""
import marketshift_native as native
import numpy as np
import pytest

from marketshift.reference.engine import run_reference
from tests.conftest import real_events


def run_native(ev, chunks=1):
    e = native.StreamingEngine()
    parts = []
    for idx in np.array_split(np.arange(len(ev["ts"])), chunks):
        e.on_events(*(ev[c][idx] for c in ("ts", "type", "side", "price", "qty")))
        parts.append(e.take())
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}, e.feature_names


def as_rows(ev):
    return list(zip(*(ev[c].tolist() for c in ("ts", "type", "side", "price", "qty")), strict=True))


def as_cols(rows):
    a = list(zip(*rows, strict=True))
    return {"ts": np.array(a[0], np.int64), "type": np.array(a[1], np.uint8), "side": np.array(a[2], np.uint8),
            "price": np.array(a[3]), "qty": np.array(a[4])}


def check(ev):
    n, names = run_native(ev)
    r = run_reference(as_rows(ev))
    assert len(n["ts"]) == len(r["ts"]) > 5
    np.testing.assert_array_equal(n["ts"], r["ts"])
    np.testing.assert_array_equal(n["valid"], r["valid"])
    np.testing.assert_allclose(n["mid"], r["mid"], rtol=1e-12)
    np.testing.assert_allclose(n["cost"], r["cost"], rtol=1e-6, atol=1e-7)  # bps; float VWAP cancellation ~1e-8
    np.testing.assert_allclose(n["matured"], r["matured"], rtol=1e-6, atol=1e-7)
    for i, name in enumerate(names):
        np.testing.assert_allclose(n["features"][:, i], r["features"][:, i], rtol=2e-5, atol=2e-5, err_msg=name)


def test_synthetic(synth):
    check(synth)


def test_real_btc():
    rows = real_events(250_000)
    if rows is None:
        pytest.skip("raw Tardis sample not downloaded")
    check(as_cols(rows))


def test_streaming_equals_batch(synth):
    a, _ = run_native(synth)
    b, _ = run_native(synth, chunks=97)
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])


def test_fast_python_book_matches_reference(synth):
    from marketshift.reference.engine import RefBook
    from marketshift.reference.fast_book import FastBook

    a, b = RefBook(), FastBook()
    for _, k, s, p, q in as_rows(synth):
        if k != 2:
            a.apply(k, s, p, q)
            b.apply(k, s, p, q)
            t = a.best()
            if t:
                assert b.best() == (t[0], t[2])
