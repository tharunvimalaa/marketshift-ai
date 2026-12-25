import numpy as np
import pytest
import torch

from marketshift.models.neural import Normalizer, QuantileForecaster, TCNEncoder, count_params

F, L, T = 12, 64, 4


def make(arch, **hp):
    torch.manual_seed(0)
    return QuantileForecaster(arch, Normalizer(torch.zeros(F), torch.ones(F)), [2, 3, 4, 5], L, hp).eval()


@pytest.mark.parametrize("arch", ["tcn", "transformer", "lstm"])
def test_shape_order_and_missing_values(arch):
    m = make(arch)
    torch.nn.init.normal_(m.head.weight, std=0.5)
    x = torch.randn(7, L, F)
    x[0, -1, 2] = float("nan")
    x[1, 10] = float("nan")
    q = m(x)
    assert q.shape == (7, T, 3)
    assert torch.isfinite(q).all() and (q > 0).all()
    assert (q[..., 0] <= q[..., 1]).all() and (q[..., 1] <= q[..., 2]).all()


def test_untrained_median_is_the_anchor():
    m, x = make("transformer"), torch.randn(3, L, F)
    np.testing.assert_allclose(m(x)[..., 1].detach().numpy(), torch.exp(x[:, -1, 2:6]).numpy(), rtol=1e-5)


def test_tcn_receptive_field_covers_most_of_the_context():
    assert TCNEncoder(F, dilations=(1, 2, 4, 8), kernel=5).receptive_field == 61


def test_transformer_is_compact():
    assert 300_000 < count_params(make("transformer")) < 700_000
