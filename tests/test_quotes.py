import numpy as np
import torch

from voldiff.market.bates import BatesParams, simulate_path, vix
from voldiff.market.quotes import market, smooth, windows
from voldiff.models.volgan import condition


def test_crisis_is_not_anticipated():
    p = BatesParams()
    (r0, v0), (r1, v1) = (
        simulate_path(60, np.random.default_rng(4), p, event, burn=20)
        for event in (None, (30, -0.1, 80.0))
    )
    np.testing.assert_array_equal(r0[:30], r1[:30])
    np.testing.assert_array_equal(v0[:30], v1[:30])
    np.testing.assert_allclose([r1[30], vix(v1[30], p)], [-0.1, 80])


def test_kernel_preserves_constants():
    m, t = np.random.default_rng(0).uniform(0.7, 1.3, (2, 2, 60))
    np.testing.assert_allclose(smooth(m, t, np.full((2, 60), 0.2)), 0.2)


def test_no_lookahead_and_shape():
    x = torch.randn(60, 198)
    saved = condition(x, torch.tensor([21, 22]))
    x[23:] += 20
    assert torch.equal(condition(x, torch.tensor([21, 22])), saved)
    assert windows(x).shape == (39, 22, 198)


def test_market_is_finite_and_quotes_follow_the_true_surface():
    data, true = market(85, 900, (40, -0.1, 80.0))
    assert np.isfinite(data).all() and np.isfinite(true).all()
    assert np.corrcoef(data[:, 38], true[:, 38])[0, 1] > 0.9
