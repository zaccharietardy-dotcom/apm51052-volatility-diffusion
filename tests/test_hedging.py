"""Hedging back-test against a plain loop, solver optimality."""

import numpy as np
import pytest

from voldiff.config import HEDGE_CALL, HEDGE_K, M0S, N_DAYS, S0
from voldiff.hedging.backtest import Backtest, half_spread
from voldiff.hedging.lasso import lasso
from voldiff.market.bates import DT
from voldiff.market.black_scholes import bs_price
from voldiff.market.quotes import market
from voldiff.market.surface import interp_vol


@pytest.fixture(scope="module")
def world():
    x, true = market(90, 3000)
    x[:, :99] = true
    return x, Backtest(x[:, -1], x[:, :99], x[:, :99], np.array([21, 42]))


def test_accounts_match_a_plain_loop(world):
    mk, bt = world
    rng = np.random.default_rng(0)
    phi, a = rng.normal(size=(12, N_DAYS, 8)), rng.normal(size=(12, N_DAYS))
    same = bt.split(bt.market[:, 0], bt.x[:, 0] * S0)[2]
    phi = np.where(same[:, None], 0, phi)
    got = bt.evaluate(phi, a)
    for e, q in ((0, 0), (1, 4)):
        s, b = bt.starts[e], 6 * e + q
        index = S0 * np.exp(np.r_[0, np.cumsum(mk[s + 1 : s + N_DAYS + 1, -1], dtype=float)])

        def value(k, call, d, s=s, index=index):
            m = np.array([[k * S0 / index[d]]])
            tau = (N_DAYS - d) * DT
            vol = interp_vol(mk[s + d : s + d + 1, :99], m, tau) if tau else 0.2
            return index[d] * bs_price(m, tau, vol, call)[0, 0]

        v = [value(M0S[q], True, d) + value(M0S[q], False, d) for d in range(N_DAYS + 1)]
        h = [
            [*(value(k, c, d) for k, c in zip(HEDGE_K, HEDGE_CALL, strict=True)), index[d]]
            for d in range(N_DAYS + 1)
        ]
        wealth, pos = v[0], np.zeros(8)
        for d in range(N_DAYS):
            fee = sum(half_spread(h[d][i]) * abs(phi[b, d, i] - pos[i]) for i in range(7))
            pos, gain = phi[b, d], sum(phi[b, d, i] * (h[d + 1][i] - h[d][i]) for i in range(8))
            wealth += gain - fee
            np.testing.assert_allclose(got["cumulative"][b, d], v[d + 1] - wealth, atol=1e-8)
            np.testing.assert_allclose(
                got["daily"][b, d], v[d + 1] - v[d] - a[b, d] - gain, atol=1e-8
            )


def test_solver_is_optimal_on_nearly_redundant_hedges(world):
    mk, bt = world
    rng = np.random.default_rng(1)
    ret = rng.normal(0, 0.01, (2, 100))
    x = mk[bt.days[:, 3], None, :99] + rng.normal(0, 0.02, (2, 100, 99))
    y, h, _ = bt.split(*bt.changes(3, ret, x))
    w, prev = np.full(y.shape, 0.01), np.zeros((12, 8))
    th = np.repeat(0.05 * half_spread(np.array([[40.0, 60, 70, 80, 70, 60, 40, 0]])), 12, 0)
    phi, a = lasso(h, y, w, prev, th)

    def objective(f):
        c = np.einsum("bn,bn->b", w, y - np.einsum("bnd,bd->bn", h, f))
        gap = y - c[:, None] - np.einsum("bnd,bd->bn", h, f)
        return (w * gap**2).sum(1) + (th * np.abs(f)).sum(1)

    rng, best = np.random.default_rng(2), objective(phi)
    for size in (1e-4, 1e-2, 1):
        for _ in range(200):
            trial = phi + size * rng.normal(size=phi.shape)
            assert (objective(trial) >= best - 1e-7 * (1 + best)).all()


def test_common_drift_does_not_move_the_hedge():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(1, 80, 2))
    y, w = x @ np.array([1.0, 0.5]) + 0.2 * rng.normal(size=(1, 80)), np.full((1, 80), 1 / 80)
    first, second = (lasso(x + c, y, w, np.zeros((1, 2)), np.full((1, 2), 0.05))[0] for c in (0, 1))
    np.testing.assert_allclose(first, second, atol=1e-6)


def test_no_target_in_hedge(world):
    _, bt = world
    _, h, mask = bt.split(bt.market, bt.x)
    assert mask.sum() == 4
    assert np.all(h.transpose(0, 2, 1)[mask] == 0)
