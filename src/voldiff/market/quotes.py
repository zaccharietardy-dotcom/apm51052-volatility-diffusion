"""Noisy quotes, smoothed surfaces and training windows."""

import numpy as np

from ..config import DAYS, HISTORY, QUOTE_NOISE, QUOTES
from .bates import BatesParams, simulate_path
from .black_scholes import bs_delta_vega
from .surface import M_GRID, N_M, N_TAU, TAU_GRID, SurfaceMap


def quote_chain(clean, rng, count=QUOTES, noise=QUOTE_NOISE):
    """Random contracts of each day: moneyness, maturity, noisy implied volatility."""
    n = len(clean)
    m = np.clip(np.exp(rng.normal(-0.03, 0.22, (n, count))), M_GRID[0], M_GRID[-1])
    t = np.exp(rng.uniform(np.log(TAU_GRID[0]), np.log(TAU_GRID[-1]), (n, count)))
    j = np.clip(np.searchsorted(TAU_GRID, t) - 1, 0, N_TAU - 2)
    i = np.clip(np.searchsorted(M_GRID, m) - 1, 0, N_M - 2)
    root = np.sqrt(TAU_GRID)
    a = (np.sqrt(t) - root[j]) / (root[j + 1] - root[j])
    b = (m - M_GRID[i]) / (M_GRID[i + 1] - M_GRID[i])
    z, day = clean.reshape(n, N_TAU, N_M), np.arange(n)[:, None]
    low = (1 - b) * z[day, j, i] + b * z[day, j, i + 1]
    high = (1 - b) * z[day, j + 1, i] + b * z[day, j + 1, i + 1]
    error = noise * rng.standard_normal(m.shape)
    return m, t, np.exp((1 - a) * low + a * high + error)


def smooth(m, t, vol):
    """Vega-weighted Gaussian kernel estimate of the surface."""
    gm, gt = np.tile(M_GRID, N_TAU), np.repeat(TAU_GRID, N_M)
    vega = bs_delta_vega(m, t, vol, True)[1]
    distance = (m[..., None] - gm) ** 2 + (t[..., None] - gt) ** 2
    kernel = np.exp(-distance / (2 * 0.01)) * vega[..., None]
    return (kernel * vol[..., None]).sum(-2) / kernel.sum(-2)


def states(ret, log_iv):
    """Stack log-IV and the daily return repeated over the grid."""
    return np.concatenate([log_iv, np.broadcast_to(ret[..., None], log_iv.shape)], -1).astype("f")


def market(n, seed, event=None, variance=False):
    """Observed states (n, 198) and true log-IV surfaces (n, 99)."""
    rng = np.random.default_rng(seed)
    p = BatesParams()
    ret, v = simulate_path(n, rng, p, event)
    true = SurfaceMap(p)(v)
    blocks = np.array_split(true, max(1, n // 200))
    observed = np.concatenate([smooth(*quote_chain(b, rng)) for b in blocks])
    data = states(ret, np.log(observed))
    if not np.isfinite(data).all():
        raise ValueError("Non-finite synthetic observations")
    return (data, true, v) if variance else (data, true)


def windows(x):
    """All overlapping windows of 22 days."""
    return x[np.arange(len(x) - HISTORY)[:, None] + np.arange(DAYS)]
