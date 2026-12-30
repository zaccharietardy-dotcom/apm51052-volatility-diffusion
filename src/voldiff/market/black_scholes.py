"""Black-Scholes prices and implied volatilities, zero rate."""

import numpy as np
from scipy.special import ndtr


def bs_otm(m, tau, sigma):
    """Out-of-the-money Black-Scholes price / S, zero rate."""
    q = sigma * np.sqrt(tau)
    d1 = -np.log(m) / q + 0.5 * q
    d2 = d1 - q
    return np.where(m >= 1, ndtr(d1) - m * ndtr(d2), m * ndtr(-d2) - ndtr(-d1))


def bs_price(m, tau, sigma, is_call):
    """Black-Scholes price / S, payoff at expiry."""
    m, tau, sigma, is_call = np.broadcast_arrays(m, tau, sigma, is_call)
    payoff = np.where(is_call, np.maximum(1 - m, 0), np.maximum(m - 1, 0))
    t = np.where(tau > 0, tau, 1.0)
    parity = np.where(is_call == (m >= 1), 0.0, np.where(is_call, 1 - m, m - 1))
    return np.where(tau > 0, bs_otm(m, t, sigma) + parity, payoff)


def bs_delta_vega(m, tau, sigma, is_call):
    """Delta, and vega / S."""
    q = sigma * np.sqrt(tau)
    d1 = -np.log(m) / q + 0.5 * q
    vega = np.exp(-0.5 * d1**2) / np.sqrt(2 * np.pi) * np.sqrt(tau)
    return ndtr(d1) - np.where(is_call, 0.0, 1.0), vega


def implied_vol(otm, m, tau, n_iter: int = 60):
    """Implied volatility by bisection."""
    otm, m, tau = np.broadcast_arrays(otm, m, tau)
    lo, hi = np.full(otm.shape, 1e-3), np.full(otm.shape, 5.0)
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        below = bs_otm(m, tau, mid) < otm
        lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
    bad = (otm <= 0) | (lo <= 1e-3) | (hi >= 5.0)
    return np.where(bad, np.nan, 0.5 * (lo + hi))
