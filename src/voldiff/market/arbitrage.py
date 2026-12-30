"""Static arbitrage penalties, equations (1) to (5) of the paper."""

import math

import numpy as np
import torch

from .black_scholes import bs_price
from .surface import M_GRID, N_M, N_TAU, TAU_GRID


def call_surface(log_iv) -> np.ndarray:
    """Call prices / S on the grid."""
    iv = np.exp(np.asarray(log_iv, dtype=float)).reshape(-1, N_TAU, N_M)
    return bs_price(M_GRID[None, None], TAU_GRID[None, :, None], iv, True)


def penalties(log_iv) -> dict[str, np.ndarray]:
    """Calendar, call-spread and butterfly penalties of each surface."""
    c = call_surface(log_iv)
    slope = np.diff(c, axis=2) / np.diff(M_GRID)
    cal = TAU_GRID[:-1, None] * (c[:, :-1] - c[:, 1:]) / np.diff(TAU_GRID)[:, None]

    def pos(x):
        return np.where(x > 1e-13, x, 0.0)

    return {
        "l1": pos(cal).sum((1, 2)),
        "l2": pos(slope).sum((1, 2)),
        "l3": pos(slope[:, :, :-1] - slope[:, :, 1:]).sum((1, 2)),
    }


def penalty_torch(log_iv: torch.Tensor) -> torch.Tensor:
    """Differentiable sum of the three penalties."""
    kw = {"device": log_iv.device, "dtype": log_iv.dtype}
    m, tau = torch.tensor(M_GRID, **kw), torch.tensor(TAU_GRID, **kw)
    q = log_iv.reshape(-1, N_TAU, N_M).exp() * tau.sqrt()[:, None]
    d1 = -m.log() / q + 0.5 * q

    def cdf(x):
        return 0.5 * (1 + torch.erf(x / math.sqrt(2)))

    c = cdf(d1) - m * cdf(d1 - q)
    slope = c.diff(dim=2) / m.diff()
    cal = tau[:-1, None] * (c[:, :-1] - c[:, 1:]) / tau.diff()[:, None]
    return (
        cal.relu().sum((1, 2))
        + slope.relu().sum((1, 2))
        + (slope[:, :, :-1] - slope[:, :, 1:]).relu().sum((1, 2))
    )
