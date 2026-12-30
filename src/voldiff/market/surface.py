"""The 9 x 11 grid and the exact volatility surface."""

import numpy as np
from scipy.interpolate import CubicSpline

from .bates import BatesParams, otm_prices
from .black_scholes import implied_vol

M_GRID = np.array([0.6, 0.7, 0.8, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2, 1.3, 1.4])


TAU_GRID = np.array([1 / 252, 1 / 52, 2 / 52, 1 / 12, 1 / 6, 1 / 4, 1 / 2, 3 / 4, 1.0])


N_TAU, N_M = TAU_GRID.size, M_GRID.size


N_GRID = N_TAU * N_M


class SurfaceMap:
    """Spline from the variance to the 99 exact log implied volatilities."""

    def __init__(self, p: BatesParams, n_nodes: int = 240, v_min: float = 1e-3, v_max: float = 1.0):
        self.log_v = np.linspace(np.log(v_min), np.log(v_max), n_nodes)
        self.table = exact_log_iv(np.exp(self.log_v), p)
        self._spline = CubicSpline(self.log_v, self.table, axis=0)

    def __call__(self, v):
        x = np.clip(np.log(np.asarray(v, dtype=float)), self.log_v[0], self.log_v[-1])
        return self._spline(x)


def exact_log_iv(v, p: BatesParams) -> np.ndarray:
    """Log implied volatilities on the grid from Fourier prices, shape (n, 99)."""
    v = np.atleast_1d(v)
    out = np.empty((v.size, N_TAU, N_M))
    for j, tau in enumerate(TAU_GRID):
        out[:, j] = np.log(
            implied_vol(np.maximum(otm_prices(v, tau, M_GRID, p), 1e-10), M_GRID, tau)
        )
    return out.reshape(v.size, N_GRID)


def interp_vol(log_iv, m, tau: float):
    """Bilinear implied volatility at one maturity, linear beyond the edges."""
    iv = np.exp(np.asarray(log_iv)).reshape(-1, N_TAU, N_M)
    j = int(np.clip(np.searchsorted(TAU_GRID, tau) - 1, 0, N_TAU - 2))
    wt = (tau - TAU_GRID[j]) / (TAU_GRID[j + 1] - TAU_GRID[j])
    row = (1 - wt) * iv[:, j] + wt * iv[:, j + 1]
    i = np.clip(np.searchsorted(M_GRID, m) - 1, 0, N_M - 2)
    wm = (m - M_GRID[i]) / (M_GRID[i + 1] - M_GRID[i])
    n = np.arange(iv.shape[0])[:, None]
    return np.maximum((1 - wm) * row[n, i] + wm * row[n, i + 1], 1e-3)
