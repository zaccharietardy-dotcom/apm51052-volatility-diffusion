"""Synthetic market: stochastic variance, price jumps and rare crises."""

from dataclasses import dataclass

import numpy as np

DT = 1.0 / 252.0


_GL_X, _GL_W = np.polynomial.legendre.leggauss(1200)


@dataclass(frozen=True)
class BatesParams:
    """Bates dynamics with rare joint crises, fitted by market/calibration.py."""

    kappa: float = 5.94
    theta: float = 0.026
    xi: float = 0.39
    rho: float = -0.935
    lam: float = 2.65
    mu_j: float = -0.016
    sigma_j: float = 0.0267
    lam_c: float = 0.3
    mu_c: float = -0.05
    sigma_c: float = 0.03
    mu_v: float = 0.269

    @property
    def feller(self) -> float:
        """Above 1, the variance never reaches zero."""
        return 2 * self.kappa * self.theta / self.xi**2

    @property
    def kbar(self) -> float:
        """Mean relative jump size."""
        return float(np.exp(self.mu_j + 0.5 * self.sigma_j**2) - 1.0)

    @property
    def kbar_c(self) -> float:
        """Mean relative index move in a crisis."""
        return float(np.exp(self.mu_c + 0.5 * self.sigma_c**2) - 1.0)


def log_cf_coefficients(u, tau: float, p: BatesParams):
    """(A, D) with E[exp(iu ln S_T/S_t) | v_t = v] = exp(A(u) + D(u) v)."""
    u = np.asarray(u, dtype=complex)
    b = p.kappa - p.rho * p.xi * 1j * u
    d = np.sqrt(b * b + p.xi**2 * (u * u + 1j * u))
    g = (b - d) / (b + d)
    e = np.exp(-d * tau)
    a_heston = p.kappa * p.theta / p.xi**2 * ((b - d) * tau - 2 * np.log((1 - g * e) / (1 - g)))
    big_d = (b - d) / p.xi**2 * (1 - e) / (1 - g * e)
    jump = (
        p.lam * tau * (np.exp(1j * u * p.mu_j - 0.5 * p.sigma_j**2 * u * u) - 1 - 1j * u * p.kbar)
    )
    if p.lam_c == 0:
        return a_heston + jump, big_d
    c = p.mu_v * (b - d) / p.xi**2
    a0, a1 = 1 - c, g - c
    integral = tau / a0 + (a1 / a0 - g) / (d * a1) * np.log((a0 - a1 * e) / (1 - g))
    size = np.exp(1j * u * p.mu_c - 0.5 * p.sigma_c**2 * u * u)
    return a_heston + jump + p.lam_c * (size * integral - tau - 1j * u * p.kbar_c * tau), big_d


def otm_prices(v, tau: float, m, p: BatesParams, chunk: int = 2_000_000) -> np.ndarray:
    """Out-of-the-money prices / S by damped Fourier inversion."""
    v = np.atleast_1d(np.asarray(v, dtype=float))
    m = np.broadcast_to(np.atleast_2d(np.asarray(m, dtype=float)), (v.size, np.shape(m)[-1]))
    out = np.empty(m.shape)
    upper = min(4000.0, 40.0 / np.sqrt(max(float(v.min()), 2e-3) * tau))
    x = 0.5 * (_GL_X + 1.0)
    u, w = upper * x**2, _GL_W * upper * x
    rows, cols = np.indices(m.shape)
    for alpha, mask in ((-3.0, m < 1.0), (2.0, m >= 1.0)):
        if not mask.any():
            continue
        a_u, d_u = log_cf_coefficients(u - (alpha + 1) * 1j, tau, p)
        kernel = w * np.exp(a_u) / (alpha**2 + alpha - u**2 + 1j * (2 * alpha + 1) * u)
        r, c = rows[mask], cols[mask]
        logm = np.log(m[r, c])
        res = np.empty(r.size)
        step = max(1, chunk // u.size)
        for s in range(0, r.size, step):
            sl = slice(s, s + step)
            z = np.exp(np.outer(v[r[sl]], d_u) - 1j * np.outer(logm[sl], u))
            res[sl] = np.exp(-alpha * logm[sl]) / np.pi * (z @ kernel).real
        out[r, c] = res
    return out


def simulate_step(v, rng: np.random.Generator, p: BatesParams, substeps: int = 8):
    """One trading day from variance v: log return and closing variance."""
    v0 = np.asarray(v, dtype=float)
    h = DT / substeps
    c = p.xi**2 * (1 - np.exp(-p.kappa * h)) / (4 * p.kappa)
    dof = 4 * p.kappa * p.theta / p.xi**2
    cur, integral = v0, np.zeros_like(v0)
    for _ in range(substeps):
        nxt = c * rng.noncentral_chisquare(dof, cur * np.exp(-p.kappa * h) / c)
        integral = integral + 0.5 * h * (cur + nxt)
        cur = nxt
    stoch = (cur - v0 - p.kappa * p.theta * DT + p.kappa * integral) / p.xi
    n_jumps = rng.poisson(p.lam * DT, size=v0.shape)
    jumps = n_jumps * p.mu_j + np.sqrt(n_jumps) * p.sigma_j * rng.standard_normal(v0.shape)
    log_ret = (
        -0.5 * integral
        + p.rho * stoch
        + np.sqrt((1 - p.rho**2) * integral) * rng.standard_normal(v0.shape)
        + jumps
        - (p.lam * p.kbar + p.lam_c * p.kbar_c) * DT
    )
    crises = rng.poisson(p.lam_c * DT, size=v0.shape)
    log_ret = log_ret + crises * p.mu_c
    log_ret = log_ret + np.sqrt(crises) * p.sigma_c * rng.standard_normal(v0.shape)
    return log_ret, cur + rng.gamma(crises, p.mu_v)


def vix(v, p: BatesParams, tau: float = 21 * DT):
    """Model VIX: 100 sqrt(-2 E[ln S_T/S_t] / tau)."""
    level = p.theta + p.lam_c * p.mu_v / p.kappa
    pull = (1 - np.exp(-p.kappa * tau)) / (p.kappa * tau)
    jumps = 2 * p.lam * (p.kbar - p.mu_j) + 2 * p.lam_c * (p.kbar_c - p.mu_c)
    return 100 * np.sqrt(level + (v - level) * pull + jumps)


def variance_at(level, p: BatesParams):
    """Variance at which the model VIX equals level."""
    low, high = vix(0.0, p) ** 2, vix(1.0, p) ** 2
    return (level**2 - low) / (high - low)


def simulate_path(n_days, rng, p: BatesParams, event=None, burn=1000):
    """Daily returns and closing variances. event = (day, return, VIX) pins one day."""
    v = np.array([p.theta])
    ret, var = np.empty(n_days), np.empty(n_days)
    for t in range(-burn, n_days):
        r, v = simulate_step(v, rng, p)
        if event is not None and t == event[0]:
            r, v = r * 0 + event[1], v * 0 + variance_at(event[2], p)
        if t >= 0:
            ret[t], var[t] = r[0], v[0]
    return ret, var
