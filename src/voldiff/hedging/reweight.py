"""Extension: weights that remove the drift of the scenarios."""

import numpy as np


def entropic_weights(x, eta: float, floor: float = 0.0, n_iter: int = 60, tol: float = 1e-10):
    """Weights closest to uniform with near-zero mean moves, by Newton on the dual."""
    b, _n, d = x.shape
    s = np.maximum(x.std(1, keepdims=True), floor)
    z = x / np.where(s > 0, s, 1.0)
    lam = np.zeros((b, d))
    tol_i = np.full((b, d), eta)

    def dual(l_):
        a = np.einsum("bnd,bd->bn", z, l_)
        top = a.max(1, keepdims=True)
        e = np.exp(a - top)
        val = np.log(e.mean(1)) + top[:, 0] + 0.5 * (tol_i * l_**2).sum(1)
        return val, e / e.sum(1, keepdims=True)

    val, w = dual(lam)
    for _ in range(n_iter):
        mean = np.einsum("bn,bnd->bd", w, z)
        grad = mean + tol_i * lam
        if np.abs(grad).max() < tol:
            break
        c = z - mean[:, None]
        hess = np.einsum("bn,bnd,bne->bde", w, c, c) + tol_i[:, :, None] * np.eye(d)
        step = np.linalg.solve(hess, grad[..., None])[..., 0]
        slope, t = (grad * step).sum(1), np.ones(b)
        for _ in range(40):
            new_val, new_w = dual(lam - t[:, None] * step)
            bad = new_val > val - 1e-4 * t * slope + 1e-14
            if not bad.any():
                break
            t = np.where(bad, 0.5 * t, t)
        ok = ~bad
        lam = np.where(ok[:, None], lam - t[:, None] * step, lam)
        val, w = np.where(ok, new_val, val), np.where(ok[:, None], new_w, w)
        if not ok.any():
            break
    return w, lam
