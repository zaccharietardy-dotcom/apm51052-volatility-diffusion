"""Transaction-cost Lasso of equation (12)."""

import warnings

import numpy as np


def _optimal(theta, sign, g, q, half, live, tol):
    """Whether each candidate satisfies the Lasso optimality conditions."""
    r = q - np.einsum("bde,be->bd", g, theta)
    bad = np.where(sign != 0, np.abs(r - half * sign), np.maximum(np.abs(r) - half, 0))
    return (((bad <= tol) & (theta * sign >= 0)) | ~live).all(1)


def lasso(x, y, w, prev, thresh, n_iter: int = 40000, tol: float = 1e-7):
    """Batched Lasso on position changes with a free intercept, by coordinate descent."""
    mx, my = np.einsum("bn,bnd->bd", w, x), (w * y).sum(1)
    xc, yc = x - mx[:, None], y - my[:, None]
    g = np.einsum("bn,bnd,bne->bde", w, xc, xc)
    q = np.einsum("bn,bnd,bn->bd", w, xc, yc) - np.einsum("bde,be->bd", g, prev)
    diag = np.einsum("bdd->bd", g)
    live = diag > 1e-12
    inv, half = np.where(live, 1 / np.where(live, diag, 1), 0), 0.5 * thresh
    tol_i = tol * np.sqrt(diag * np.maximum((w * yc**2).sum(1), 1e-12)[:, None]) + 1e-14
    theta, todo = np.zeros_like(prev), np.arange(len(prev))
    for _ in range(n_iter // 25):
        gg, qq, dd, th, iv, t = g[todo], q[todo], diag[todo], half[todo], inv[todo], theta[todo]
        for _ in range(25):
            for i in range(t.shape[1]):
                rho = qq[:, i] - np.einsum("bd,bd->b", gg[:, i], t) + dd[:, i] * t[:, i]
                t[:, i] = np.sign(rho) * np.maximum(np.abs(rho) - th[:, i], 0) * iv[:, i]
        sgn, eye = np.sign(t), np.eye(t.shape[1])
        on = sgn != 0
        a = np.where(on[:, :, None] & on[:, None], gg, 0) + (~on)[:, :, None] * eye
        a += 1e-14 * np.maximum(dd.max(1), 1)[:, None, None] * eye
        exact = np.linalg.solve(a, np.where(on, qq - th * sgn, 0)[..., None])[..., 0]
        good = _optimal(exact, sgn, gg, qq, th, live[todo], tol_i[todo])
        t = np.where(good[:, None], exact, t)
        good |= _optimal(t, sgn, gg, qq, th, live[todo], tol_i[todo])
        theta[todo], todo = t, todo[~good]
        if not len(todo):
            break
    else:
        warnings.warn(
            f"LASSO: {len(todo)} of {len(prev)} problems stopped before optimality", stacklevel=2
        )
    phi = prev + theta
    return phi, my - (phi * mx).sum(1)
