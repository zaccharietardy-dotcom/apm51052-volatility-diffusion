"""One-month straddles hedged with scenarios or Greeks."""

import numpy as np

from ..config import ALPHAS, ETA, HEDGE_CALL, HEDGE_K, M0S, MIN_MOVE, N_DAYS, S0
from ..market.bates import DT
from ..market.black_scholes import bs_delta_vega, bs_price
from ..market.surface import interp_vol
from .lasso import lasso
from .reweight import entropic_weights


def half_spread(p):
    """Half bid-ask spread in index points."""
    return 0.05 + 0.005 * p


class Backtest:
    """Monthly straddles hedged in parallel on one path."""

    def __init__(self, ret, observed, true, starts, m0s=M0S):
        self.true, self.m0s = true, np.asarray(m0s)
        self.starts = np.asarray(starts)
        self.days = self.starts[:, None] + np.arange(N_DAYS + 1)
        level = np.exp(np.cumsum(ret, dtype=float))
        self.x = level[self.days] / level[self.starts][:, None]
        self.k = np.r_[HEDGE_K, np.repeat(self.m0s, 2)]
        self.call = np.r_[HEDGE_CALL, np.tile([False, True], len(self.m0s))]
        self.market, self.marks = (
            np.stack(
                [
                    self._model(self.x[:, j], surface[self.days[:, j]], N_DAYS - j)
                    for j in range(N_DAYS + 1)
                ],
                1,
            )
            for surface in (true, observed)
        )

    def _model(self, x, log_iv, days_left):
        """Contract values for given spot ratios and surfaces."""
        m, tau = self.k / x[:, None], days_left * DT
        vol = interp_vol(log_iv, m, tau) if days_left > 0 else 1.0
        return S0 * x[:, None] * bs_price(m, tau, vol, self.call)

    def changes(self, j, ret, log_iv):
        """One-day contract and spot changes in each scenario."""
        e, n = ret.shape
        x1 = self.x[:, j, None] * np.exp(ret.astype(float))
        prices = self._model(x1.ravel(), log_iv.reshape(e * n, -1), N_DAYS - j - 1)
        return prices.reshape(e, n, -1) - self.marks[:, j, None], S0 * (x1 - self.x[:, j, None])

    def split(self, contracts, index):
        """Targets and hedges per episode and strike. A hedge equal to a target leg is zeroed."""
        h = np.concatenate([contracts[..., :7], index[..., None]], -1)
        tgt = contracts[..., 7:].reshape(*contracts.shape[:-1], len(self.m0s), 2).sum(-1)
        tgt = np.moveaxis(tgt, -1, 1).reshape(-1, *contracts.shape[1:-1])
        h = np.repeat(h, len(self.m0s), axis=0)
        same = np.tile(np.isclose(self.m0s[:, None], HEDGE_K[None]), (len(self.starts), 1))
        same = np.c_[same, np.zeros(len(same), bool)]
        h = np.where(same.reshape(len(same), *([1] * (h.ndim - 2)), 8), 0.0, h)
        return tgt, h, same

    def run_generator(self, scenarios, reweight=False):
        """Scenario hedge: alpha chosen on day one, positions refitted daily."""
        b = len(self.starts) * len(self.m0s)
        phi = np.zeros((b, 8))
        phis, offsets, defects, ess = [], [], [], []
        v0, _, _ = self.split(self.marks[:, 0], self.x[:, 0] * S0)

        def sample(j, role):
            """n next days per history: returns and log-IV surfaces."""
            y, h, excluded = self.split(*self.changes(j, *scenarios(j, role)))
            w = (
                entropic_weights(h, ETA, floor=MIN_MOVE)[0]
                if reweight
                else np.full(y.shape, 1 / y.shape[1])
            )
            return y, h, w, excluded

        for j in range(N_DAYS):
            _, hp, _ = self.split(self.market[:, j], self.x[:, j] * S0)
            costs = np.c_[half_spread(hp[:, :7]), np.zeros(b)]
            if j == 0:
                yt, ht, wt, _ = sample(j, "fit")
                yv, hv, wv, _ = sample(j, "validation")
                best = np.full(b, np.inf)
                alpha = np.full(b, ALPHAS[0])
                for candidate in ALPHAS:
                    f, c = lasso(ht, yt, wt, phi, (candidate * v0)[:, None] * costs)
                    res = yv - c[:, None] - np.einsum("bnd,bd->bn", hv, f)
                    mse = (wv * res**2).sum(1).clip(min=np.finfo(float).tiny)
                    aic = yv.shape[1] * np.log(mse) + 2 * (1 + (np.abs(f) > 1e-8).sum(1))
                    alpha = np.where(aic < best, candidate, alpha)
                    best = np.minimum(best, aic)
            y, h, w, excluded = sample(j, "trade")
            phi, a = lasso(h, y, w, phi, (alpha * v0)[:, None] * costs)
            phi[excluded] = 0.0
            phis.append(phi)
            offsets.append(a)
            scale = h.std(1).clip(min=MIN_MOVE)
            drift = np.einsum("bn,bnd->bd", w, h) / scale
            defects.append(np.abs(drift).sum(1) / (~excluded).sum(1))
            ess.append(1 / (w**2).sum(1) / w.shape[1])
        return self.evaluate(np.stack(phis, 1), np.stack(offsets, 1)) | {
            "defect": np.stack(defects, 1),
            "ess": np.stack(ess, 1),
        }

    def run_greeks(self, vega: bool):
        """Delta or delta-vega hedge."""
        phis, prev = [], 0.0
        for j in range(N_DAYS):
            tau, x = (N_DAYS - j) * DT, self.x[:, j]
            m = self.k / x[:, None]
            iv = interp_vol(self.true[self.days[:, j]], m, tau)
            delta, veg = bs_delta_vega(m, tau, iv, self.call)
            tgt_d = delta[:, 7:].reshape(len(x), -1, 2).sum(-1).ravel()
            tgt_v = veg[:, 7:].reshape(len(x), -1, 2).sum(-1).ravel()
            phi = np.zeros((len(tgt_d), 8))
            if vega:
                ratio = tgt_v / np.maximum(np.repeat(veg[:, 3], len(self.m0s)), 1e-12)
                ratio = np.where(np.abs(ratio) > 10, prev, ratio)
                phi[:, 3], prev = ratio, ratio
            phi[:, 7] = tgt_d - phi[:, 3] * np.repeat(delta[:, 3], len(self.m0s))
            phis.append(phi)
        return self.evaluate(np.stack(phis, 1), np.zeros((len(phi), N_DAYS)))

    def run_unhedged(self):
        b = len(self.starts) * len(self.m0s)
        return self.evaluate(np.zeros((b, N_DAYS, 8)), np.zeros((b, N_DAYS)))

    def evaluate(self, phi, a):
        """Daily residual, and cumulative error plus fees."""
        v, h, _ = self.split(self.market, self.x * S0)
        dv, dh = np.diff(v, axis=1), np.diff(h, axis=1)
        cost = np.concatenate([half_spread(h[..., :7]), np.zeros((*h.shape[:2], 1))], -1)[:, :-1]
        trade = np.abs(np.diff(phi, axis=1, prepend=0))
        fees = (cost * trade).sum(-1)
        gain = (phi * dh).sum(-1)
        return {
            "daily": dv - a - gain,
            "cumulative": np.cumsum(dv - gain + fees, 1),
        }
