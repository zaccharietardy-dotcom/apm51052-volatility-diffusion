"""Fit the synthetic market to public S&P 500 and VIX series."""

import io
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

from ..config import FULL, TEST_EVENT, TRAIN_EVENT
from .arbitrage import penalties
from .bates import BatesParams, simulate_step, variance_at, vix
from .quotes import market, quote_chain, smooth

INDEX = "https://query1.finance.yahoo.com/v8/finance/chart/%5EGSPC?period1=946684800&period2=1677715200&interval=1d"


VIX = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=VIXCLS"


FREE = ("kappa", "theta", "xi", "rho", "lam", "mu_j", "sigma_j", "mu_v")


LOW = np.array([1.5, 0.01, 0.2, -0.95, 0.5, -0.05, 0.01, 0.05])


HIGH = np.array([5.0, 0.03, 0.5, -0.7, 6.0, 0.0, 0.04, 0.3])


FITTED = {
    "volatility": 0.02,
    "log kurtosis": 0.4,
    "VIX median": 2,
    "VIX 5%": 1.5,
    "VIX 95%": 4,
    "VIX 99%": 8,
    "log VIX autocorrelation, 21 days": 0.1,
    "log VIX autocorrelation, 126 days": 0.12,
    "correlation of return and log VIX change": 0.08,
}


EXIT = "days for the VIX to fall from its peak to 40"


def download():
    """S&P 500 returns and VIX closes."""

    def get(url):
        return urlopen(Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=60).read()

    chart = json.loads(get(INDEX))["chart"]["result"][0]
    dates = pd.to_datetime(chart["timestamp"], unit="s").normalize()
    close = pd.Series(chart["indicators"]["quote"][0]["close"], dates).dropna()
    level = pd.read_csv(io.BytesIO(get(VIX)), index_col=0, parse_dates=[0]).iloc[:, 0]
    level = pd.to_numeric(level, errors="coerce")
    return pd.DataFrame({"ret": np.log(close).diff(), "vix": level}).dropna()


def describe(ret, level):
    """Summary statistics of returns and VIX."""
    x = np.log(level)
    centred = ret - ret.mean()
    fitted = [
        ret.std() * 252**0.5,
        np.log((centred**4).mean() / ret.var() ** 2),
        *np.quantile(level, [0.5, 0.05, 0.95, 0.99]),
        np.corrcoef(x[21:], x[:-21])[0, 1],
        np.corrcoef(x[126:], x[:-126])[0, 1],
        np.corrcoef(ret[1:], np.diff(x))[0, 1],
    ]
    extra = {"worst day": ret.min(), "days beyond 5%": (abs(ret) > 0.05).sum()}
    extra |= {"VIX maximum": level.max(), "days with VIX above 40": (level > 40).sum()}
    return dict(zip(FITTED, fitted, strict=True)) | extra


def exit_days(real):
    """Mean sessions from the 2008 and 2020 VIX peaks to the first close under 40."""
    peaks = [("2008-11-20", "2009-11-20"), ("2020-03-16", "2021-03-16")]
    return np.mean([np.argmax(real.vix.loc[a:b].to_numpy() < 40) for a, b in peaks])


def model_exit_days(p):
    """The same delay along the mean variance path."""
    level, out = p.theta + p.lam_c * p.mu_v / p.kappa, []
    for _, _, peak in (TRAIN_EVENT, TEST_EVENT):
        gap = (variance_at(peak, p) - level) / (variance_at(40, p) - level)
        out.append(252 * np.log(gap) / p.kappa)
    return np.mean(out)


def simulated(p, n=5800, paths=24):
    """Median statistics over independent paths."""
    rng, v = np.random.default_rng(1), np.full(paths, p.theta)
    ret, level = np.empty((2, n, paths))
    for t in range(-500, n):
        r, v = simulate_step(v, rng, p, substeps=2)
        if t >= 0:
            ret[t], level[t] = r, vix(v, p)
    return pd.DataFrame([describe(ret[:, i], level[:, i]) for i in range(paths)]).median()


def misfit(args):
    x, target = args
    p = BatesParams(**dict(zip(FREE, map(float, x), strict=True)))
    gaps = (simulated(p)[list(FITTED)] - target[list(FITTED)]) / pd.Series(FITTED)
    return float((gaps**2).sum() + ((model_exit_days(p) - target[EXIT]) / 15) ** 2)


def search(target):
    """Random search, then two rounds around the best points."""
    rng = np.random.default_rng(1)

    def draw(n, centres=None, width=0.0):
        """Rebuild the figures and tables from saved results."""
        out = []
        while len(out) < n:
            if centres is None:
                x = rng.uniform(LOW, HIGH)
            else:
                x = centres[len(out) % len(centres)] * (1 + width * rng.standard_normal(len(FREE)))
                x[3] = max(x[3], -0.95)
            if 2 * x[0] * x[1] > 1.02 * x[2] ** 2:
                out.append(x)
        return out

    with ProcessPoolExecutor() as pool:

        def scored(points):
            return list(zip(pool.map(misfit, [(x, target) for x in points]), points, strict=True))

        best = scored(draw(420))
        for width in (0.15, 0.08):
            best = sorted(best, key=lambda s: s[0])[:4]
            best += scored(draw(210, [x for _, x in best], width))
        return min(best, key=lambda s: s[0])


def quotes():
    """Quote count and noise against Figure 3 and daily VIX moves."""
    target = np.array([0.165, 0.231, 0.256])
    _, true, _ = market(*FULL.train_market, variance=True)
    pairs = np.arange(0, 4599, 9)
    pairs = np.stack([pairs, pairs + 1], 1).ravel()
    for count, noise in itertools.product((50, 100, 150, 200, 300), (0.02, 0.05, 0.1, 0.15)):
        rng = np.random.default_rng(2)
        blocks = np.array_split(true[pairs], 8)
        x = np.log(np.concatenate([smooth(*quote_chain(b, rng, count, noise)) for b in blocks]))
        found = penalties(x)
        share = np.array([(found[k] > 1e-5).mean() for k in ("l1", "l2", "l3")])
        move = np.std(x[1::2, 38] - x[::2, 38])
        gap = (np.log(np.maximum(share, 1e-3) / target) ** 2).sum() + ((move - 0.071) / 0.01) ** 2
        print(count, noise, share.round(3), f"move {move:.3f} misfit {gap:.2f}")


def calibrate():
    real = download()
    train, test = real.loc["2000-01-03":"2018-06-16"], real.loc["2018-07-01":"2023-02-28"]
    whole = describe(*real.loc["2000-01-03":"2023-02-28"].to_numpy().T)
    whole[EXIT] = exit_days(real)
    target = pd.Series(whole)
    score, x = search(target)
    print(f"misfit {score:.2f}", dict(zip(FREE, x.round(4).tolist(), strict=True)))
    p = BatesParams()
    rounded = misfit(([getattr(p, k) for k in FREE], target))
    print(f"misfit of the rounded values in bates.py {rounded:.2f}")
    table = {"S&P 500, 2000-2023": whole, "Model, median path": simulated(p)}
    table["Model, median path"][EXIT] = model_exit_days(p)
    for name, part, args in [
        ("training", train, FULL.train_market),
        ("test", test, FULL.test_market),
    ]:
        data, _, v = market(*args, variance=True)
        table[f"S&P 500, {name}"] = describe(*part.to_numpy().T)
        table[f"Simulated, {name}"] = describe(data[:, -1].astype(float), vix(v, p))
    out = pd.DataFrame(table).round(3).reindex(table["S&P 500, 2000-2023"].keys())
    Path("results").mkdir(exist_ok=True)
    out.to_csv("results/calibration.csv")
    print(out.to_string())
    quotes()
