"""Paired comparisons with whole episodes redrawn."""

import numpy as np
import pandas as pd

from .tables import BASE, FT

PAIRS = [
    (BASE, "Delta"),
    (BASE, "Delta-vega"),
    (BASE, "VolGAN"),
    (FT, BASE),
    ("Reweighted", BASE),
]
STATS = {
    "std": np.std,
    "var1": lambda x: -np.quantile(x, 0.01),
    "upper1": lambda x: np.quantile(x, 0.99),
}


def stack(errors, method):
    """Cumulative errors as (seed, episode, day and strike)."""
    block = errors[errors.method == method].sort_values(["seed", "episode", "day", "strike"])
    shape = block.seed.nunique(), block.episode.nunique(), -1
    return block.cumulative.to_numpy().reshape(shape)


def interval(a, b, stat, draws=2000, seed=0):
    """Difference in each repetition and 95% interval of its mean."""
    index = np.random.default_rng(seed).integers(0, a.shape[1], (draws, a.shape[1]))
    gap = [stat(x) - stat(y) for x, y in zip(a, b, strict=True)]
    boot = [np.mean([stat(x[i]) - stat(y[i]) for x, y in zip(a, b, strict=True)]) for i in index]
    return np.array(gap), np.quantile(boot, [0.025, 0.975])


def compare(folder):
    """Apply the reading rule of the protocol and save comparisons.csv."""
    runs = sorted(folder.glob("seed*"))
    errors = pd.concat(pd.read_csv(run / "errors.csv").assign(seed=k) for k, run in enumerate(runs))
    crisis = errors.loc[errors.stress, "episode"].unique()
    rows = []
    for period, block in [("all", errors), ("calm", errors[~errors.episode.isin(crisis)])]:
        for a, b in PAIRS:
            for name, stat in STATS.items():
                gap, (low, high) = interval(stack(block, a), stack(block, b), stat)
                shown = bool((gap < 0).all() and high < 0)
                rows.append(
                    [period, a, b, name, gap.mean(), gap.min(), gap.max(), low, high, shown]
                )
    columns = ["period", "method", "against", "stat", "mean", "min", "max", "low", "high", "shown"]
    table = pd.DataFrame(rows, columns=columns)
    table.to_csv(folder / "comparisons.csv", index=False, float_format="%.4f")
    return table
