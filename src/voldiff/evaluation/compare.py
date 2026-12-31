"""Paired comparisons with whole episodes redrawn."""

import numpy as np
import pandas as pd

from .tables import BASE, FT

PAIRS = [(BASE, "Delta"), (BASE, "Delta-vega"), (BASE, "VolGAN"), (FT, BASE), ("Reweighted", BASE)]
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


def interval(a, b, stat, draws=2000):
    """Difference in each repetition and 95% interval of its mean. Lists of episodes per run."""

    def gap(index):
        pooled = [[np.concatenate([run[i] for i in index]) for run in side] for side in (a, b)]
        return [stat(x) - stat(y) for x, y in zip(*pooled, strict=True)]

    n = len(a[0])
    index = np.random.default_rng(0).integers(0, n, (draws, n))
    return np.array(gap(range(n))), np.quantile([np.mean(gap(i)) for i in index], [0.025, 0.975])


def judge(periods, pairs, split):
    """Reading rule of the protocols: smaller in every run and interval below zero."""
    rows = []
    for period, block in periods.items():
        for a, b in pairs:
            for name, stat in STATS.items():
                gap, (low, high) = interval(split(block, a), split(block, b), stat)
                shown = bool((gap < 0).all() and high < 0)
                rows.append(
                    [period, a, b, name, gap.mean(), gap.min(), gap.max(), low, high, shown]
                )
    columns = "period method against stat mean min max low high shown".split()
    return pd.DataFrame(rows, columns=columns)


def compare(folder):
    """Apply the reading rule of the protocol and save comparisons.csv."""
    runs = sorted(folder.glob("seed*"))
    errors = pd.concat(pd.read_csv(run / "errors.csv").assign(seed=k) for k, run in enumerate(runs))
    crisis = errors.loc[errors.stress, "episode"].unique()
    calm = errors[~errors.episode.isin(crisis)]
    table = judge({"all": errors, "calm": calm}, PAIRS, stack)
    table.to_csv(folder / "comparisons.csv", index=False, float_format="%.4f")
