"""Error table, statistics and scenario coverage."""

import numpy as np
import pandas as pd

from ..config import M0S, N_DAYS
from ..market.surface import N_GRID


def frame(name, result, starts, stressed):
    """One row per contract and day."""
    day = np.arange(N_DAYS)
    episode, strike, offset = np.meshgrid(np.arange(len(starts)), M0S, day, indexing="ij")
    episode, strike, offset = episode.ravel(), strike.ravel(), offset.ravel()
    df = pd.DataFrame(
        {
            "method": name,
            "episode": episode + 1,
            "strike": strike,
            "day": starts[episode] + offset + 1,
            "stress": stressed[episode],
        }
    )
    for key in ["daily", "cumulative", "defect", "ess"]:
        if key in result:
            df[key] = result[key].ravel()
    return df


def statistics(errors, column):
    """Moments and VaR per method, period and strike."""
    rows = []
    for name, group in errors.groupby("method", sort=False):
        for period in ["all", "without_stress"]:
            period_df = group if period == "all" else group[~group.stress]
            for strike in ["pooled", 0.9, 1.1]:
                sub = period_df if strike == "pooled" else period_df[period_df.strike == strike]
                x = sub[column].to_numpy()
                if not len(x) or not np.isfinite(x).all():
                    raise ValueError(f"Invalid backtest for {name}, {period}, {strike}")
                q = -np.quantile(x, [0.05, 0.025, 0.01])
                rows.append([name, period, strike, len(x), x.mean(), np.median(x), x.std(), *q])
    return pd.DataFrame(
        rows,
        columns=[
            "method",
            "period",
            "strike",
            "n",
            "mean",
            "median",
            "std",
            "var5",
            "var2.5",
            "var1",
        ],
    )


def coverage(ret, log_iv, data, today):
    """Share of outcomes inside the central 90% of scenarios: return, mean IV."""
    truth, inside = data[today + 1], []
    for draws, real in [(ret[..., None], truth[:, -1:]), (log_iv, truth[:, :N_GRID])]:
        low, high = np.quantile(draws, [0.05, 0.95], axis=1)
        inside.append(((low <= real) & (real <= high)).mean(1))
    return np.stack(inside, 1)
