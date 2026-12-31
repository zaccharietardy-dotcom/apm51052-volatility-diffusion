"""Tables, intervals, arbitrage frequencies and figure of the real-data study.

Usage: compare_real.py <folder of runs> <output folder>
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from voldiff.market.arbitrage import penalties

STATS = {
    "std": np.std,
    "var5": lambda x: -np.quantile(x, 0.05),
    "var1": lambda x: -np.quantile(x, 0.01),
    "upper1": lambda x: np.quantile(x, 0.99),
}
CLASSICAL, LEARNED = ["unhedged", "delta", "delta_vega"], ["volgan", "base", "ft"]
PAIRS = [
    ("base", "delta"),
    ("base", "delta_vega"),
    ("base", "volgan"),
    ("ft", "base"),
    ("volgan", "delta_vega"),
]
PAPER = {
    "all": {"delta": 41.09, "delta_vega": 15.53, "volgan": 12.10, "base": 10.55, "ft": 12.01},
    "calm": {"delta": 17.41, "delta_vega": 8.20, "base": 8.33, "ft": 8.55},
}
NAMES = {
    "delta": "Delta",
    "delta_vega": "Delta-vega",
    "volgan": "VolGAN",
    "base": "AD-Seq-Vol",
    "ft": "AD-Seq-\nVol-FT",
}


def errors(folder):
    """One row per repetition, window, day and strike, one column per method."""
    parts = []
    for k in range(3):
        runs = {m: pd.read_csv(folder / f"{k}/{m}_raw.csv") for m in LEARNED}
        table = runs["base"][["window_start", "m0", *CLASSICAL]].copy()
        for m, run in runs.items():
            if not np.allclose(run[["m0", *CLASSICAL]], table[["m0", *CLASSICAL]]):
                raise ValueError(f"Repetition {k}: {m} was tested on other data")
            table[m] = run.diffusion
        parts.append(table.assign(seed=k))
    table = pd.concat(parts, ignore_index=True)
    return table.assign(covid=table.window_start.between("2020-02-13", "2020-07-21"))


def interval(table, a, b, stat, draws=2000):
    """Gap in each repetition and 95% interval of its mean, whole windows redrawn."""
    blocks = [
        [g[[a, b]].to_numpy() for _, g in run.groupby("window_start")]
        for _, run in table.groupby("seed")
    ]

    def gap(index):
        pooled = [np.concatenate([run[i] for i in index]) for run in blocks]
        return [stat(x[:, 0]) - stat(x[:, 1]) for x in pooled]

    n = len(blocks[0])
    index = np.random.default_rng(0).integers(0, n, (draws, n))
    return np.array(gap(range(n))), np.quantile([np.mean(gap(i)) for i in index], [0.025, 0.975])


def frequencies(folder):
    """Percentage of surfaces with a violation above 1e-5."""

    def share(log_iv):
        return [100 * (v > 1e-5).mean() for v in penalties(log_iv).values()]

    train = np.load("data/surf_train/surface_tensor.npz")["log_iv"].transpose(0, 2, 1)
    rows = [["train", 0, *share(train.reshape(-1, 99))]]
    for k in range(3):
        for m in LEARNED:
            rows.append([m, k, *share(np.load(folder / f"{k}/{m}.npz")["log_iv"].reshape(-1, 99))])
    return pd.DataFrame(rows, columns=["surfaces", "seed", "calendar", "spread", "butterfly"])


def draw(table, path):
    """SD of the hedging error beside Table 1 of the paper."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.3), constrained_layout=True)
    value = table[table.stat == "std"].set_index(["period", "method"])
    for ax, period, title in zip(axes, PAPER, ["All months", "Without COVID"], strict=True):
        for i, m in enumerate(NAMES):
            if m in PAPER[period]:
                x = PAPER[period][m]
                bar = ax.bar(i - 0.2, x, 0.36, color="#B8C4CC", label="Han et al." * (i == 0))
                ax.bar_label(bar, fmt="%.1f", fontsize=8, padding=2)
            r = value.loc[(period, m)]
            ends = [[r["mean"] - r["min"]], [r["max"] - r["mean"]]]
            ours = "This study" * (i == 0)
            bar = ax.bar(i + 0.2, r["mean"], 0.36, color="#003E5C", label=ours)
            ax.errorbar(i + 0.2, r["mean"], ends, color="#D52B1E", capsize=3)
            gap = 2 + 72 * ends[1][0] * 2.6 / PAPER[period]["delta"]
            ax.bar_label(bar, fmt="%.1f", fontsize=8, padding=gap, weight="bold")
        ax.set_xticks(range(5), NAMES.values(), fontsize=8)
        ax.set_title(title, loc="left", fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("SD of cumulative error (points)")
    axes[0].legend(frameon=False)
    fig.savefig(path)


def commands(table, gaps, arbitrage):
    """LaTeX commands with every number quoted in the report."""

    def name(*words):
        return "Real" + "".join(w.title() for x in words for w in x.replace("_", " ").split())

    lines = []
    digits = str.maketrans({"1": "One", "5": "Five"})
    for r in table.itertuples():
        text = f"{r.mean:.2f}"
        if r.method in LEARNED:
            text += rf" {{\scriptsize[{r.min:.2f}--{r.max:.2f}]}}"
        lines.append((name(r.method, r.period, r.stat).translate(digits), text))
    for r in gaps.itertuples():
        text = rf"${r.mean:.2f}$ & $[{r.low:.2f},\,{r.high:.2f}]$ & "
        key = "Gap" + name(r.method, r.against, r.period, r.stat).translate(digits)
        lines.append((key, text + ("better" if r.shown else "not shown")))
    for m, part in arbitrage.groupby("surfaces"):
        for c in ("calendar", "spread", "butterfly"):
            lines.append((name(m, c), f"{part[c].mean():.2f}"))
    return "".join(rf"\newcommand{{\{k}}}{{{v}}}" + "\n" for k, v in lines)


def main(folder, out):
    """Apply the reading rules of docs/PROTOCOL_REAL.md."""
    everything = errors(folder)
    rows, gaps = [], []
    for period, block in (("all", everything), ("calm", everything[~everything.covid])):
        for m in CLASSICAL + LEARNED:
            for s, stat in STATS.items():
                v = [stat(run[m].to_numpy()) for _, run in block.groupby("seed")]
                rows.append([period, m, s, np.mean(v), min(v), max(v)])
        for a, b in PAIRS:
            for s in ("std", "var1", "upper1"):
                g, (low, high) = interval(block, a, b, STATS[s])
                shown = bool((g < 0).all() and high < 0)
                gaps.append([period, a, b, s, g.mean(), g.min(), g.max(), low, high, shown])
    table = pd.DataFrame(rows, columns=["period", "method", "stat", "mean", "min", "max"])
    columns = ["period", "method", "against", "stat", "mean", "min", "max", "low", "high", "shown"]
    gaps, arbitrage = pd.DataFrame(gaps, columns=columns), frequencies(folder)
    out.mkdir(parents=True, exist_ok=True)
    for file, t in (("table", table), ("comparisons", gaps), ("arbitrage", arbitrage)):
        t.to_csv(out / f"{file}.csv", index=False, float_format="%.4f")
    (out / "tables.tex").write_text(commands(table, gaps, arbitrage), encoding="utf-8")
    draw(table, out / "real.pdf")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
