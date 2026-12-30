"""LaTeX rows shared by the report and the slides."""

import numpy as np
import pandas as pd

BASE, FT = "AD-Seq-Vol", "AD-Seq-Vol-FT"


METHODS = ["Unhedged", "Delta", "Delta-vega", "VolGAN", BASE, FT, "Reweighted"]


STATS = ["mean", "median", "std", "var5", "var2.5", "var1"]


LEARNED = ["VolGAN", BASE, FT]


def write_tables(folder):
    """Average the repetitions and write the LaTeX rows."""
    runs = sorted(folder.glob("seed*"))
    tables = pd.concat(
        pd.read_csv(run / f"{name}.csv", dtype={"strike": str}).assign(table=name, run=run.name)
        for run in runs
        for name in ("table1", "table2", "daily")
    )
    keys = ["table", "period", "strike", "method"]
    groups = tables.groupby(keys)[STATS]
    mean, low, high = groups.mean(), groups.min(), groups.max()
    summary = pd.concat({"mean of runs": mean, "min": low, "max": high}, axis=1)
    summary.to_csv(folder / "summary.csv")
    commands = []

    def store(name, value):
        commands.append(r"\newcommand{" + "\\" + name + "}{" + value + "}")

    def rows(name, block, columns, spread=()):
        body = []
        for method in METHODS:
            cells = []
            for c in columns:
                cell = f"{mean.loc[(*block, method), c]:z.2f}"
                if c in spread and method not in METHODS[:3]:
                    ends = (f"{x.loc[(*block, method), c]:z.2f}" for x in (low, high))
                    cell += r" \,{\scriptsize[" + "--".join(ends) + "]}"
                cells.append(cell)
            body.append(" & ".join([method, *cells]) + r" \\")
        store(name, "\n" + "\n".join(body) + "\n")

    for period, suffix in [("all", "All"), ("without_stress", "Calm")]:
        rows("Pooled" + suffix, ("table1", period, "pooled"), STATS)
        rows("Lower" + suffix, ("table2", period, "0.9"), STATS)
        rows("Upper" + suffix, ("table2", period, "1.1"), STATS)
        rows("Daily" + suffix, ("daily", period, "pooled"), STATS)
        rows("Range" + suffix, ("table1", period, "pooled"), ["std", "var1"], ("std", "var1"))

    saved = [np.load(run / "surfaces.npz") for run in runs]
    for method, key in zip(["Training", *LEARNED], ["Train", "Gan", "Base", "Tuned"], strict=True):
        parts = np.stack([(data[method] > 1e-5).mean(0) for data in saved]).mean(0)
        for value, part in zip(parts, ["Calendar", "Spread", "Butterfly"], strict=True):
            store(key + part, f"{100 * value:.1f}")
        store(key + "Penalty", f"{np.mean([data[method].sum(1).mean() for data in saved]):.2g}")
        if method != "Training":
            inside = np.mean([data["cover_" + method].mean((0, 1)) for data in saved], axis=0)
            store(key + "CoverReturn", f"{100 * inside[0]:.0f}")
            store(key + "CoverVol", f"{100 * inside[1]:.0f}")
    errors = pd.concat(pd.read_csv(run / "errors.csv") for run in runs)
    for method, key in [(BASE, "Raw"), ("Reweighted", "Tilt")]:
        block = errors[errors.method == method]
        store(key + "Drift", f"{block.defect.mean():.3f}")
        store(key + "ESS", f"{block.ess.mean() * 100:.0f}")
    (folder / "tables.tex").write_text("\n".join(commands) + "\n", encoding="utf-8")
