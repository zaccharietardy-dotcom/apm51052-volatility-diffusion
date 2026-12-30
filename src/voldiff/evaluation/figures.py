"""Figures 1 to 6."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..config import M0S
from ..market.arbitrage import call_surface
from ..market.surface import M_GRID, N_GRID, TAU_GRID
from .compare import compare
from .tables import BASE, FT, write_tables

COLORS = {
    "Delta": "#687581",
    "Delta-vega": "#d58a13",
    "VolGAN": "#994385",
    BASE: "#16629e",
    FT: "#008476",
    "Training": "#55595d",
}
HEDGES = ["Delta", "Delta-vega", "VolGAN", BASE, FT]
CRISIS = "#f4ddce"
STYLE = {
    "font.size": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titleweight": "bold",
    "figure.dpi": 125,
    "pdf.fonttype": 42,
}


def shade(ax, crisis, **kw):
    ax.axvspan(crisis.min() - 0.5, crisis.max() + 0.5, color=CRISIS, **kw)


def draw_market(data, crisis):
    """Input smiles and the test path."""
    path = np.exp(data["path"][:, :N_GRID]).reshape(-1, len(TAU_GRID), len(M_GRID))
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.2), width_ratios=[1, 1.65])
    for j, label in [(0, "One day"), (3, "One month"), (-1, "One year")]:
        left.plot(M_GRID, 100 * path[20, j], marker=".", label=label)
    left.set(
        title="Observed smiles on test day 20",
        xlabel="Strike / spot",
        ylabel="Implied volatility (%)",
    )
    left.legend(frameon=False, fontsize=8)
    shade(right, crisis, label="Crisis episodes")
    right.plot(100 * path[:, 3, 5], c=COLORS[BASE], lw=1.1)
    right.set(title="One month at the money", xlabel="Test day", ylabel="Implied volatility (%)")
    right.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    return fig


def draw_trajectory(data):
    """Three recursive days."""
    fig, axes = plt.subplots(3, 3, figsize=(10, 7.8), subplot_kw={"projection": "3d"})
    m, tau = np.meshgrid(M_GRID, TAU_GRID * 252)
    for j, state in enumerate(data["trajectory"]):
        iv = state[:N_GRID]
        ret = state[N_GRID:].reshape(m.shape)
        for k, (z, title) in enumerate(
            [
                (np.exp(iv).reshape(m.shape) * 100, "Implied volatility (%)"),
                (call_surface(iv)[0], "Call price / spot"),
                (100 * ret, "Log return (%)"),
            ]
        ):
            ax = axes[j, k]
            ax.plot_surface(m, tau, z, cmap="viridis", linewidth=0.25, edgecolor="white")
            ax.view_init(elev=27, azim=-48)
            ax.tick_params(labelsize=7, pad=0)
            ax.set_xlabel("K/S", labelpad=-4)
            ax.set_ylabel("Days", labelpad=-3)
            if j == 0:
                ax.set_title(title, fontsize=11)
            if k == 0:
                ax.text2D(-0.15, 0.5, f"Day {j + 1}", transform=ax.transAxes, weight="bold")
    fig.subplots_adjust(left=0.05, right=0.97, top=0.95, bottom=0.03, hspace=0.08, wspace=0.14)
    return fig


def draw_arbitrage(data):
    """Frequency of static violations above each threshold."""
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.3), sharey=True)
    for j, ax in enumerate(axes):
        names = ["Training", "VolGAN", BASE, FT]
        xmax = max(0.01, max(data[name][:, j].max() for name in names))
        x = np.geomspace(1e-8, xmax, 400)
        for name in names:
            values = np.sort(data[name][:, j])
            ax.semilogx(
                x,
                100 * (1 - values.searchsorted(x, side="right") / len(values)),
                label=name,
                c=COLORS[name],
                lw=1.6,
            )
        ax.set_title(["Calendar", "Call spread", "Butterfly"][j])
        ax.set_xlabel("Violation threshold")
        ax.grid(axis="y", alpha=0.2)
    axes[0].set_ylabel("Surfaces above threshold (%)")
    axes[0].set(yscale="log", ylim=(0.01, 100))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    return fig


def draw_histogram(panel):
    """Distribution of tracking errors."""
    fig, ax = plt.subplots(figsize=(9, 3.6))
    edges = np.linspace(panel[HEDGES].min().min(), panel[HEDGES].max().max(), 161)
    for name in HEDGES:
        ax.hist(panel[name], bins=edges, histtype="step", color=COLORS[name], label=name, lw=1.5)
    ax.set_yscale("log")
    ax.set(xlabel="Tracking error (index points)", ylabel="Observations per bin")
    ax.legend(frameon=False)
    return fig


def draw_errors(panel, crisis):
    """Tracking error over time by strike."""
    fig, axes = plt.subplots(3, 2, figsize=(10, 6.6), sharex=True)
    for strike, ax in zip(M0S, axes.flat, strict=True):
        shade(ax, crisis)
        z = panel.xs(strike, level="strike")
        for name in HEDGES:
            ax.plot(z.index, z[name], c=COLORS[name], lw=0.72, label=name, alpha=0.9)
        ax.set_title(f"K / initial spot = {strike:g}", size=10)
        ax.grid(axis="y", alpha=0.2)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=5, frameon=False)
    fig.supylabel("Tracking error (points)", fontsize=10)
    fig.supxlabel("Test day  ·  Shading marks the crisis episodes", y=0.064, fontsize=10)
    fig.tight_layout(rect=(0.01, 0.087, 1, 1))
    return fig


def draw_pairs(panel):
    """Diffusion errors against each benchmark."""
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.85))
    for name, ax in zip(HEDGES[:3], axes, strict=True):
        for k, strike in enumerate(M0S):
            z = panel.xs(strike, level="strike")
            ax.scatter(
                z[name],
                z[BASE],
                s=6,
                alpha=0.55,
                lw=0,
                c=[plt.cm.viridis(0.06 + k * 0.17)],
                label=f"{strike:g}",
                rasterized=True,
            )
        lo, hi = panel[[name, BASE]].to_numpy().min(), panel[[name, BASE]].to_numpy().max()
        ax.plot([lo, hi], [lo, hi], "--", lw=0.9, c="#333333")
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel(name + " error")
    axes[0].set_ylabel(BASE + " error")
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower center",
        ncol=6,
        title="Strike / initial spot",
        markerscale=2.5,
        frameon=False,
    )
    fig.tight_layout(rect=(0, 0.15, 1, 1))
    return fig


def draw(folder):
    """Rebuild the tables and figures from saved results. Repetition 0 is drawn."""
    write_tables(folder)
    compare(folder)
    errors = pd.read_csv(folder / "seed0" / "errors.csv")
    data = np.load(folder / "seed0" / "surfaces.npz")
    crisis = errors.loc[errors.stress, "day"]
    panel = errors.pivot(index=["day", "strike"], columns="method", values="cumulative")
    plt.rcParams.update(STYLE)
    figures = {
        "market": draw_market(data, crisis),
        "fig2": draw_trajectory(data),
        "fig3": draw_arbitrage(data),
        "fig4": draw_histogram(panel),
        "fig5": draw_errors(panel, crisis),
        "fig6": draw_pairs(panel),
    }
    (folder / "figures").mkdir(exist_ok=True)
    for name, fig in figures.items():
        fig.savefig(folder / "figures" / f"{name}.pdf", bbox_inches="tight", pad_inches=0.08)
        plt.close(fig)
