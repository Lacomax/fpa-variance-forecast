"""Static charts for the report (PNG, light background)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

INK = "#191919"
INK_2 = "#666666"
GRID = "#e6e6e6"
FAVOURABLE = "#257de0"  # blue pole of the diverging pair
ADVERSE = "#dc3c3d"  # red pole
TOTAL = "#9c9c9c"
SERIES = ["#257de0", "#f47230", "#00b894"]  # categorical slots 1 to 3

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "text.color": INK,
    "axes.labelcolor": INK_2,
    "axes.edgecolor": GRID,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "xtick.color": INK_2,
    "ytick.color": INK_2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "figure.dpi": 110,
    "savefig.bbox": "tight",
})


def _eur_m(x: float, _pos=None) -> str:
    return f"{x / 1e6:,.2f}m"


def _signed_k(x: float) -> str:
    return f"{x / 1e3:+,.0f}k"


def waterfall(steps: list[tuple[str, float]], start: tuple[str, float], end: tuple[str, float],
              title: str, path: Path) -> Path:
    """Bridge from a plan total to an actual total through signed effects."""
    labels = [start[0], *[s[0] for s in steps], end[0]]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    running = start[1]
    ax.bar(0, start[1], color=TOTAL, width=0.62, edgecolor="white", linewidth=2)
    ax.text(0, start[1], f"{start[1] / 1e6:,.2f}m", ha="center", va="bottom", color=INK)
    for i, (_, value) in enumerate(steps, start=1):
        bottom = running if value >= 0 else running + value
        ax.bar(i, abs(value), bottom=bottom, width=0.62, edgecolor="white", linewidth=2,
               color=FAVOURABLE if value >= 0 else ADVERSE)
        ax.text(i, bottom + abs(value), _signed_k(value), ha="center", va="bottom", color=INK)
        ax.plot([i - 1 + 0.31, i - 0.31], [running, running], color=INK_2, linewidth=0.8)
        running += value
    n = len(labels) - 1
    ax.plot([n - 1 + 0.31, n - 0.31], [running, running], color=INK_2, linewidth=0.8)
    ax.bar(n, end[1], color=TOTAL, width=0.62, edgecolor="white", linewidth=2)
    ax.text(n, end[1], f"{end[1] / 1e6:,.2f}m", ha="center", va="bottom", color=INK)

    values = [start[1], end[1]] + list(np.cumsum([start[1]] + [s[1] for s in steps]))
    low, high = min(values), max(values)
    pad = (high - low) * 0.35 or high * 0.05
    ax.set_ylim(max(0, low - pad), high + pad * 0.6)
    ax.set_xticks(range(len(labels)), labels)
    ax.yaxis.set_major_formatter(FuncFormatter(_eur_m))
    ax.set_ylabel("EUR")
    ax.set_title(title)
    note = "Blue: favourable to plan. Red: adverse."
    if ax.get_ylim()[0] > 0:
        note += f" Axis starts at {ax.get_ylim()[0] / 1e6:,.2f}m to show the effects."
    ax.text(0, -0.2, note, transform=ax.transAxes,
            color=INK_2, fontsize=9)
    fig.savefig(path)
    plt.close(fig)
    return path


def monthly_trend(actual: pd.Series, plan: pd.Series, forecast: pd.Series, title: str,
                  path: Path) -> Path:
    """Monthly revenue: plan, actual and forecast on one axis."""
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(plan.index, plan.values, color=SERIES[0], linewidth=2, linestyle="--", label="Plan")
    ax.plot(actual.index, actual.values, color=SERIES[1], linewidth=2, marker="o", markersize=5,
            label="Actual")
    if len(forecast):
        joined = pd.concat([actual.iloc[-1:], forecast])
        ax.plot(joined.index, joined.values, color=SERIES[2], linewidth=2, linestyle=":",
                marker="o", markersize=5, label="Forecast")
    ax.yaxis.set_major_formatter(FuncFormatter(_eur_m))
    ax.set_ylabel("EUR")
    ax.set_xticks(plan.index, [d.strftime("%b") for d in plan.index])
    ax.set_title(title)
    ax.legend(frameon=False, loc="upper right", ncols=3)
    fig.savefig(path)
    plt.close(fig)
    return path


def variance_heatmap(table: pd.DataFrame, title: str, path: Path) -> Path:
    """Revenue variance in percent of plan by product (rows) and region (columns)."""
    cmap = LinearSegmentedColormap.from_list("div", [ADVERSE, "#efefef", FAVOURABLE])
    limit = max(0.01, float(np.nanmax(np.abs(table.values))))
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.imshow(table.values, cmap=cmap, vmin=-limit, vmax=limit, aspect="auto")
    ax.grid(False)
    ax.set_xticks(range(table.shape[1]), table.columns)
    ax.set_yticks(range(table.shape[0]), table.index)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for (r, c), v in np.ndenumerate(table.values):
        ax.text(c, r, f"{v:+.1%}", ha="center", va="center",
                color="white" if abs(v) > limit * 0.85 else INK)
    ax.set_xticks(np.arange(-0.5, table.shape[1]), minor=True)
    ax.set_yticks(np.arange(-0.5, table.shape[0]), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)
    ax.set_title(title)
    fig.savefig(path)
    plt.close(fig)
    return path
