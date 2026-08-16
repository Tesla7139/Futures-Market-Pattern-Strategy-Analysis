"""
Shared Matplotlib helpers.

Kept in one place so that every chart in the project uses the same visual
language and so that notebooks contain analysis rather than styling
boilerplate. Matplotlib only - no plotting libraries beyond the stated stack.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import pandas as pd

from . import config

# Colour-blind-safe qualitative palette (Okabe-Ito).
COLORS = {
    "benchmark": "#666666",
    "S1_Momentum_Breakout": "#0072B2",
    "S2_Mean_Reversion": "#D55E00",
    "S3_Regime_Aware": "#009E73",
    "S4_Volume_Rebound": "#CC79A7",
    "accent": "#E69F00",
    "neutral": "#56B4E9",
    "negative": "#D55E00",
    "positive": "#009E73",
}

IS_SHADE = "#EAF2F8"
OOS_SHADE = "#FDEEE3"


def apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.figsize": (11, 5),
            "figure.dpi": 110,
            "savefig.dpi": 150,
            "savefig.bbox": "tight",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.grid": True,
            "axes.axisbelow": True,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "grid.alpha": 0.25,
            "grid.linestyle": "-",
            "grid.linewidth": 0.6,
            "legend.frameon": False,
            "legend.fontsize": 9,
        }
    )


def color_for(name: str) -> str:
    return COLORS.get(name, COLORS["neutral"])


def pct_axis(ax, axis: str = "y", decimals: int = 0) -> None:
    fmt = mticker.PercentFormatter(xmax=1.0, decimals=decimals)
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


def mark_split(ax, split_date, label: bool = True) -> None:
    """Draw the in-sample / out-of-sample boundary on a time-axis chart."""
    ax.axvline(pd.Timestamp(split_date), color="black", lw=1.1, ls="--", alpha=0.8)
    if label:
        ax.annotate(
            "  out-of-sample →",
            xy=(pd.Timestamp(split_date), ax.get_ylim()[1]),
            xytext=(4, -12),
            textcoords="offset points",
            fontsize=8,
            color="black",
            va="top",
        )


def shade_periods(ax, split_date, start=None, end=None) -> None:
    """Tint the in-sample and out-of-sample regions of a time-axis chart."""
    split_date = pd.Timestamp(split_date)
    x0 = pd.Timestamp(start) if start is not None else ax.get_xlim()[0]
    x1 = pd.Timestamp(end) if end is not None else ax.get_xlim()[1]
    ax.axvspan(x0, split_date, color=IS_SHADE, zorder=0)
    ax.axvspan(split_date, x1, color=OOS_SHADE, zorder=0)


def save(fig, filename: str, caption: str = "") -> Path:
    """Save a figure into ``results/charts`` and return its path.

    The figure is deliberately NOT closed, so that the notebook cell that
    created it still renders it inline in the executed notebook.
    """
    path = config.CHARTS_DIR / filename
    if caption:
        fig.text(0.0, -0.03, caption, fontsize=8, color="#444444", ha="left", va="top")
    fig.savefig(path)
    return path


def footnote(ax, text: str) -> None:
    ax.annotate(
        text,
        xy=(0, -0.18),
        xycoords="axes fraction",
        fontsize=8,
        color="#444444",
        va="top",
    )
