"""Metrics and plots.

- `regression_metrics`: MAE (main metric), RMSE and R².
- A shared plot style so every figure looks the same, saved at dpi=150 into figures/.
- Evaluation plots used in step 8.
"""
from __future__ import annotations

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from retail.config import FIG_DPI, FIGURES

# Colors: a colorblind-checked categorical palette (fixed order), plus neutral inks.
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = [BLUE, ORANGE, AQUA, YELLOW, "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]


def set_style():
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white",
        "axes.edgecolor": INK_2, "axes.labelcolor": INK, "axes.titlecolor": INK,
        "axes.titlesize": 12, "axes.titleweight": "bold", "axes.labelsize": 10,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "xtick.color": INK_2, "ytick.color": INK_2, "legend.frameon": False,
        "font.size": 10, "axes.prop_cycle": matplotlib.cycler(color=SERIES),
    })


def savefig(fig, name: str):
    """Save into figures/ at dpi=150 and return the path."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    path = FIGURES / name
    fig.savefig(path, dpi=FIG_DPI, bbox_inches="tight")
    return path


def regression_metrics(y_true, y_pred) -> dict:
    """MAE (£), RMSE (£) and R² — rounded for reporting."""
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


# ---------------------------------------------------------------- step 8 plots
def plot_pred_vs_actual(y_true, y_pred, title, name):
    set_style()
    fig, ax = plt.subplots(figsize=(6.5, 6))
    ax.scatter(y_true, y_pred, s=14, alpha=0.5, color=BLUE, edgecolor="white", linewidth=0.3,
               label="Customer")
    hi = max(np.max(y_true), np.max(y_pred))
    ax.plot([0, hi], [0, hi], color=ORANGE, lw=2, label="Perfect prediction (y = x)")
    ax.set_xscale("symlog", linthresh=10)
    ax.set_yscale("symlog", linthresh=10)
    ax.set_xlabel("Actual spend in next 90 days (£, symlog scale)")
    ax.set_ylabel("Predicted spend in next 90 days (£, symlog scale)")
    ax.set_title(title)
    ax.legend(loc="upper left")
    return fig, savefig(fig, name)


def plot_residuals_vs_pred(y_true, y_pred, title, name):
    set_style()
    resid = np.asarray(y_true) - np.asarray(y_pred)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.scatter(y_pred, resid, s=14, alpha=0.5, color=BLUE, edgecolor="white", linewidth=0.3)
    ax.axhline(0, color=ORANGE, lw=2, label="No error")
    ax.set_xscale("symlog", linthresh=10)
    ax.set_yscale("symlog", linthresh=10)
    ax.set_xlabel("Predicted spend (£, symlog scale)")
    ax.set_ylabel("Residual = actual − predicted (£, symlog)")
    ax.set_title(title)
    ax.legend(loc="upper left")
    return fig, savefig(fig, name)


def plot_residual_hist(y_true, y_pred, title, name):
    set_style()
    resid = np.asarray(y_true) - np.asarray(y_pred)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    lim = np.percentile(np.abs(resid), 98)
    ax.hist(np.clip(resid, -lim, lim), bins=60, color=BLUE, edgecolor="white", linewidth=0.5)
    ax.axvline(0, color=ORANGE, lw=2, label="No error")
    ax.set_xlabel(f"Residual = actual − predicted (£, clipped at ±£{lim:,.0f} = 98th pct)")
    ax.set_ylabel("Number of customers")
    ax.set_title(title)
    ax.legend()
    return fig, savefig(fig, name)


def plot_score_bars(table, metric, title, name, xlabel):
    """Horizontal bars: one row per model, one bar per split (train / CV / test)."""
    set_style()
    splits = [c for c in ("train", "cv", "test") if c in table.columns]
    models = list(table.index)
    y = np.arange(len(models))
    h = 0.8 / len(splits)
    fig, ax = plt.subplots(figsize=(8, 0.6 * len(models) + 1.5))
    for i, s in enumerate(splits):
        ax.barh(y + (i - (len(splits) - 1) / 2) * h, table[s], height=h * 0.9,
                color=SERIES[i], label=s.upper() if s == "cv" else s.capitalize())
    ax.set_yticks(y, models)
    ax.invert_yaxis()
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right")
    return fig, savefig(fig, name)
