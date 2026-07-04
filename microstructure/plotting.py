"""Matplotlib figures shared by the CLI, the comparator, and the notebook."""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np

from .analysis.metrics import (
    bands,
    discovery_paths,
    impact_paths,
    price_paths,
    spread_paths,
    value_paths,
)

if TYPE_CHECKING:
    from .comparison.comparator import ComparisonResult
    from .simulation.engine import SimulationResult

_MAX_SAMPLE_PATHS = 15


def style_axis(ax: plt.Axes, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)


def shade_regimes(ax: plt.Axes, regime_path: np.ndarray, labels: tuple[str, ...]) -> None:
    """Shade regime spells on a time axis (periods numbered from 1)."""
    changes = np.flatnonzero(np.diff(regime_path)) + 1
    starts = np.r_[0, changes]
    ends = np.r_[changes, len(regime_path)]
    colors = plt.cm.Pastel1.colors
    seen: set[int] = set()
    for start, end in zip(starts, ends):
        k = int(regime_path[start])
        ax.axvspan(
            start + 0.5,
            end + 0.5,
            color=colors[k % len(colors)],
            alpha=0.3,
            label=labels[k] if k not in seen else None,
        )
        seen.add(k)


def _plot_mean_band(
    ax: plt.Axes, t: np.ndarray, arr: np.ndarray, color: str, label: str
) -> None:
    mean, lo, hi = bands(arr)
    ax.plot(t, mean, color=color, lw=2, label=label)
    if arr.shape[0] > 1:
        ax.fill_between(t, lo, hi, color=color, alpha=0.15)


def plot_result(result: "SimulationResult", save_path: str | Path | None = None) -> plt.Figure:
    """2x2 dashboard: price, spread, unresolved information, price impact."""
    paths = result.paths
    t = np.arange(1, result.n_periods + 1)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    ax = axes[0, 0]
    prices = price_paths(paths)
    for row in prices[:_MAX_SAMPLE_PATHS]:
        ax.plot(t, row, color="tab:blue", lw=0.6, alpha=0.3)
    _plot_mean_band(ax, t, prices, "tab:blue", "mean price (5-95% band)")
    ax.plot(t, value_paths(paths).mean(axis=0), "k--", lw=1.2, label="fundamental value")
    if result.mode == "regime" and result.n_runs == 1:
        shade_regimes(ax, result.regime_paths[0], result.regime_labels)
    style_axis(ax, "Price path", "period", "price")
    ax.legend(fontsize=8)

    _plot_mean_band(axes[0, 1], t, spread_paths(paths), "tab:red", "spread")
    style_axis(axes[0, 1], "Bid-ask / effective spread", "period", "spread")
    axes[0, 1].legend(fontsize=8)

    _plot_mean_band(axes[1, 0], t, discovery_paths(paths), "tab:green", "unresolved information")
    style_axis(axes[1, 0], "Price discovery", "period", "unresolved information")
    axes[1, 0].legend(fontsize=8)

    _plot_mean_band(axes[1, 1], t, impact_paths(paths), "tab:purple", "price impact")
    style_axis(axes[1, 1], "Price impact", "period", "impact per period")
    axes[1, 1].legend(fontsize=8)

    fig.suptitle(f"{result.model_name}, {result.mode} mode", fontsize=13)
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_comparison(
    comparison: "ComparisonResult", save_path: str | Path | None = None
) -> plt.Figure:
    """Overlayed 2x2 dashboard for two models under identical settings."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    pairs = (
        (comparison.result_a, "tab:blue"),
        (comparison.result_b, "tab:orange"),
    )
    for result, color in pairs:
        t = np.arange(1, result.n_periods + 1)
        _plot_mean_band(axes[0, 0], t, price_paths(result.paths), color, result.model_name)
        _plot_mean_band(axes[0, 1], t, spread_paths(result.paths), color, result.model_name)
        _plot_mean_band(
            axes[1, 0], t, discovery_paths(result.paths), color, result.model_name
        )
        profits = result.paths.profits.sum(axis=1)
        if profits.size > 1:
            axes[1, 1].hist(
                profits, bins=30, color=color, alpha=0.5, label=result.model_name
            )
        else:
            axes[1, 1].bar(result.model_name, profits[0], color=color, alpha=0.7)

    style_axis(axes[0, 0], "Mean price path (5-95% band)", "period", "price")
    style_axis(axes[0, 1], "Spread", "period", "spread")
    style_axis(axes[1, 0], "Price discovery", "period", "unresolved information")
    style_axis(axes[1, 1], "Informed profit per run", "profit", "frequency")
    for ax in axes.flat:
        ax.legend(fontsize=8)
    fig.suptitle(f"Model comparison, {comparison.result_a.mode} mode", fontsize=13)
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig
