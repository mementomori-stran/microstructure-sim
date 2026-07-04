"""Side-by-side comparison of two models under identical settings."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..analysis.metrics import METRIC_LABELS
from ..plotting import plot_comparison
from ..simulation.engine import Mode, Model, RegimeConfig, SimulationEngine, SimulationResult


def verdict(result_a: SimulationResult, result_b: SimulationResult) -> str:
    """One-sentence comparison verdict on liquidity and price discovery."""

    def rel_spread(r: SimulationResult) -> float:
        rel = r.metrics["spread_rel"].mean
        return rel if np.isfinite(rel) else r.metrics["spread_abs"].mean

    tighter = result_a if rel_spread(result_a) <= rel_spread(result_b) else result_b
    faster = (
        result_a
        if result_a.metrics["price_efficiency"].mean
        >= result_b.metrics["price_efficiency"].mean
        else result_b
    )
    if tighter is faster:
        return (
            f"Verdict: {tighter.model_name} dominates in this configuration, "
            f"offering both tighter spreads and faster price discovery."
        )
    return (
        f"Verdict: {tighter.model_name} offers tighter spreads while "
        f"{faster.model_name} achieves faster price discovery, the classic "
        f"liquidity/efficiency trade-off."
    )


@dataclass
class ComparisonResult:
    """Paired results plus a side-by-side metrics table and verdict."""

    result_a: SimulationResult
    result_b: SimulationResult
    table: pd.DataFrame
    verdict: str

    @property
    def interpretation(self) -> str:
        return (
            f"{self.result_a.interpretation}\n\n"
            f"{self.result_b.interpretation}\n\n{self.verdict}"
        )

    def plot(self, save_path: str | Path | None = None) -> plt.Figure:
        return plot_comparison(self, save_path=save_path)


@dataclass
class Comparator:
    """Runs two models with identical mode, horizon, and seed."""

    model_a: Model
    model_b: Model
    mode: Mode = "montecarlo"
    n_periods: int = 50
    n_runs: int = 500
    seed: int | None = None
    regime_config: RegimeConfig | None = None
    epsilon: float = 0.05

    def _engine(self, model: Model) -> SimulationEngine:
        return SimulationEngine(
            model=model,
            mode=self.mode,
            n_periods=self.n_periods,
            n_runs=self.n_runs,
            seed=self.seed,
            regime_config=self.regime_config,
            epsilon=self.epsilon,
        )

    def run(self) -> ComparisonResult:
        result_a = self._engine(self.model_a).run()
        result_b = self._engine(self.model_b).run()
        rows = {
            label: {
                result_a.model_name: str(result_a.metrics[key])
                if key in result_a.metrics
                else "-",
                result_b.model_name: str(result_b.metrics[key])
                if key in result_b.metrics
                else "-",
            }
            for key, label in METRIC_LABELS.items()
            if key in result_a.metrics or key in result_b.metrics
        }
        return ComparisonResult(
            result_a=result_a,
            result_b=result_b,
            table=pd.DataFrame.from_dict(rows, orient="index"),
            verdict=verdict(result_a, result_b),
        )
