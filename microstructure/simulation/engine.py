"""Simulation runner: single, multi-period, Monte Carlo, and regime-switching modes."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Union

import numpy as np
import pandas as pd

from ..analysis.interpreter import interpret
from ..analysis.metrics import METRIC_LABELS, compute_metrics
from ..models.glosten_milgrom import GlostenMilgromModel, GMPaths
from ..models.kyle import KyleModel, KylePaths
from ..utils import (
    MetricValue,
    make_rng,
    validate_positive,
    validate_probability,
    validate_transition_matrix,
)

Mode = Literal["single", "multi", "montecarlo", "regime"]
Model = Union[KyleModel, GlostenMilgromModel]

_MODES: tuple[str, ...] = ("single", "multi", "montecarlo", "regime")


@dataclass(frozen=True)
class Regime:
    """One state of the Markov regime chain."""

    label: str
    sigma_u_scale: float = 1.0
    innovation_scale: float = 0.0
    informed_fraction: float = 0.3

    def __post_init__(self) -> None:
        validate_positive("sigma_u_scale", self.sigma_u_scale)
        if not np.isfinite(self.innovation_scale) or self.innovation_scale < 0:
            raise ValueError(
                f"innovation_scale must be non-negative, got {self.innovation_scale!r}"
            )
        validate_probability("informed_fraction", self.informed_fraction)


@dataclass(frozen=True)
class RegimeConfig:
    """A set of regimes and the Markov transition matrix Pi between them."""

    regimes: tuple[Regime, ...]
    transition: np.ndarray

    def __post_init__(self) -> None:
        if len(self.regimes) < 2:
            raise ValueError("at least 2 regimes are required")
        matrix = validate_transition_matrix(self.transition)
        if matrix.shape[0] != len(self.regimes):
            raise ValueError(
                f"transition matrix is {matrix.shape[0]}x{matrix.shape[0]} but "
                f"{len(self.regimes)} regimes were given"
            )
        object.__setattr__(self, "transition", matrix)

    @classmethod
    def default(cls, n_regimes: int, persistence: float = 0.9) -> "RegimeConfig":
        """Regimes spanning calm to stressed with a persistent Markov chain."""
        if n_regimes < 2:
            raise ValueError(f"n_regimes must be >= 2, got {n_regimes!r}")
        validate_probability("persistence", persistence)
        scales = np.linspace(0.6, 1.8, n_regimes)
        innovations = np.linspace(0.0, 0.25, n_regimes)
        fractions = np.linspace(0.15, 0.6, n_regimes)
        regimes = tuple(
            Regime(
                label=f"R{i + 1} (noise x{s:.2f}, informed {f:.0%})",
                sigma_u_scale=float(s),
                innovation_scale=float(iv),
                informed_fraction=float(f),
            )
            for i, (s, iv, f) in enumerate(zip(scales, innovations, fractions))
        )
        off_diag = (1.0 - persistence) / (n_regimes - 1)
        transition = np.full((n_regimes, n_regimes), off_diag)
        np.fill_diagonal(transition, persistence)
        return cls(regimes=regimes, transition=transition)

    def sample_paths(
        self, rng: np.random.Generator, n_runs: int, n_periods: int
    ) -> np.ndarray:
        """(n_runs, n_periods) integer regime indices from the Markov chain."""
        cumulative = self.transition.cumsum(axis=1)
        states = np.empty((n_runs, n_periods), dtype=int)
        current = rng.integers(0, len(self.regimes), size=n_runs)
        for t in range(n_periods):
            states[:, t] = current
            current = (rng.random((n_runs, 1)) > cumulative[current]).sum(axis=1)
        return states


@dataclass
class SimulationResult:
    """Everything produced by one engine run."""

    model_name: str
    mode: Mode
    n_runs: int
    n_periods: int
    seed: int | None
    epsilon: float
    paths: KylePaths | GMPaths
    metrics: dict[str, MetricValue]
    interpretation: str = ""
    regime_paths: np.ndarray | None = None
    regime_labels: tuple[str, ...] | None = None

    def metrics_frame(self) -> pd.DataFrame:
        """Metrics as a tidy DataFrame (mean, std, 95% CI bounds)."""
        rows = {
            METRIC_LABELS[key]: {
                "mean": mv.mean,
                "std": mv.std,
                "ci_low": mv.ci_low,
                "ci_high": mv.ci_high,
            }
            for key, mv in self.metrics.items()
        }
        return pd.DataFrame.from_dict(rows, orient="index")


@dataclass
class SimulationEngine:
    """Runs a model in single, multi, montecarlo, or regime mode."""

    model: Model
    mode: Mode = "single"
    n_periods: int = 1
    n_runs: int = 1
    seed: int | None = None
    regime_config: RegimeConfig | None = None
    epsilon: float = 0.05

    def __post_init__(self) -> None:
        if self.mode not in _MODES:
            raise ValueError(f"mode must be one of {_MODES}, got {self.mode!r}")
        if not isinstance(self.model, (KyleModel, GlostenMilgromModel)):
            raise TypeError(f"unsupported model type: {type(self.model).__name__}")
        validate_positive("epsilon", self.epsilon)
        if int(self.n_periods) < 1 or int(self.n_runs) < 1:
            raise ValueError("n_periods and n_runs must be positive integers")
        self.n_periods = int(self.n_periods)
        self.n_runs = int(self.n_runs)
        if self.mode == "single":
            self.n_runs, self.n_periods = 1, 1
            if self.seed is None:
                self.seed = 0
        elif self.mode == "multi":
            self.n_runs = 1
        elif self.mode == "montecarlo" and self.n_runs < 2:
            raise ValueError("montecarlo mode requires n_runs >= 2")
        if self.mode == "regime" and self.regime_config is None:
            self.regime_config = RegimeConfig.default(2)

    def run(self) -> SimulationResult:
        rng = make_rng(self.seed)
        regime_paths: np.ndarray | None = None
        regime_labels: tuple[str, ...] | None = None
        kwargs: dict[str, np.ndarray] = {}

        if self.mode == "regime":
            cfg = self.regime_config
            regime_paths = cfg.sample_paths(rng, self.n_runs, self.n_periods)
            regime_labels = tuple(r.label for r in cfg.regimes)
            if isinstance(self.model, KyleModel):
                scales = np.array([r.sigma_u_scale for r in cfg.regimes])
                innovations = np.array([r.innovation_scale for r in cfg.regimes])
                kwargs = {
                    "sigma_u_path": self.model.sigma_u * scales[regime_paths],
                    "innovation_std_path": self.model.sigma_v * innovations[regime_paths],
                }
            else:
                fractions = np.array([r.informed_fraction for r in cfg.regimes])
                kwargs = {"informed_path": fractions[regime_paths]}

        paths = self.model.simulate(self.n_runs, self.n_periods, rng, **kwargs)
        result = SimulationResult(
            model_name=self.model.name,
            mode=self.mode,
            n_runs=self.n_runs,
            n_periods=self.n_periods,
            seed=self.seed,
            epsilon=self.epsilon,
            paths=paths,
            metrics=compute_metrics(paths, epsilon=self.epsilon),
            regime_paths=regime_paths,
            regime_labels=regime_labels,
        )
        result.interpretation = interpret(result)
        return result
