"""Shared validation, random-number, and aggregation helpers."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def validate_positive(name: str, value: float) -> None:
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")


def validate_probability(name: str, value: float, *, strict: bool = True) -> None:
    ok = 0.0 < value < 1.0 if strict else 0.0 <= value <= 1.0
    if not ok:
        bounds = "(0, 1)" if strict else "[0, 1]"
        raise ValueError(f"{name} must lie in {bounds}, got {value!r}")


def validate_transition_matrix(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"transition matrix must be square, got shape {matrix.shape}")
    if (matrix < 0).any() or not np.allclose(matrix.sum(axis=1), 1.0):
        raise ValueError("transition matrix rows must be non-negative and sum to 1")
    return matrix


def make_rng(seed: int | None) -> np.random.Generator:
    return np.random.default_rng(seed)


@dataclass(frozen=True)
class MetricValue:
    """Point estimate with optional cross-run dispersion and 95% CI on the mean."""

    mean: float
    std: float | None = None
    ci_low: float | None = None
    ci_high: float | None = None

    def __str__(self) -> str:
        if self.std is None:
            return f"{self.mean:.4g}"
        return (
            f"{self.mean:.4g} ± {self.std:.3g} "
            f"[95% CI {self.ci_low:.4g}, {self.ci_high:.4g}]"
        )


def aggregate(per_run: np.ndarray) -> MetricValue:
    """Collapse a per-run metric vector into a MetricValue (NaNs dropped)."""
    per_run = np.asarray(per_run, dtype=float)
    per_run = per_run[np.isfinite(per_run)]
    if per_run.size == 0:
        return MetricValue(float("nan"))
    mean = float(per_run.mean())
    if per_run.size == 1:
        return MetricValue(mean)
    std = float(per_run.std(ddof=1))
    half = 1.96 * std / np.sqrt(per_run.size)
    return MetricValue(mean, std, mean - half, mean + half)


def lag1_autocorr(x: np.ndarray) -> np.ndarray:
    """Row-wise lag-1 autocorrelation for a (runs, periods) array."""
    if x.shape[1] < 3:
        return np.full(x.shape[0], np.nan)
    a = x[:, :-1] - x[:, :-1].mean(axis=1, keepdims=True)
    b = x[:, 1:] - x[:, 1:].mean(axis=1, keepdims=True)
    denom = np.sqrt((a**2).sum(axis=1) * (b**2).sum(axis=1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(denom > 0, (a * b).sum(axis=1) / denom, np.nan)


def first_hit(condition: np.ndarray) -> np.ndarray:
    """Row-wise index of the first True in a (runs, periods) bool array; NaN if never."""
    hit_any = condition.any(axis=1)
    return np.where(hit_any, condition.argmax(axis=1).astype(float), np.nan)
