"""Kyle (1985) batch auction.

One-shot equilibrium: lambda = sigma_v / (2 sigma_u), x* = (v - mu) / (2 lambda),
Var[v|y] = sigma_v^2 / 2. The sequential version rolls the posterior forward as
the next prior; regime mode adds fundamental innovations, so
sigma_t^2 = sigma_{t-1}^2 / 2 + s_t^2.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from ..utils import validate_positive

_LAMBDA_FLOOR = 1e-12
_VARIANCE_FLOOR = 1e-300


@dataclass(frozen=True)
class KylePaths:
    """Simulated trajectories; arrays are (n_runs, n_periods) unless noted."""

    fundamentals: np.ndarray
    prior_means: np.ndarray
    prices: np.ndarray
    informed_flow: np.ndarray
    noise_flow: np.ndarray
    total_flow: np.ndarray
    lambdas: np.ndarray
    residual_variance: np.ndarray
    profits: np.ndarray
    total_prior_variance: np.ndarray  # (n_runs,): sigma_v^2 plus injected innovation variance


@dataclass(frozen=True)
class KyleModel:
    """Parameters of the Kyle (1985) auction."""

    sigma_v: float
    sigma_u: float
    mu_v: float = 0.0

    name: ClassVar[str] = "Kyle (1985)"

    def __post_init__(self) -> None:
        validate_positive("sigma_v", self.sigma_v)
        validate_positive("sigma_u", self.sigma_u)
        if not np.isfinite(self.mu_v):
            raise ValueError(f"mu_v must be finite, got {self.mu_v!r}")

    @property
    def price_impact(self) -> float:
        """Kyle's lambda for the one-shot auction: sigma_v / (2 sigma_u)."""
        return self.sigma_v / (2.0 * self.sigma_u)

    @property
    def market_depth(self) -> float:
        """Order flow required to move the price by one unit: 1 / lambda."""
        return 1.0 / self.price_impact

    def simulate(
        self,
        n_runs: int,
        n_periods: int,
        rng: np.random.Generator,
        sigma_u_path: np.ndarray | None = None,
        innovation_std_path: np.ndarray | None = None,
    ) -> KylePaths:
        """Sequential auction; optional per-period parameter paths for regime mode."""
        shape = (n_runs, n_periods)
        sigma_u = np.broadcast_to(
            self.sigma_u if sigma_u_path is None else sigma_u_path, shape
        )
        innov_std = np.broadcast_to(
            0.0 if innovation_std_path is None else innovation_std_path, shape
        )

        v = self.mu_v + self.sigma_v * rng.standard_normal(n_runs)
        innovations = innov_std * rng.standard_normal(shape)
        noise_flow = sigma_u * rng.standard_normal(shape)

        mu = np.full(n_runs, float(self.mu_v))
        post_var = np.full(n_runs, self.sigma_v**2)

        fundamentals = np.empty(shape)
        prior_means = np.empty(shape)
        prices = np.empty(shape)
        informed_flow = np.empty(shape)
        total_flow = np.empty(shape)
        lambdas = np.empty(shape)
        residual_variance = np.empty(shape)
        profits = np.empty(shape)

        for t in range(n_periods):
            v = v + innovations[:, t]
            prior_var = post_var + innov_std[:, t] ** 2
            lam = np.maximum(np.sqrt(prior_var) / (2.0 * sigma_u[:, t]), _LAMBDA_FLOOR)
            x = (v - mu) / (2.0 * lam)
            y = x + noise_flow[:, t]
            p = mu + lam * y

            fundamentals[:, t] = v
            prior_means[:, t] = mu
            prices[:, t] = p
            informed_flow[:, t] = x
            total_flow[:, t] = y
            lambdas[:, t] = lam
            profits[:, t] = x * (v - p)

            mu = p
            post_var = np.maximum(prior_var / 2.0, _VARIANCE_FLOOR)
            residual_variance[:, t] = post_var

        return KylePaths(
            fundamentals=fundamentals,
            prior_means=prior_means,
            prices=prices,
            informed_flow=informed_flow,
            noise_flow=noise_flow,
            total_flow=total_flow,
            lambdas=lambdas,
            residual_variance=residual_variance,
            profits=profits,
            total_prior_variance=self.sigma_v**2 + (innov_std**2).sum(axis=1),
        )
