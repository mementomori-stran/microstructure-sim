"""Market-quality metrics computed per run and aggregated across runs."""
from __future__ import annotations

import numpy as np

from ..models.glosten_milgrom import GMPaths
from ..models.kyle import KylePaths
from ..utils import MetricValue, aggregate, first_hit, lag1_autocorr

Paths = KylePaths | GMPaths

METRIC_LABELS: dict[str, str] = {
    "spread_abs": "Bid-ask spread (absolute)",
    "spread_rel": "Bid-ask spread (relative)",
    "kyle_lambda": "Kyle's lambda (price impact)",
    "market_depth": "Market depth (1/lambda)",
    "adverse_selection": "Adverse selection (a - E[v])",
    "price_efficiency": "Price efficiency Var[p_T]/Var[v]",
    "convergence_periods": "Convergence speed (periods)",
    "flow_autocorr": "Order-flow autocorrelation (lag 1)",
    "realized_vol": "Realized volatility",
    "information_share": "Information share",
    "informed_profit": "Informed trader profit",
}


def compute_metrics(paths: Paths, epsilon: float = 0.05) -> dict[str, MetricValue]:
    if isinstance(paths, KylePaths):
        return _kyle_metrics(paths, epsilon)
    if isinstance(paths, GMPaths):
        return _gm_metrics(paths, epsilon)
    raise TypeError(f"unsupported paths type: {type(paths).__name__}")


def price_paths(paths: Paths) -> np.ndarray:
    return paths.prices if isinstance(paths, KylePaths) else paths.transaction_prices


def value_paths(paths: Paths) -> np.ndarray:
    if isinstance(paths, KylePaths):
        return paths.fundamentals
    return np.broadcast_to(
        paths.fundamentals[:, None], paths.transaction_prices.shape
    )


def spread_paths(paths: Paths) -> np.ndarray:
    """Quoted spread for GM; effective spread 2|p - E[v|prior]| for Kyle."""
    if isinstance(paths, KylePaths):
        return 2.0 * np.abs(paths.prices - paths.prior_means)
    return paths.asks - paths.bids


def impact_paths(paths: Paths) -> np.ndarray:
    """Per-period price impact: lambda for Kyle, |post - prior E[v]| for GM."""
    if isinstance(paths, KylePaths):
        return paths.lambdas
    return np.abs(paths.post_values - paths.prior_values)


def discovery_paths(paths: Paths) -> np.ndarray:
    """Unresolved information, normalised to start near 1 and fall towards 0."""
    if isinstance(paths, KylePaths):
        return paths.residual_variance / paths.total_prior_variance[:, None]
    return np.abs(paths.beliefs - paths.v_is_high[:, None].astype(float))


def bands(
    arr: np.ndarray, lo: float = 5.0, hi: float = 95.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(mean, lo-percentile, hi-percentile) across runs for a (runs, T) array."""
    return arr.mean(axis=0), np.percentile(arr, lo, axis=0), np.percentile(arr, hi, axis=0)


def regime_breakdown(
    paths: Paths, regime_paths: np.ndarray, labels: tuple[str, ...]
) -> list[dict[str, float | str]]:
    """Occupancy and mean spread/impact per regime."""
    spread = spread_paths(paths)
    impact = impact_paths(paths)
    rows: list[dict[str, float | str]] = []
    for k, label in enumerate(labels):
        mask = regime_paths == k
        rows.append(
            {
                "label": label,
                "occupancy": float(mask.mean()),
                "spread": float(spread[mask].mean()) if mask.any() else float("nan"),
                "impact": float(impact[mask].mean()) if mask.any() else float("nan"),
            }
        )
    return rows


def _price_efficiency(
    terminal_prices: np.ndarray,
    terminal_values: np.ndarray,
    single_run_fallback: float,
) -> MetricValue:
    """Var[p_T]/Var[v] across runs; theoretical resolution ratio for one run."""
    if terminal_prices.size > 1 and np.var(terminal_values) > 0:
        return MetricValue(float(np.var(terminal_prices) / np.var(terminal_values)))
    return MetricValue(single_run_fallback)


def _relative(numer: np.ndarray, base: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(np.abs(base) > 1e-9, numer / np.abs(base), np.nan)


def _kyle_metrics(p: KylePaths, epsilon: float) -> dict[str, MetricValue]:
    impact = p.prices - p.prior_means  # equals lambda_t * y_t, i.e. the price change
    eff_spread = 2.0 * np.abs(impact).mean(axis=1)
    lam = p.lambdas.mean(axis=1)
    tol = epsilon * np.sqrt(p.total_prior_variance)[:, None]

    informed_impact = p.lambdas * p.informed_flow
    denom = (impact**2).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        info_share = np.where(
            denom > 0, (informed_impact * impact).sum(axis=1) / denom, np.nan
        )

    return {
        "spread_abs": aggregate(eff_spread),
        "spread_rel": aggregate(
            _relative(eff_spread, np.abs(p.fundamentals).mean(axis=1))
        ),
        "kyle_lambda": aggregate(lam),
        "market_depth": aggregate(1.0 / lam),
        "price_efficiency": _price_efficiency(
            p.prices[:, -1],
            p.fundamentals[:, -1],
            float(1.0 - p.residual_variance[0, -1] / p.total_prior_variance[0]),
        ),
        "convergence_periods": aggregate(
            first_hit(np.abs(p.prices - p.fundamentals) < tol) + 1.0
        ),
        "flow_autocorr": aggregate(lag1_autocorr(p.total_flow)),
        "realized_vol": aggregate(np.sqrt((impact**2).mean(axis=1))),
        "information_share": aggregate(info_share),
        "informed_profit": aggregate(p.profits.sum(axis=1)),
    }


def _gm_metrics(p: GMPaths, epsilon: float) -> dict[str, MetricValue]:
    spread = p.asks - p.bids
    price_moves = p.post_values - p.prior_values
    lam = (price_moves * p.directions).mean(axis=1)  # regression of dE[v] on flow (d^2 = 1)
    pi_star = p.v_is_high[:, None].astype(float)
    pi0 = p.prior_beliefs[:, 0]

    abs_moves = np.abs(price_moves)
    total_move = abs_moves.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        info_share = np.where(
            total_move > 0,
            (abs_moves * p.informed_mask).sum(axis=1) / total_move,
            np.nan,
        )
        depth = np.where(lam > 0, 1.0 / lam, np.nan)

    pi_t = p.beliefs[0, -1]
    fallback = float(1.0 - (pi_t * (1.0 - pi_t)) / (pi0[0] * (1.0 - pi0[0])))

    return {
        "spread_abs": aggregate(spread.mean(axis=1)),
        "spread_rel": aggregate(_relative(spread, p.mids).mean(axis=1)),
        "kyle_lambda": aggregate(lam),
        "market_depth": aggregate(depth),
        "adverse_selection": aggregate((p.asks - p.prior_values).mean(axis=1)),
        "price_efficiency": _price_efficiency(
            p.post_values[:, -1], p.fundamentals, fallback
        ),
        "convergence_periods": aggregate(
            first_hit(np.abs(p.beliefs - pi_star) < epsilon) + 1.0
        ),
        "flow_autocorr": aggregate(lag1_autocorr(p.directions)),
        "realized_vol": aggregate(np.sqrt((price_moves**2).mean(axis=1))),
        "information_share": aggregate(info_share),
        "informed_profit": aggregate(p.profits.sum(axis=1)),
    }
