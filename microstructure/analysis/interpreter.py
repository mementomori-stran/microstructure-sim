"""Rule-based plain-English interpretation of simulation results."""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .metrics import regime_breakdown

if TYPE_CHECKING:
    from ..simulation.engine import SimulationResult

_MODE_LABELS = {
    "single": "single run",
    "multi": "multi-period",
    "montecarlo": "Monte Carlo",
    "regime": "regime-switching",
}

_SEVERITY_TEXT = {
    "low": "limited adverse selection from informed order flow",
    "moderate": "meaningful but not dominant informed trading",
    "high": "severe adverse selection pressure on liquidity providers",
}

_DEPTH_TEXT = {
    "low": "deep enough to absorb institutional-sized orders with little slippage",
    "moderate": "adequate for institutional-sized orders without significant slippage",
    "high": "thin, so even moderate orders move the price materially",
}


def _severity(metrics: dict) -> str:
    rel = metrics["spread_rel"].mean
    if np.isfinite(rel):
        return "low" if rel < 0.005 else ("moderate" if rel < 0.02 else "high")
    lam = metrics["kyle_lambda"].mean
    return "low" if lam < 0.25 else ("moderate" if lam < 1.0 else "high")


def _plural(n: int, unit: str) -> str:
    return f"{n} {unit}" if n == 1 else f"{n} {unit}s"


def interpret(result: "SimulationResult", comparison_verdict: str | None = None) -> str:
    m = result.metrics
    T = result.n_periods
    header = (
        f"[INTERPRETATION - {result.model_name}, {_MODE_LABELS[result.mode]}, "
        f"{_plural(result.n_runs, 'run')}, {_plural(T, 'period')}]"
    )
    sentences: list[str] = []

    severity = _severity(m)
    lam = m["kyle_lambda"].mean
    sentences.append(
        f"Price impact (λ = {lam:.3g}) is {severity}, indicating {_SEVERITY_TEXT[severity]}."
    )

    eff = m["price_efficiency"].mean
    conv = m["convergence_periods"].mean
    if np.isfinite(conv):
        pace = "fast" if conv / T < 0.34 else ("moderate" if conv / T < 0.67 else "slow")
        sentences.append(
            f"Prices incorporated {eff:.0%} of fundamental variance, converging within "
            f"tolerance ε = {result.epsilon:g} after ≈{conv:.0f} of {T} periods "
            f"({pace} price discovery)."
        )
    else:
        sentences.append(
            f"Prices incorporated {eff:.0%} of fundamental variance but did not "
            f"converge within tolerance ε = {result.epsilon:g} over the {T}-period "
            f"horizon (slow price discovery)."
        )

    if "adverse_selection" in m:
        adv = m["adverse_selection"].mean
        sentences.append(
            f"The adverse-selection component of the half-spread (ask minus prior "
            f"expected value) averages {adv:.3g}, the entire source of the quoted "
            f"spread in this model."
        )

    profit = m["informed_profit"]
    if profit.ci_low is not None:
        prof_txt = f"{profit.mean:.3g} (95% CI {profit.ci_low:.3g} to {profit.ci_high:.3g})"
    else:
        prof_txt = f"{profit.mean:.3g}"
    qual = (
        "consistent with profitable exploitation of private information"
        if profit.mean > 0
        else "suggesting noise trading overwhelmed the information advantage"
    )
    sentences.append(
        f"The informed trader earned an average profit of {prof_txt} per run, {qual}."
    )

    depth = m["market_depth"].mean
    sentences.append(f"Market depth (1/λ = {depth:.3g}) is {_DEPTH_TEXT[severity]}.")

    if result.mode == "regime" and result.regime_paths is not None:
        rows = regime_breakdown(result.paths, result.regime_paths, result.regime_labels)
        frag = "; ".join(
            f"{r['label']}: {r['occupancy']:.0%} of periods, mean spread {r['spread']:.3g}"
            for r in rows
        )
        sentences.append(f"Regime behaviour: {frag}.")

    if comparison_verdict is not None:
        sentences.append(comparison_verdict)

    return header + "\n" + " ".join(sentences)
