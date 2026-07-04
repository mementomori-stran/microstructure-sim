"""Command-line interface for the market microstructure simulator."""
from __future__ import annotations

import json
import math
from dataclasses import asdict
from pathlib import Path

import click
import matplotlib

matplotlib.use("Agg")

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from microstructure import (
    Comparator,
    ComparisonResult,
    GlostenMilgromModel,
    KyleModel,
    RegimeConfig,
    SimulationEngine,
    SimulationResult,
)
from microstructure.analysis.metrics import METRIC_LABELS
from microstructure.plotting import plot_result

console = Console()


def _metric_table(result: SimulationResult) -> Table:
    table = Table(
        title=f"{result.model_name}, {result.mode} "
        f"(runs={result.n_runs}, periods={result.n_periods})",
        header_style="bold magenta",
    )
    table.add_column("Metric", style="cyan")
    table.add_column("Mean", justify="right")
    table.add_column("Std", justify="right")
    table.add_column("95% CI", justify="right")
    for key, label in METRIC_LABELS.items():
        if key not in result.metrics:
            continue
        mv = result.metrics[key]
        table.add_row(
            label,
            f"{mv.mean:.4g}" if math.isfinite(mv.mean) else "n/a",
            f"{mv.std:.3g}" if mv.std is not None else "-",
            f"[{mv.ci_low:.4g}, {mv.ci_high:.4g}]" if mv.ci_low is not None else "-",
        )
    return table


def _comparison_table(comparison: ComparisonResult) -> Table:
    a, b = comparison.result_a, comparison.result_b
    table = Table(
        title=f"Comparison, {a.mode} (runs={a.n_runs}, periods={a.n_periods})",
        header_style="bold magenta",
    )
    table.add_column("Metric", style="cyan")
    table.add_column(a.model_name, justify="right", style="blue")
    table.add_column(b.model_name, justify="right", style="yellow")
    for label, row in comparison.table.iterrows():
        table.add_row(label, row[a.model_name], row[b.model_name])
    return table


def _metrics_json(result: SimulationResult) -> dict:
    return {key: asdict(mv) for key, mv in result.metrics.items()}


def _save_result(result: SimulationResult, output: str) -> None:
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    plot_result(result, save_path=out / "plots.png")
    (out / "metrics.json").write_text(json.dumps(_metrics_json(result), indent=2))
    (out / "interpretation.txt").write_text(result.interpretation)
    console.print(f"[green]Saved plots, metrics, and interpretation to {out}/[/green]")


def _save_comparison(comparison: ComparisonResult, output: str) -> None:
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    comparison.plot(save_path=out / "comparison.png")
    payload = {
        comparison.result_a.model_name: _metrics_json(comparison.result_a),
        comparison.result_b.model_name: _metrics_json(comparison.result_b),
    }
    (out / "metrics.json").write_text(json.dumps(payload, indent=2))
    (out / "interpretation.txt").write_text(comparison.interpretation)
    console.print(f"[green]Saved comparison plot, metrics, and interpretation to {out}/[/green]")


@click.group()
def cli() -> None:
    """Market microstructure simulator: Kyle (1985) and Glosten-Milgrom (1985)."""


@cli.command()
@click.option("--model", type=click.Choice(["kyle", "gm", "both"]), default="kyle", show_default=True)
@click.option("--mode", type=click.Choice(["single", "multi", "montecarlo", "regime"]), default="single", show_default=True)
@click.option("--sigma-v", type=float, default=1.0, show_default=True, help="Kyle: std of fundamental value.")
@click.option("--sigma-u", type=float, default=0.5, show_default=True, help="Kyle: std of noise order flow.")
@click.option("--mu-v", type=float, default=100.0, show_default=True, help="Kyle: prior mean of fundamental value.")
@click.option("--v-low", type=float, default=90.0, show_default=True, help="GM: low asset value.")
@click.option("--v-high", type=float, default=110.0, show_default=True, help="GM: high asset value.")
@click.option("--pi", type=float, default=0.5, show_default=True, help="GM: prior P(v = v_high).")
@click.option("--informed", type=float, default=0.3, show_default=True, help="GM: informed-trader fraction.")
@click.option("--periods", type=int, default=50, show_default=True, help="Periods T (multi/montecarlo/regime).")
@click.option("--runs", type=int, default=500, show_default=True, help="Monte Carlo runs N.")
@click.option("--regimes", type=int, default=2, show_default=True, help="Number of regimes K (regime mode).")
@click.option("--seed", type=int, default=None, help="Random seed for reproducibility.")
@click.option("--epsilon", type=float, default=0.05, show_default=True, help="Convergence tolerance.")
@click.option("--compare", is_flag=True, help="Run both models side by side.")
@click.option("--output", type=click.Path(), default=None, help="Directory for plots and metrics files.")
def run(
    model: str,
    mode: str,
    sigma_v: float,
    sigma_u: float,
    mu_v: float,
    v_low: float,
    v_high: float,
    pi: float,
    informed: float,
    periods: int,
    runs: int,
    regimes: int,
    seed: int | None,
    epsilon: float,
    compare: bool,
    output: str | None,
) -> None:
    """Run a simulation and print metrics plus a written interpretation."""
    kyle = KyleModel(sigma_v=sigma_v, sigma_u=sigma_u, mu_v=mu_v)
    gm = GlostenMilgromModel(v_low=v_low, v_high=v_high, pi=pi, informed_fraction=informed)
    regime_config = RegimeConfig.default(regimes) if mode == "regime" else None

    if model == "both" or compare:
        comparison = Comparator(
            kyle, gm,
            mode=mode, n_periods=periods, n_runs=runs, seed=seed,
            regime_config=regime_config, epsilon=epsilon,
        ).run()
        console.print(_comparison_table(comparison))
        console.print(Panel(comparison.interpretation, title="Interpretation", border_style="cyan"))
        if output:
            _save_comparison(comparison, output)
        return

    chosen = kyle if model == "kyle" else gm
    result = SimulationEngine(
        model=chosen,
        mode=mode, n_periods=periods, n_runs=runs, seed=seed,
        regime_config=regime_config, epsilon=epsilon,
    ).run()
    console.print(_metric_table(result))
    console.print(Panel(result.interpretation, title="Interpretation", border_style="cyan"))
    if output:
        _save_result(result, output)


if __name__ == "__main__":
    cli()
