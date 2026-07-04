"""Streamlit web UI for the market microstructure simulator."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from microstructure import (
    GlostenMilgromModel,
    KyleModel,
    RegimeConfig,
    SimulationEngine,
    SimulationResult,
)
from microstructure.analysis.metrics import (
    METRIC_LABELS,
    bands,
    discovery_paths,
    impact_paths,
    price_paths,
    spread_paths,
    value_paths,
)
from microstructure.comparison.comparator import verdict
from ui_theme import BAND, FAINT, FONT, GHOST, GRAY, HAIRLINE, INK, inject_css

st.set_page_config(page_title="market microstructure", layout="wide")
inject_css()

st.title("market microstructure")
st.caption("kyle (1985) · glosten-milgrom (1985): single, multi-period, monte carlo, regime-switching")

with st.sidebar:
    st.header("configuration")
    model_choice = st.selectbox("model", ("kyle (1985)", "glosten-milgrom (1985)", "both"))
    compare = st.toggle("compare models", value=model_choice == "both") or model_choice == "both"
    mode = st.selectbox("mode", ("single", "multi", "montecarlo", "regime"))

    st.subheader("kyle parameters")
    sigma_v = st.slider("σ_v (fundamental volatility)", 0.05, 5.0, 1.0, 0.05)
    sigma_u = st.slider("σ_u (noise-trader volatility)", 0.05, 5.0, 0.5, 0.05)
    mu_v = st.slider("μ_v (prior mean value)", 0.0, 200.0, 100.0, 1.0)

    st.subheader("glosten-milgrom parameters")
    v_low = st.slider("v_L (low asset value)", 0.0, 200.0, 90.0, 1.0)
    v_high = st.slider("v_H (high asset value)", 0.0, 200.0, 110.0, 1.0)
    pi0 = st.slider("π (prior P(v = v_H))", 0.01, 0.99, 0.5, 0.01)
    informed = st.slider("μ (informed-trader fraction)", 0.01, 0.95, 0.3, 0.01)

    st.subheader("simulation")
    n_periods = st.slider("periods T", 1, 500, 50)
    n_runs = (
        st.slider("monte carlo runs N", 10, 2000, 300, 10)
        if mode in ("montecarlo", "regime")
        else 1
    )
    n_regimes = st.slider("regimes K", 2, 5, 3) if mode == "regime" else 2
    seed = int(st.number_input("seed", value=42, step=1))

if v_high <= v_low:
    st.error("v_H must exceed v_L.")
    st.stop()


@st.cache_data(show_spinner="simulating…")
def simulate(
    kind: str,
    mode: str,
    sigma_v: float,
    sigma_u: float,
    mu_v: float,
    v_low: float,
    v_high: float,
    pi0: float,
    informed: float,
    n_runs: int,
    n_periods: int,
    n_regimes: int,
    seed: int,
) -> SimulationResult:
    model = (
        KyleModel(sigma_v=sigma_v, sigma_u=sigma_u, mu_v=mu_v)
        if kind == "kyle"
        else GlostenMilgromModel(v_low=v_low, v_high=v_high, pi=pi0, informed_fraction=informed)
    )
    config = RegimeConfig.default(n_regimes) if mode == "regime" else None
    return SimulationEngine(
        model=model, mode=mode, n_periods=n_periods, n_runs=n_runs,
        seed=seed, regime_config=config,
    ).run()


kinds = ["kyle", "gm"] if compare else (["kyle"] if model_choice.startswith("kyle") else ["gm"])
results = [
    simulate(k, mode, sigma_v, sigma_u, mu_v, v_low, v_high, pi0, informed,
             n_runs, n_periods, n_regimes, seed)
    for k in kinds
]


def _periods_axis(result: SimulationResult) -> np.ndarray:
    return np.arange(1, result.n_periods + 1)


def _sober(fig: go.Figure, title: str, xaxis: str, yaxis: str, **layout) -> go.Figure:
    axis = dict(gridcolor="#f2f2f2", zeroline=False, linecolor=HAIRLINE, ticks="outside",
                tickcolor=HAIRLINE)
    fig.update_layout(
        title=dict(text=title, font=dict(size=13, color=INK)),
        font=dict(family=FONT, size=12, color=INK),
        paper_bgcolor="white",
        plot_bgcolor="white",
        xaxis={**axis, "title": xaxis},
        yaxis={**axis, "title": yaxis},
        legend=dict(font=dict(size=11, color=GRAY)),
        height=430,
        margin=dict(l=55, r=25, t=50, b=45),
        **layout,
    )
    return fig


def price_fig(result: SimulationResult) -> go.Figure:
    t = _periods_axis(result)
    prices = price_paths(result.paths)
    fig = go.Figure()
    for row in prices[:12]:
        fig.add_trace(go.Scatter(
            x=t, y=row, mode="lines", showlegend=False,
            line=dict(color=GHOST, width=1),
        ))
    mean, lo, hi = bands(prices)
    if result.n_runs > 1:
        fig.add_trace(go.Scatter(x=t, y=hi, mode="lines", showlegend=False,
                                 line=dict(width=0)))
        fig.add_trace(go.Scatter(x=t, y=lo, mode="lines", name="5-95% band",
                                 fill="tonexty", fillcolor=BAND,
                                 line=dict(width=0)))
    fig.add_trace(go.Scatter(x=t, y=mean, name="mean price",
                             line=dict(color=INK, width=2)))
    fig.add_trace(go.Scatter(x=t, y=value_paths(result.paths).mean(axis=0),
                             name="fundamental value",
                             line=dict(color=GRAY, width=1, dash="dash")))
    return _sober(fig, f"{result.model_name.lower()}: price path", "period", "price")


def evolution_fig(result: SimulationResult) -> go.Figure:
    t = _periods_axis(result)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=t, y=spread_paths(result.paths).mean(axis=0),
                             name="spread", line=dict(color=INK, width=2)))
    fig.add_trace(go.Scatter(x=t, y=impact_paths(result.paths).mean(axis=0),
                             name="price impact", line=dict(color=GRAY, width=1.5)))
    fig.add_trace(go.Scatter(x=t, y=discovery_paths(result.paths).mean(axis=0),
                             name="unresolved information", yaxis="y2",
                             line=dict(color=FAINT, width=1.5, dash="dot")))
    return _sober(
        fig,
        f"{result.model_name.lower()}: spread, impact, beliefs",
        "period",
        "spread / impact",
        yaxis2=dict(title="unresolved information", overlaying="y", side="right",
                    range=[0, 1.05], gridcolor="white", zeroline=False,
                    linecolor=HAIRLINE, tickfont=dict(color=GRAY)),
    )


def fan_fig(result: SimulationResult) -> go.Figure:
    t = _periods_axis(result)
    mean, lo, hi = bands(price_paths(result.paths))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=t, y=hi, mode="lines", name="95th percentile",
                             line=dict(color=FAINT, width=1)))
    fig.add_trace(go.Scatter(x=t, y=lo, mode="lines", name="5th percentile",
                             fill="tonexty", fillcolor=BAND,
                             line=dict(color=FAINT, width=1)))
    fig.add_trace(go.Scatter(x=t, y=mean, name="mean",
                             line=dict(color=INK, width=2)))
    return _sober(
        fig,
        f"{result.model_name.lower()}: monte carlo fan ({result.n_runs} runs)",
        "period",
        "price",
    )


def metrics_df(result: SimulationResult) -> pd.DataFrame:
    rows = {METRIC_LABELS[key]: str(mv) for key, mv in result.metrics.items()}
    return pd.DataFrame.from_dict(rows, orient="index", columns=["value"])


tabs = st.tabs(("price path", "spread · impact · beliefs",
                "monte carlo bands", "metrics & interpretation"))

with tabs[0]:
    for col, result in zip(st.columns(len(results)), results):
        col.plotly_chart(price_fig(result), use_container_width=True)

with tabs[1]:
    for col, result in zip(st.columns(len(results)), results):
        col.plotly_chart(evolution_fig(result), use_container_width=True)

with tabs[2]:
    if mode in ("montecarlo", "regime") and n_runs > 1:
        for col, result in zip(st.columns(len(results)), results):
            col.plotly_chart(fan_fig(result), use_container_width=True)
    else:
        st.caption("fan charts require monte carlo or regime mode with multiple runs.")

with tabs[3]:
    for col, result in zip(st.columns(len(results)), results):
        col.dataframe(metrics_df(result), use_container_width=True)
        col.code(result.interpretation, language=None)
    if compare:
        st.markdown(f'<div class="verdict">{verdict(results[0], results[1])}</div>',
                    unsafe_allow_html=True)
