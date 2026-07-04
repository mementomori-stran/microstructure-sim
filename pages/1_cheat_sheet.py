"""Cheat sheet page: terminology, usage, research directions."""
from __future__ import annotations

import streamlit as st

from ui_theme import inject_css

st.set_page_config(page_title="cheat sheet", layout="wide")
inject_css()

st.title("cheat sheet")
st.caption("every term in the simulator: what it means, how to read it, where to take it next.")

st.markdown(
    """
## models at a glance

| | kyle (1985) | glosten-milgrom (1985) |
|---|---|---|
| market type | batch auction, all orders cleared at one price | sequential dealer market, one trader at a time |
| asset value | continuous, $v \\sim \\mathcal{N}(\\mu_v, \\sigma_v^2)$ | binary, $v \\in \\{v_L, v_H\\}$ with prior $\\pi$ |
| who is informed | one strategic trader who sizes orders optimally | fraction $\\mu$ of the arriving traders |
| liquidity variable | price impact $\\lambda$ (no quoted spread) | bid-ask spread (no order size) |
| key insight | $\\lambda = \\sigma_v / 2\\sigma_u$: informed trading moves prices, noise trading hides it | the spread exists only because of adverse selection; it shrinks as the dealer learns |
| question it answers | how much does a trade of a given size move the price? | why is there a spread even with a competitive dealer? |

## parameters

| symbol | meaning | raising it does |
|---|---|---|
| $\\sigma_v$ | std dev of the fundamental value (kyle): how much private information exists | more adverse selection, higher $\\lambda$, shallower market, higher informed profit |
| $\\sigma_u$ | std dev of noise order flow (kyle): uninformed trading volume | more camouflage, lower $\\lambda$, deeper market, also higher informed profit (better hiding) |
| $\\mu_v$ | prior mean of the fundamental value (kyle) | shifts the price level only; no effect on impact or spreads |
| $v_L$, $v_H$ | low / high asset value (gm): the stakes of the information event | wider value gap, wider spread, bigger price moves per trade |
| $\\pi$ | prior probability that $v = v_H$ (gm) | spread is widest at $\\pi = 0.5$ (maximum uncertainty), vanishes near 0 or 1 |
| $\\mu$ | fraction of informed traders (gm) | wider spread, faster belief convergence: the liquidity/discovery trade-off in one dial |
| $T$ | number of periods | longer learning horizon; spreads and impact decay further |
| $N$ | monte carlo runs | tighter confidence intervals; no effect on the economics |
| $K$, $\\Pi$ | number of regimes and the markov transition matrix | more parameter switching; the diagonal of $\\Pi$ sets how long regimes last |
| $\\varepsilon$ | convergence tolerance | looser tolerance means convergence is declared earlier |
| seed | RNG seed | reproducibility: same seed, same paths |

## metrics

| metric | definition | how to read it | research use |
|---|---|---|---|
| bid-ask spread (abs / rel) | gm: quoted $a - b$; kyle: effective spread $2\\|p - E[v]\\|$ | wider means costlier to trade; the relative version is comparable across price levels | the standard liquidity measure; compare to real-market spreads in bps |
| kyle's $\\lambda$ | price change per unit of signed order flow | higher means less liquid; in gm it is estimated by regressing value updates on trade direction | price-impact regressions on real data estimate exactly this coefficient |
| market depth $1/\\lambda$ | order flow needed to move the price one unit | higher means deeper | slippage and execution-cost modelling |
| adverse selection $a - E[v]$ | gm only: half-spread charged against informed flow | in pure gm the entire spread is adverse selection | decompose real spreads into adverse-selection, inventory, and processing components |
| price efficiency $\\mathrm{Var}[p_T]/\\mathrm{Var}[v]$ | share of fundamental variance impounded in the final price | 1 is fully revealing; kyle's one-shot auction gives exactly 0.5 | measures price discovery; compare across market designs |
| convergence speed | periods until price (kyle) or belief (gm) is within $\\varepsilon$ of truth | fewer periods means faster discovery | how fast markets learn after an information event |
| order-flow autocorrelation | lag-1 correlation of signed flow | near 0 in both models | real markets show strong positive autocorrelation from order splitting, which these models omit |
| realized volatility | RMS of per-period price changes | driven by information arrival in these models | separate fundamental from microstructure noise volatility |
| information share | fraction of price movement caused by informed flow | higher means flow is more toxic for the dealer | cousin of hasbrouck's information share and VPIN-style toxicity measures |
| informed profit | total P&L of informed traders | equals uninformed losses | quantifies the rent on private information (kyle theory: $\\sigma_v \\sigma_u / 2$ per auction) |

## modes

| mode | what it does | when to use it |
|---|---|---|
| single | one run, one auction or trade, seeded | checking mechanics against closed-form results |
| multi | one path over $T$ periods with belief and price updating | visualising learning dynamics on a single trajectory |
| montecarlo | $N$ independent paths with std, 5th/95th bands, 95% CIs | anything quantitative; a single path is an anecdote |
| regime | parameters switch via a markov chain each period | stress tests: liquidity under shifting volatility or informed share |

## interpreter thresholds

| judgement | rule |
|---|---|
| adverse selection low / moderate / high | relative spread < 0.5% / < 2% / above |
| price discovery fast / moderate / slow | convergence within the first / second / last third of the horizon |
| depth deep / adequate / thin | mirrors the adverse-selection severity |
| informed trading profitable | mean profit > 0, with 95% CI in monte carlo mode |

## further steps for research

**extend the theory.** in rough order of difficulty: multiple competing informed traders (holden and subrahmanyam 1992), risk-averse informed trading (subrahmanyam 1991), continuous-time kyle (back 1992), gm with uncertain information events, which yields the PIN measure (easley, kiefer, o'hara, paperman 1996). each fits the existing model interface as a new class with a `simulate` method.

**confront the models with data.** estimate kyle's $\\lambda$ by regressing returns on signed order flow (5-minute bins are standard) using TAQ, LOBSTER, or free crypto order-book data. compare the estimated $\\lambda$, spread, and information share with simulator output, then calibrate $\\sigma_v/\\sigma_u$ or $\\mu$ to match. the roll (1984) estimator, which infers spreads from price autocovariance alone, is a good companion exercise.

**event studies.** the models predict spreads widen when informed trading is likely: test around earnings announcements, FDA decisions, or FOMC releases. regime mode is the in-silico version of this experiment.

**method.** report monte carlo confidence intervals, not single paths. vary the seed and $\\varepsilon$ to check robustness. when comparing models, hold horizon, runs, and seed fixed (the `Comparator` does this).

**reading.** kyle (econometrica 1985); glosten and milgrom (JFE 1985); back (RFS 1992); easley et al. (JF 1996); o'hara, *market microstructure theory* (1995); hasbrouck, *empirical market microstructure* (2007); foucault, pagano and roell, *market liquidity* (2013).
"""
)
