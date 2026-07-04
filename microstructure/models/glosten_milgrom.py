"""Glosten-Milgrom (1985) sequential-trade model.

Binary value v in {v_low, v_high}, prior pi. A fraction mu of traders is
informed; the market maker quotes ask = E[v|buy], bid = E[v|sell] and updates
pi by Bayes' rule after each trade. P(buy|v_high) = (1 + mu) / 2,
P(buy|v_low) = (1 - mu) / 2, sell probabilities mirrored.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from ..utils import validate_probability

_BELIEF_FLOOR = 1e-12


@dataclass(frozen=True)
class GMPaths:
    """Simulated trajectories; arrays are (n_runs, n_periods) unless noted."""

    fundamentals: np.ndarray  # (n_runs,) realised asset value
    v_is_high: np.ndarray  # (n_runs,) bool
    prior_beliefs: np.ndarray  # pi before the period's trade
    beliefs: np.ndarray  # pi after the period's trade
    bids: np.ndarray
    asks: np.ndarray
    mids: np.ndarray
    prior_values: np.ndarray  # E[v] under the prior belief
    post_values: np.ndarray  # E[v] under the posterior belief
    transaction_prices: np.ndarray
    directions: np.ndarray  # +1 buy, -1 sell
    informed_mask: np.ndarray  # bool, True where the arriving trader was informed
    profits: np.ndarray  # informed trader P&L (zero on noise-trader periods)


@dataclass(frozen=True)
class GlostenMilgromModel:
    """Parameters of the Glosten-Milgrom (1985) sequential-trade market."""

    v_low: float = 90.0
    v_high: float = 110.0
    pi: float = 0.5
    informed_fraction: float = 0.3

    name: ClassVar[str] = "Glosten-Milgrom (1985)"

    def __post_init__(self) -> None:
        if not (np.isfinite(self.v_low) and np.isfinite(self.v_high)):
            raise ValueError("v_low and v_high must be finite")
        if self.v_high <= self.v_low:
            raise ValueError(
                f"v_high must exceed v_low, got v_low={self.v_low!r}, v_high={self.v_high!r}"
            )
        validate_probability("pi", self.pi)
        validate_probability("informed_fraction", self.informed_fraction)

    @staticmethod
    def _trade_probabilities(
        pi: np.ndarray, mu: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (P(buy|v_high), P(buy|v_low), P(buy)); broadcasts."""
        buy_h = (1.0 + mu) / 2.0
        buy_l = (1.0 - mu) / 2.0
        return buy_h, buy_l, pi * buy_h + (1.0 - pi) * buy_l

    def quotes(
        self, pi: np.ndarray | float, informed_fraction: np.ndarray | float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Zero-profit (bid, ask) for belief ``pi`` and informed fraction; broadcasts."""
        pi = np.asarray(pi, dtype=float)
        mu = np.asarray(informed_fraction, dtype=float)
        buy_h, buy_l, p_buy = self._trade_probabilities(pi, mu)
        ask = (pi * buy_h * self.v_high + (1.0 - pi) * buy_l * self.v_low) / p_buy
        # By symmetry P(sell|v_high) = buy_l and P(sell|v_low) = buy_h.
        p_sell = 1.0 - p_buy
        bid = (pi * buy_l * self.v_high + (1.0 - pi) * buy_h * self.v_low) / p_sell
        return bid, ask

    def simulate(
        self,
        n_runs: int,
        n_periods: int,
        rng: np.random.Generator,
        informed_path: np.ndarray | None = None,
    ) -> GMPaths:
        """Sequential-trade market; optional informed-fraction path for regime mode."""
        shape = (n_runs, n_periods)
        mu = np.broadcast_to(
            self.informed_fraction if informed_path is None else informed_path, shape
        )
        v_is_high = rng.random(n_runs) < self.pi
        v = np.where(v_is_high, self.v_high, self.v_low)
        informed = rng.random(shape) < mu
        noise_buys = rng.random(shape) < 0.5

        belief = np.full(n_runs, float(self.pi))
        prior_beliefs = np.empty(shape)
        beliefs = np.empty(shape)
        bids = np.empty(shape)
        asks = np.empty(shape)
        mids = np.empty(shape)
        prior_values = np.empty(shape)
        post_values = np.empty(shape)
        transaction_prices = np.empty(shape)
        directions = np.empty(shape)
        profits = np.empty(shape)

        for t in range(n_periods):
            m = mu[:, t]
            buy_h, buy_l, p_buy = self._trade_probabilities(belief, m)
            p_sell = 1.0 - p_buy
            ask = (belief * buy_h * self.v_high + (1.0 - belief) * buy_l * self.v_low) / p_buy
            bid = (belief * buy_l * self.v_high + (1.0 - belief) * buy_h * self.v_low) / p_sell
            buys = np.where(informed[:, t], v_is_high, noise_buys[:, t])

            prior_beliefs[:, t] = belief
            prior_values[:, t] = belief * self.v_high + (1.0 - belief) * self.v_low
            bids[:, t] = bid
            asks[:, t] = ask
            mids[:, t] = 0.5 * (bid + ask)
            transaction_prices[:, t] = np.where(buys, ask, bid)
            directions[:, t] = np.where(buys, 1.0, -1.0)
            profits[:, t] = np.where(
                informed[:, t], np.where(buys, v - ask, bid - v), 0.0
            )

            belief = np.where(buys, belief * buy_h / p_buy, belief * buy_l / p_sell)
            belief = np.clip(belief, _BELIEF_FLOOR, 1.0 - _BELIEF_FLOOR)
            beliefs[:, t] = belief
            post_values[:, t] = belief * self.v_high + (1.0 - belief) * self.v_low

        return GMPaths(
            fundamentals=v,
            v_is_high=v_is_high,
            prior_beliefs=prior_beliefs,
            beliefs=beliefs,
            bids=bids,
            asks=asks,
            mids=mids,
            prior_values=prior_values,
            post_values=post_values,
            transaction_prices=transaction_prices,
            directions=directions,
            informed_mask=informed,
            profits=profits,
        )
