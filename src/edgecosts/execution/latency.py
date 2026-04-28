"""Latency between the signal (bar close) and the order reaching the exchange.

With bar data the arrival time usually falls inside a later bar, whose
intra-bar path we do not observe. For a latency of ``L`` and bar length
``D``, write ``L = k * D + f * D`` with ``0 <= f < 1``. The order meets the
quotes of bar ``t + k`` with probability ``1 - f`` and of bar ``t + k + 1``
with probability ``f`` (seeded). In expectation the price drift that
happens during the delay is charged linearly in ``L``, and prices stay on the
tick grid. Arrivals never leave the session: an order sent on the last bars
meets the closing quotes.

Marketable orders simply execute at their arrival quotes. Resting orders are
different: the order must not be filled by prints that happened before it
arrived. For those models the *target path* is delayed instead, so an order
joins the queue at its arrival bar and only later bars can fill it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from edgecosts.execution.base import FillModel, Fills, FloatArray, MarketView


def arrival_index(market: MarketView, latency_ms: float, seed: int) -> np.ndarray:
    """Row whose quotes an order sent at the close of each bar will meet."""
    if latency_ms < 0:
        raise ValueError("latency must be non-negative")
    n = len(market)
    bar_ms = market.bar_seconds * 1000.0
    whole, frac = divmod(latency_ms / bar_ms, 1.0)
    rng = np.random.default_rng(seed)
    extra = (rng.random(n) < frac).astype(np.int64)
    idx = np.arange(n) + int(whole) + extra
    last_of_session = _session_last_row(market)
    return np.asarray(np.minimum(idx, last_of_session))


def delay_target(target: FloatArray, arrival: np.ndarray) -> FloatArray:
    """Target as seen by the exchange: at bar ``i``, the last decision that has arrived.

    ``arrival`` must be non-decreasing (it is, by construction). Bars before the
    first arrival of a session keep the previous decision, which is flat at the open.
    """
    n = target.shape[0]
    latest = np.searchsorted(arrival, np.arange(n), side="right") - 1
    delayed = np.where(latest >= 0, target[np.clip(latest, 0, None)], 0.0)
    return np.asarray(delayed, dtype=float)


def _session_last_row(market: MarketView) -> np.ndarray:
    ends = np.flatnonzero(market.session_end)
    starts = np.concatenate([[0], ends[:-1] + 1])
    return np.repeat(ends, ends - starts + 1)


@dataclass(frozen=True)
class LatencyFill:
    """Wrap any fill model so its orders meet the market ``latency_ms`` later."""

    inner: FillModel
    latency_ms: float
    seed: int = 0

    @property
    def name(self) -> str:
        return f"{self.inner.name}+{self.latency_ms:g}ms"

    @property
    def rests_orders(self) -> bool:
        return self.inner.rests_orders

    def fill(self, market: MarketView, target: FloatArray) -> Fills:
        if self.latency_ms == 0:
            return self.inner.fill(market, target)
        arrival = arrival_index(market, self.latency_ms, self.seed)
        if self.inner.rests_orders:
            return self.inner.fill(market, delay_target(np.asarray(target, float), arrival))
        return self.inner.fill(market.take(arrival), target)
