"""Latency between the signal (bar close) and the order reaching the exchange.

With bar data the arrival time usually falls inside a later bar, whose
intra-bar path we do not observe. For a latency of ``L`` and bar length
``D``, write ``L = k * D + f * D`` with ``0 <= f < 1``. The order meets the
quotes of bar ``t + k`` with probability ``1 - f`` and of bar ``t + k + 1``
with probability ``f`` (seeded). In expectation the price drift that
happens during the delay is charged linearly in ``L``, and prices stay on the
tick grid. Arrivals never leave the session: an order sent on the last bars
meets the closing quotes.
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

    def fill(self, market: MarketView, target: FloatArray) -> Fills:
        if self.latency_ms == 0:
            return self.inner.fill(market, target)
        delayed = market.take(arrival_index(market, self.latency_ms, self.seed))
        return self.inner.fill(delayed, target)
