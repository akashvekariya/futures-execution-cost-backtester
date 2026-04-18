"""Tiny hand-built markets for exact fill-model tests."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from edgecosts.execution.base import MarketView

TICK = 0.25


def make_market(
    bid: Sequence[float],
    *,
    spread_ticks: int | Sequence[int] = 1,
    low: Sequence[float] | None = None,
    high: Sequence[float] | None = None,
    size: float = 10.0,
    buy_volume: float | Sequence[float] = 20.0,
    sell_volume: float | Sequence[float] = 20.0,
    session: Sequence[int] | None = None,
    bar_seconds: int = 10,
) -> MarketView:
    b = np.asarray(bid, dtype=float)
    n = b.shape[0]
    a = b + np.broadcast_to(np.asarray(spread_ticks, dtype=float), (n,)) * TICK
    return MarketView(
        bid=b,
        ask=a,
        bid_size=np.full(n, size),
        ask_size=np.full(n, size),
        high=np.asarray(high, dtype=float) if high is not None else a.copy(),
        low=np.asarray(low, dtype=float) if low is not None else b.copy(),
        last=b.copy(),
        buy_volume=np.broadcast_to(np.asarray(buy_volume, dtype=float), (n,)).copy(),
        sell_volume=np.broadcast_to(np.asarray(sell_volume, dtype=float), (n,)).copy(),
        session=np.asarray(session if session is not None else np.zeros(n, dtype=int)),
        tick_size=TICK,
        bar_seconds=bar_seconds,
    )
