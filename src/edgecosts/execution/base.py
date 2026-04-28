"""Shared types for fill models.

A fill model turns a *target position path* (decided at each bar close from
data up to that bar) into actual fills: quantity, price and fees per bar.
Every model returns the same ``Fills`` structure, which feeds
``vbt.Portfolio.from_orders`` directly (see ``edgecosts.backtest.engine``).

Conventions:

* ``target[t]`` is the desired position after bar ``t`` closes;
* every session ends flat: the model forces a flatten on the last bar;
* at most one fill per bar, so the fill arrays line up with the bar index.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
import pandas as pd

FloatArray = np.ndarray


@dataclass(frozen=True)
class MarketView:
    """Numpy view of one contract's bars, aligned by bar index."""

    bid: FloatArray
    ask: FloatArray
    bid_size: FloatArray
    ask_size: FloatArray
    high: FloatArray
    low: FloatArray
    last: FloatArray
    buy_volume: FloatArray
    sell_volume: FloatArray
    session: np.ndarray
    tick_size: float
    bar_seconds: int
    session_end: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        n = self.bid.shape[0]
        for name in ("ask", "bid_size", "ask_size", "high", "low", "last", "session"):
            if getattr(self, name).shape[0] != n:
                raise ValueError(f"{name} has a different length from bid")
        end = np.ones(n, dtype=bool)
        if n > 1:
            end[:-1] = self.session[1:] != self.session[:-1]
        object.__setattr__(self, "session_end", end)

    def __len__(self) -> int:
        return int(self.bid.shape[0])

    @property
    def mid(self) -> FloatArray:
        return np.asarray((self.bid + self.ask) / 2.0)

    @classmethod
    def from_bars(cls, bars: pd.DataFrame, tick_size: float, bar_seconds: int) -> MarketView:
        """Build from one contract's bars (for example ``active_bars(market.bars)``)."""

        def col(name: str) -> FloatArray:
            return bars[name].to_numpy(dtype=float)

        return cls(
            bid=col("bid"),
            ask=col("ask"),
            bid_size=col("bid_size"),
            ask_size=col("ask_size"),
            high=col("high"),
            low=col("low"),
            last=col("last"),
            buy_volume=col("buy_volume"),
            sell_volume=col("sell_volume"),
            session=bars["session"].to_numpy(),
            tick_size=tick_size,
            bar_seconds=bar_seconds,
        )

    def take(self, idx: np.ndarray) -> MarketView:
        """Rows re-indexed by ``idx`` (sessions stay those of the original rows)."""
        return MarketView(
            bid=self.bid[idx],
            ask=self.ask[idx],
            bid_size=self.bid_size[idx],
            ask_size=self.ask_size[idx],
            high=self.high[idx],
            low=self.low[idx],
            last=self.last[idx],
            buy_volume=self.buy_volume[idx],
            sell_volume=self.sell_volume[idx],
            session=self.session,
            tick_size=self.tick_size,
            bar_seconds=self.bar_seconds,
        )


@dataclass(frozen=True)
class FillStats:
    orders: int = 0
    fills: int = 0
    passive_fills: int = 0
    cancels: int = 0
    timeouts: int = 0
    crossed: int = 0
    forced_flatten: int = 0


@dataclass(frozen=True)
class Fills:
    """Per-bar fills. ``qty`` is signed contracts (0 = no fill); ``price`` is NaN without a fill."""

    qty: FloatArray
    price: FloatArray
    fee: FloatArray
    passive: np.ndarray
    stats: FillStats = FillStats()

    def __post_init__(self) -> None:
        if np.any(self.fee < 0):
            raise ValueError("fees can never be negative")
        filled = self.qty != 0
        if np.any(np.isnan(self.price[filled])):
            raise ValueError("every fill needs a price")

    @property
    def position(self) -> FloatArray:
        return np.asarray(np.cumsum(self.qty))

    @property
    def vbt_size(self) -> FloatArray:
        """Sizes for ``Portfolio.from_orders``: NaN means no order on that bar."""
        return np.where(self.qty != 0, self.qty, np.nan)

    @property
    def n_fills(self) -> int:
        return int(np.count_nonzero(self.qty))


class FillModel(Protocol):
    """Anything that can turn a target position path into fills."""

    @property
    def name(self) -> str: ...

    @property
    def rests_orders(self) -> bool:
        """True if orders wait in the book (so latency delays the target, not the quotes)."""
        ...

    def fill(self, market: MarketView, target: FloatArray) -> Fills: ...


def effective_target(market: MarketView, target: FloatArray) -> FloatArray:
    """Target with the last bar of every session forced flat."""
    if target.shape[0] != len(market):
        raise ValueError("target and market must have the same length")
    if not np.all(np.isfinite(target)):
        raise ValueError("target must be finite")
    return np.where(market.session_end, 0.0, target.astype(float))


def target_trades(market: MarketView, target: FloatArray) -> FloatArray:
    """Orders implied by a target path when every order fills immediately."""
    eff = effective_target(market, target)
    return np.asarray(np.diff(eff, prepend=0.0))
