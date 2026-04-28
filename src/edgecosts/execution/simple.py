"""Immediate-fill models: naive (mid or last, no costs) and taker (spread, impact, fees)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from edgecosts.execution.base import Fills, FillStats, FloatArray, MarketView, target_trades


def taker_price(market: MarketView, qty: FloatArray, impact_coef_ticks: float) -> FloatArray:
    """Average fill price of a marketable order: the far touch plus square-root impact.

    ``impact = coef * tick * sqrt(|qty| / displayed depth on the side we take)``.
    Buys pay at least the ask and sells receive at most the bid.
    """
    depth = np.where(qty > 0, market.ask_size, market.bid_size)
    impact = impact_coef_ticks * market.tick_size * np.sqrt(np.abs(qty) / np.maximum(depth, 1.0))
    price = np.where(qty > 0, market.ask + impact, market.bid - impact)
    return np.asarray(np.where(qty != 0, price, np.nan))


def _fills(qty: FloatArray, price: FloatArray, fee_per_contract: float) -> Fills:
    n = int(np.count_nonzero(qty))
    return Fills(
        qty=qty,
        price=np.where(qty != 0, price, np.nan),
        fee=np.abs(qty) * fee_per_contract,
        passive=np.zeros(qty.shape[0], dtype=bool),
        stats=FillStats(orders=n, fills=n),
    )


@dataclass(frozen=True)
class NaiveFill:
    """The backtest most people run: fill at the signal bar's mid (or last), no costs."""

    price_field: Literal["mid", "last"] = "mid"
    fee_per_contract: float = 0.0

    @property
    def name(self) -> str:
        return f"naive_{self.price_field}"

    @property
    def rests_orders(self) -> bool:
        return False

    def fill(self, market: MarketView, target: FloatArray) -> Fills:
        qty = target_trades(market, target)
        price = market.mid if self.price_field == "mid" else market.last
        return _fills(qty, price, self.fee_per_contract)


@dataclass(frozen=True)
class TakerFill:
    """Cross the spread on every order: half spread, square-root impact and fees."""

    fee_per_contract: float
    impact_coef_ticks: float = 0.5

    @property
    def name(self) -> str:
        return "taker"

    @property
    def rests_orders(self) -> bool:
        return False

    def fill(self, market: MarketView, target: FloatArray) -> Fills:
        qty = target_trades(market, target)
        return _fills(qty, taker_price(market, qty, self.impact_coef_ticks), self.fee_per_contract)
