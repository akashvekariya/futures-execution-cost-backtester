"""Seeded regression test: any change to the generator's output must be deliberate."""

from __future__ import annotations

from typing import Any

from edgecosts.market.continuous import roll_gaps
from edgecosts.market.generator import MarketData
from tests.golden_utils import check_golden


def market_summary(market: MarketData) -> dict[str, Any]:
    bars = market.bars
    spread = (bars["ask"] - bars["bid"]).round().astype(int)  # tick size is 1.0
    return {
        "rows": len(bars),
        "contracts": sorted(bars["contract"].astype(str).unique().tolist()),
        "sum_bid": float(bars["bid"].sum()),
        "sum_ask": float(bars["ask"].sum()),
        "sum_high_minus_low": float((bars["high"] - bars["low"]).sum()),
        "sum_volume": int(bars["volume"].sum()),
        "sum_buy_volume": int(bars["buy_volume"].sum()),
        "sum_trades": int(bars["trades"].sum()),
        "sum_depth": int(bars["bid_size"].sum() + bars["ask_size"].sum()),
        "spread_hist": {str(k): int(v) for k, v in spread.value_counts().sort_index().items()},
        "first_bids": bars["bid"].head(5).tolist(),
        "last_asks": bars["ask"].tail(5).tolist(),
        "event_sessions": market.events["session"].tolist(),
        "roll_gaps": roll_gaps(bars)["gap"].tolist(),
        "regimes": market.sessions["regime"].tolist(),
    }


def test_small_market_matches_golden(small_market: MarketData) -> None:
    check_golden("market_small", market_summary(small_market))
