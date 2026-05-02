"""Adverse selection must emerge from the generated data, not from a fudge factor."""

from __future__ import annotations

import numpy as np
import pytest

from edgecosts.config import Settings
from edgecosts.execution import MarketView, build_fill_model
from edgecosts.market.continuous import active_bars
from edgecosts.market.generator import MarketData


@pytest.fixture(scope="module")
def view(medium_market: MarketData, medium_settings: Settings) -> MarketView:
    return MarketView.from_bars(
        active_bars(medium_market.bars),
        medium_settings.contract.tick_size,
        medium_settings.session.bar_seconds,
    )


def markout(
    view: MarketView, idx: np.ndarray, side: np.ndarray, price: np.ndarray, k: int
) -> float:
    keep = idx + k < len(view)
    move = side[keep] * (view.mid[idx[keep] + k] - price[keep]) / view.tick_size
    return float(move.mean())


def test_passive_fills_are_adversely_selected(view: MarketView, medium_settings: Settings) -> None:
    # orders unrelated to the flow: long and short in alternating 10-minute blocks
    target = np.where((np.arange(len(view)) // 60) % 2 == 0, 1.0, -1.0)
    fills = build_fill_model(medium_settings, "maker", latency_ms=0).fill(view, target)
    idx = np.flatnonzero(fills.passive & (fills.qty != 0))
    side = np.sign(fills.qty[idx])
    half_spread = float(np.mean((view.ask - view.bid)[idx]) / view.tick_size / 2)
    realised = markout(view, idx, side, fills.price[idx], k=1)
    # joining the bid "should" earn half the spread; conditional on filling it loses money
    assert half_spread > 0.4
    assert realised < 0
    assert half_spread - realised > 0.5


def test_taker_pays_about_half_the_spread(view: MarketView, medium_settings: Settings) -> None:
    target = np.where((np.arange(len(view)) // 60) % 2 == 0, 1.0, -1.0)
    fills = build_fill_model(medium_settings, "taker", latency_ms=0).fill(view, target)
    idx = np.flatnonzero(fills.qty != 0)
    side = np.sign(fills.qty[idx])
    cost = -markout(view, idx, side, fills.price[idx], k=0)
    half_spread = float(np.mean((view.ask - view.bid)[idx]) / view.tick_size / 2)
    # half the spread plus a little square-root impact, nothing more
    assert half_spread < cost < half_spread + 0.15


def test_markouts_helper_matches_manual(view: MarketView, medium_settings: Settings) -> None:
    from edgecosts.execution.markouts import markouts

    target = np.where((np.arange(len(view)) // 60) % 2 == 0, 1.0, -1.0)
    fills = build_fill_model(medium_settings, "maker", latency_ms=0).fill(view, target)
    curve = markouts(view, fills, [1, 30], passive=True)
    assert curve[0] < 0  # adversely selected one bar after the fill
    taker = build_fill_model(medium_settings, "taker", latency_ms=0).fill(view, target)
    t_curve = markouts(view, taker, [0, 1], passive=False)
    assert t_curve[0] < -0.4  # a taker starts half a spread under water
    assert np.isnan(markouts(view, fills, [len(view)], passive=None)[0])
