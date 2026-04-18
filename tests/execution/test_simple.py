from __future__ import annotations

import numpy as np
import pytest

from edgecosts.execution.base import Fills, effective_target, target_trades
from edgecosts.execution.simple import NaiveFill, TakerFill, taker_price
from tests.execution.helpers import TICK, make_market


def test_session_end_is_forced_flat() -> None:
    m = make_market([100, 100, 100, 100], session=[0, 0, 1, 1])
    target = np.array([1.0, 1.0, -1.0, -1.0])
    assert effective_target(m, target).tolist() == [1, 0, -1, 0]
    assert target_trades(m, target).tolist() == [1, -1, -1, 1]


def test_target_validation() -> None:
    m = make_market([100, 100])
    with pytest.raises(ValueError, match="same length"):
        effective_target(m, np.zeros(3))
    with pytest.raises(ValueError, match="finite"):
        effective_target(m, np.array([np.nan, 0.0]))


def test_naive_fills_at_mid_without_costs() -> None:
    m = make_market([100.0, 100.5, 101.0, 101.0])
    fills = NaiveFill("mid").fill(m, np.array([0.0, 1.0, 1.0, 0.0]))
    assert fills.qty.tolist() == [0, 1, 0, -1]
    assert fills.price[1] == pytest.approx(100.5 + TICK / 2)
    assert fills.fee.sum() == 0
    assert fills.position[-1] == 0


def test_naive_last_uses_last_trade() -> None:
    m = make_market([100.0, 100.5, 101.0])
    fills = NaiveFill("last").fill(m, np.array([0.0, 1.0, 0.0]))
    assert fills.price[1] == 100.5
    assert NaiveFill("last").name == "naive_last"


def test_taker_pays_spread_impact_and_fees() -> None:
    m = make_market([100.0, 100.0, 100.0], size=100.0)
    fills = TakerFill(fee_per_contract=1.4, impact_coef_ticks=0.5).fill(
        m, np.array([4.0, 0.0, 0.0])
    )
    impact = 0.5 * TICK * np.sqrt(4 / 100)
    assert fills.price[0] == pytest.approx(100.0 + TICK + impact)
    assert fills.price[1] == pytest.approx(100.0 - impact)
    assert fills.fee[0] == pytest.approx(4 * 1.4)
    assert fills.n_fills == 2


def test_taker_impact_grows_with_size_relative_to_depth() -> None:
    m = make_market([100.0] * 3, size=10.0)
    small = taker_price(m, np.array([1.0, 0, 0]), 0.5)[0]
    big = taker_price(m, np.array([40.0, 0, 0]), 0.5)[0]
    assert big > small > m.ask[0]
    assert np.isnan(taker_price(m, np.array([0.0, 0, 0]), 0.5)[0])


def test_fills_reject_negative_fees_and_missing_prices() -> None:
    qty = np.array([1.0, 0.0])
    with pytest.raises(ValueError, match="negative"):
        Fills(qty, np.array([1.0, np.nan]), np.array([-1.0, 0.0]), np.zeros(2, dtype=bool))
    with pytest.raises(ValueError, match="price"):
        Fills(qty, np.array([np.nan, np.nan]), np.zeros(2), np.zeros(2, dtype=bool))


def test_vbt_size_marks_missing_orders_nan() -> None:
    m = make_market([100.0, 100.0, 100.0])
    fills = TakerFill(1.0).fill(m, np.array([1.0, 1.0, 0.0]))
    assert np.isnan(fills.vbt_size[1])
    assert fills.vbt_size[0] == 1.0


def test_market_view_length_check() -> None:
    m = make_market([100.0, 100.0])
    with pytest.raises(ValueError, match="length"):
        type(m)(
            bid=m.bid,
            ask=m.ask[:1],
            bid_size=m.bid_size,
            ask_size=m.ask_size,
            high=m.high,
            low=m.low,
            last=m.last,
            buy_volume=m.buy_volume,
            sell_volume=m.sell_volume,
            session=m.session,
            tick_size=TICK,
            bar_seconds=10,
        )
