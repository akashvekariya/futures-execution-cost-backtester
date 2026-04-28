from __future__ import annotations

import numpy as np
import pytest

from edgecosts.execution.maker import MakerFill
from tests.execution.helpers import TICK, make_market


def maker(**kw: object) -> MakerFill:
    base: dict[str, object] = {
        "fee_per_contract": 1.0,
        "touch_volume_share": 0.5,
        "queue_cancel_rate": 0.0,
        "timeout_bars": 5,
    }
    base.update(kw)
    return MakerFill(**base)  # type: ignore[arg-type]


def test_fill_when_price_trades_through() -> None:
    # bid stays 100, bar 2 prints 99.75 on 5 lots of selling: our 1-lot bid at 100 fills
    lows = [100, 100.25, 99.75, 100, 100, 100]
    m = make_market([100] * 6, low=lows, sell_volume=[0, 0, 5, 0, 0, 0])
    fills = maker().fill(m, np.array([1.0, 1, 1, 1, 1, 0]))
    assert fills.qty[2] == 1
    assert fills.price[2] == 100.0
    assert fills.passive[2]
    assert fills.stats.passive_fills == 1


def test_queue_must_clear_before_touch_fills() -> None:
    # 10 lots ahead; each bar trades 0.5 * 20 = 10 lots at our price
    m = make_market([100] * 6, size=10, sell_volume=20)
    fills = maker().fill(m, np.array([1.0, 1, 1, 1, 1, 0]))
    assert fills.qty[1] == 0  # bar 1 only clears the queue ahead
    assert fills.qty[2] == 1  # bar 2 reaches us
    assert fills.price[2] == 100.0


def test_bigger_queue_fills_later() -> None:
    target = np.array([1.0] * 7 + [0.0])
    fast = maker(timeout_bars=10).fill(make_market([100] * 8, size=10), target)
    slow = maker(timeout_bars=10).fill(make_market([100] * 8, size=40), target)
    assert np.argmax(fast.qty != 0) < np.argmax(slow.qty != 0)


def test_entry_times_out_and_is_not_retried() -> None:
    # nobody ever sells down to our bid
    m = make_market([100] * 12, low=[100] + [100.25] * 11, sell_volume=0)
    fills = maker(reprice=False).fill(m, np.ones(12))
    assert fills.n_fills == 0
    assert fills.stats.timeouts == 1
    assert fills.stats.orders == 1  # skipped until the target changes


def test_exit_timeout_crosses_the_spread() -> None:
    bids = [100.0] * 10
    lows = [100, 99.75] + [100] * 8
    m = make_market(bids, low=lows, high=[100.25] * 10, buy_volume=0)
    target = np.array([1.0, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    fills = maker(timeout_bars=3).fill(m, target)
    assert fills.qty[1] == 1
    assert fills.passive[1]
    exit_bar = int(np.flatnonzero(fills.qty == -1)[0])
    assert not fills.passive[exit_bar]
    assert fills.price[exit_bar] < 100.0  # sold at the bid minus impact
    assert fills.stats.crossed == 1


def test_exit_timeout_cancel_leaves_position_to_session_end() -> None:
    m = make_market([100.0] * 10, low=[100, 99.75] + [100] * 8, high=[100.25] * 10, buy_volume=0)
    target = np.array([1.0, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    fills = maker(timeout_bars=3, exit_timeout_action="cancel").fill(m, target)
    assert fills.stats.crossed == 0
    assert fills.qty[-1] == -1  # flattened by force on the last bar
    assert fills.stats.forced_flatten == 1


def test_reprice_rejoins_at_the_new_touch() -> None:
    bids = [100.0, 100.25, 100.5, 100.5, 100.5, 100.5]
    lows = [100.0, 100.25, 100.5, 100.25, 100.5, 100.5]
    m = make_market(bids, low=lows, sell_volume=[0, 0, 0, 5, 0, 0])
    fills = maker(timeout_bars=10).fill(m, np.array([1.0, 1, 1, 1, 1, 0]))
    assert fills.stats.cancels >= 2  # two cancel-and-replace steps up the book
    assert fills.qty[3] == 1
    assert fills.price[3] == 100.5


def test_no_reprice_means_no_fill_when_price_runs_away() -> None:
    bids = [100.0, 100.25, 100.5, 100.75, 101.0, 101.0]
    m = make_market(bids, sell_volume=0)
    fills = maker(reprice=False, timeout_bars=10).fill(m, np.array([1.0, 1, 1, 1, 1, 0]))
    assert fills.n_fills == 0


def test_target_change_cancels_working_order() -> None:
    m = make_market([100] * 6, low=[100.25] * 6, high=[100.25] * 6, sell_volume=0, buy_volume=0)
    fills = maker().fill(m, np.array([1.0, -1.0, -1.0, -1.0, -1.0, 0.0]))
    assert fills.stats.cancels >= 1
    assert fills.stats.orders == 2


def test_forced_flatten_at_session_end() -> None:
    m = make_market([100] * 6, low=[100, 99.75, 100, 100, 99.75, 100], session=[0, 0, 0, 1, 1, 1])
    fills = maker().fill(m, np.array([1.0, 1, 1, 1, 1, 1]))
    assert fills.position[2] == 0
    assert fills.position[-1] == 0
    assert fills.stats.forced_flatten == 2
    assert fills.price[2] == pytest.approx(100.0 - 0.5 * TICK * np.sqrt(1 / 10))


def test_sell_side_mirrors_buy_side() -> None:
    highs = [100.25, 100.25, 100.5, 100.25, 100.25, 100.25]
    m = make_market([100] * 6, high=highs, buy_volume=[0, 0, 5, 0, 0, 0])
    fills = maker().fill(m, np.array([-1.0, -1, -1, -1, -1, 0]))
    assert fills.qty[2] == -1
    assert fills.price[2] == 100.25  # rested at the ask


def test_large_order_needs_volume_even_on_trade_through() -> None:
    lows = [100, 99.75, 99.75, 99.75, 99.75, 100]
    m = make_market([100] * 6, low=lows, sell_volume=[0, 20, 20, 20, 20, 0])
    small = maker(timeout_bars=10).fill(m, np.array([1.0, 1, 1, 1, 1, 0]))
    big = maker(timeout_bars=10).fill(m, np.array([50.0, 50, 50, 50, 50, 0]))
    assert small.qty[1] == 1  # one print through us is plenty for one lot
    assert big.qty[1] == 0
    assert big.qty[3] == 50  # 20 + 20 + 20 lots of selling reach the 50-lot order


def test_delayed_resting_order_ignores_prints_before_it_arrived() -> None:
    from edgecosts.execution.latency import LatencyFill

    # decision at bar 0, arrives in bar 1 (10 s latency); bar 1 itself dipped to 99.0
    # *before* the order joined at its 100.0 close bid; nothing trades lower afterwards
    lows = [100.0, 99.0, 100.0, 100.0, 100.0, 100.0]
    m = make_market([100.0] * 6, low=lows, sell_volume=[0, 50, 0, 0, 0, 0])
    fills = LatencyFill(maker(timeout_bars=10), latency_ms=10_000).fill(m, np.ones(6))
    assert fills.stats.passive_fills == 0
