"""Property-based tests: invariants that must hold for *any* market and target path."""

from __future__ import annotations

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from edgecosts.execution.base import FillModel, Fills, MarketView
from edgecosts.execution.latency import LatencyFill, arrival_index
from edgecosts.execution.maker import MakerFill
from edgecosts.execution.simple import NaiveFill, TakerFill

TICK = 0.25


@st.composite
def market_and_target(draw: st.DrawFn) -> tuple[MarketView, np.ndarray]:
    n_sessions = draw(st.integers(1, 3))
    per = draw(st.integers(2, 30))
    n = n_sessions * per

    def ints(lo: int, hi: int) -> np.ndarray:
        return draw(arrays(np.int64, n, elements=st.integers(lo, hi)))

    bid_ticks = 20_000 + np.cumsum(ints(-2, 2))
    spread = ints(1, 3)
    bid = bid_ticks * TICK
    ask = bid + spread * TICK
    market = MarketView(
        bid=bid,
        ask=ask,
        bid_size=ints(1, 60).astype(float),
        ask_size=ints(1, 60).astype(float),
        high=ask + ints(0, 2) * TICK,
        low=bid - ints(0, 2) * TICK,
        last=np.where(ints(0, 1) == 1, ask, bid),
        buy_volume=ints(0, 80).astype(float),
        sell_volume=ints(0, 80).astype(float),
        session=np.repeat(np.arange(n_sessions), per),
        tick_size=TICK,
        bar_seconds=10,
    )
    target = ints(-3, 3).astype(float)
    return market, target


def models() -> st.SearchStrategy[FillModel]:
    maker = st.builds(
        MakerFill,
        fee_per_contract=st.floats(0, 5),
        touch_volume_share=st.floats(0.05, 1.0),
        queue_cancel_rate=st.floats(0, 0.5),
        timeout_bars=st.integers(1, 10),
        reprice=st.booleans(),
        exit_timeout_action=st.sampled_from(["cross", "cancel"]),
    )
    taker = st.builds(
        TakerFill, fee_per_contract=st.floats(0, 5), impact_coef_ticks=st.floats(0, 3)
    )
    naive = st.sampled_from([NaiveFill("mid"), NaiveFill("last")])
    base = st.one_of(maker, taker, naive)
    delayed = st.builds(
        LatencyFill, inner=base, latency_ms=st.floats(0, 40_000), seed=st.integers(0, 9)
    )
    return st.one_of(base, delayed)


def assert_accounting(market: MarketView, target: np.ndarray, fills: Fills) -> None:
    pos = fills.position
    # position equals the running sum of fills, and every session ends flat
    assert np.allclose(pos, np.cumsum(fills.qty))
    assert np.allclose(pos[market.session_end], 0.0)
    # positions never overshoot what the strategy asked for
    assert np.all(np.abs(pos) <= np.max(np.abs(target), initial=0) + 1e-9)
    # costs are never negative and there is a price for every fill
    assert np.all(fills.fee >= 0)
    assert not np.any(np.isnan(fills.price[fills.qty != 0]))


@settings(max_examples=150, deadline=None)
@given(data=market_and_target(), model=models())
def test_accounting_invariants_hold_for_every_model(
    data: tuple[MarketView, np.ndarray], model: FillModel
) -> None:
    market, target = data
    assert_accounting(market, target, model.fill(market, target))


@settings(max_examples=150, deadline=None)
@given(data=market_and_target(), fee=st.floats(0, 5), coef=st.floats(0, 3))
def test_taker_fills_never_better_than_touch(
    data: tuple[MarketView, np.ndarray], fee: float, coef: float
) -> None:
    market, target = data
    fills = TakerFill(fee, coef).fill(market, target)
    buys, sells = fills.qty > 0, fills.qty < 0
    assert np.all(fills.price[buys] >= market.ask[buys])
    assert np.all(fills.price[sells] <= market.bid[sells])
    # crossing the spread always costs money relative to the mid
    signed_cost = (fills.price - market.mid) * np.sign(fills.qty)
    assert np.all(signed_cost[fills.qty != 0] > 0)


@settings(max_examples=100, deadline=None)
@given(data=market_and_target(), latency=st.floats(0, 40_000), seed=st.integers(0, 9))
def test_delayed_taker_never_better_than_touch_at_arrival(
    data: tuple[MarketView, np.ndarray], latency: float, seed: int
) -> None:
    market, target = data
    fills = LatencyFill(TakerFill(1.0), latency, seed).fill(market, target)
    arrive = arrival_index(market, latency, seed)
    buys, sells = fills.qty > 0, fills.qty < 0
    assert np.all(fills.price[buys] >= market.ask[arrive][buys])
    assert np.all(fills.price[sells] <= market.bid[arrive][sells])


@settings(max_examples=200, deadline=None)
@given(
    data=market_and_target(),
    share=st.floats(0.05, 1.0),
    cancel=st.floats(0, 0.5),
    timeout=st.integers(1, 10),
    reprice=st.booleans(),
)
def test_maker_fills_only_when_price_trades_at_or_through(
    data: tuple[MarketView, np.ndarray],
    share: float,
    cancel: float,
    timeout: int,
    reprice: bool,
) -> None:
    market, target = data
    model = MakerFill(
        fee_per_contract=1.0,
        touch_volume_share=share,
        queue_cancel_rate=cancel,
        timeout_bars=timeout,
        reprice=reprice,
    )
    fills = model.fill(market, target)
    passive = fills.passive & (fills.qty != 0)
    buys, sells = passive & (fills.qty > 0), passive & (fills.qty < 0)
    assert np.all(market.low[buys] <= fills.price[buys])
    assert np.all(market.high[sells] >= fills.price[sells])
    # a passive price is always on the tick grid (it was a quote when we joined)
    ticks = fills.price[passive] / TICK
    assert np.allclose(ticks, np.round(ticks))
    # note: a passive buy CAN end up above the new ask when the price gaps through it;
    # that is adverse selection, not a bug, so it is deliberately not asserted against
    aggressive = (fills.qty != 0) & ~fills.passive
    a_buy, a_sell = aggressive & (fills.qty > 0), aggressive & (fills.qty < 0)
    assert np.all(fills.price[a_buy] >= market.ask[a_buy])
    assert np.all(fills.price[a_sell] <= market.bid[a_sell])


@settings(max_examples=100, deadline=None)
@given(data=market_and_target(), latency=st.floats(0, 40_000), seed=st.integers(0, 9))
def test_arrival_index_stays_in_session_and_never_goes_back(
    data: tuple[MarketView, np.ndarray], latency: float, seed: int
) -> None:
    market, _ = data
    idx = arrival_index(market, latency, seed)
    rows = np.arange(len(market))
    assert np.all(idx >= rows)
    assert np.all(market.session[idx] == market.session)
    assert np.all(np.diff(idx)[market.session[1:] == market.session[:-1]] >= -1)
