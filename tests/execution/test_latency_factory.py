from __future__ import annotations

import numpy as np
import pytest

from edgecosts.config import Settings
from edgecosts.execution import (
    LatencyFill,
    MakerFill,
    MarketView,
    NaiveFill,
    TakerFill,
    build_fill_model,
    fee_per_contract,
    standard_models,
)
from edgecosts.execution.latency import arrival_index
from edgecosts.market.continuous import active_bars
from edgecosts.market.generator import MarketData
from tests.execution.helpers import make_market


def test_whole_bar_latency_shifts_exactly() -> None:
    m = make_market([100.0 + i for i in range(6)], session=[0, 0, 0, 0, 1, 1])
    idx = arrival_index(m, latency_ms=20_000, seed=0)  # two 10 s bars
    assert idx.tolist() == [2, 3, 3, 3, 5, 5]  # clipped at each session's last bar


def test_fractional_latency_mixes_two_bars() -> None:
    m = make_market([100.0] * 10_000)
    idx = arrival_index(m, latency_ms=2_500, seed=1)  # a quarter of a bar
    extra = idx - np.arange(10_000)
    assert set(np.unique(extra[:-1])) == {0, 1}
    assert extra[:-1].mean() == pytest.approx(0.25, abs=0.02)


def test_negative_latency_rejected() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        arrival_index(make_market([100.0, 100.0]), -1.0, 0)


def test_latency_fill_uses_later_quotes() -> None:
    m = make_market([100.0, 101.0, 102.0, 103.0])
    target = np.array([1.0, 1.0, 1.0, 0.0])
    instant = TakerFill(0.0, 0.0).fill(m, target)
    delayed = LatencyFill(TakerFill(0.0, 0.0), 10_000).fill(m, target)
    assert delayed.price[0] == m.ask[1]  # bought at the next bar's ask
    assert instant.price[0] == m.ask[0]
    assert LatencyFill(TakerFill(0.0), 10_000).name == "taker+10000ms"
    zero = LatencyFill(TakerFill(0.0, 0.0), 0.0).fill(m, target)
    assert np.array_equal(zero.price, instant.price, equal_nan=True)


def test_latency_cost_grows_on_generated_data(
    medium_market: MarketData, medium_settings: Settings
) -> None:
    """Trading on a real signal pays more the later it arrives (the alpha decays meanwhile)."""
    act = active_bars(medium_market.bars)
    view = MarketView.from_bars(act, medium_settings.contract.tick_size, 10)
    flow = medium_market.truth["informed_flow"].to_numpy()  # an oracle signal, for the test
    target = np.where(np.abs(flow) > 1.0, np.sign(flow), 0.0)
    slippage = []
    for latency in (0.0, 30_000.0, 120_000.0):
        fills = build_fill_model(medium_settings, "taker", latency_ms=latency).fill(view, target)
        traded = fills.qty != 0
        slip = np.sign(fills.qty[traded]) * (fills.price[traded] - view.mid[traded])
        slippage.append(float(slip.mean()))
    assert slippage[0] < slippage[1] < slippage[2]


def test_factory_kinds(default_settings: Settings) -> None:
    assert isinstance(build_fill_model(default_settings, "naive"), NaiveFill)
    assert build_fill_model(default_settings, "naive_last").name == "naive_last"
    assert isinstance(build_fill_model(default_settings, "taker", latency_ms=0), TakerFill)
    assert isinstance(build_fill_model(default_settings, "maker", latency_ms=0), MakerFill)
    wrapped = build_fill_model(default_settings, "taker")
    assert isinstance(wrapped, LatencyFill)
    assert wrapped.latency_ms == default_settings.execution.latency_ms
    with pytest.raises(ValueError, match="unknown"):
        build_fill_model(default_settings, "vwap")  # type: ignore[arg-type]


def test_fees(default_settings: Settings) -> None:
    assert fee_per_contract(default_settings) == pytest.approx(1.40)
    assert fee_per_contract(default_settings, 2.0) == pytest.approx(2.80)
    with pytest.raises(ValueError, match="non-negative"):
        fee_per_contract(default_settings, -1.0)


def test_standard_models(default_settings: Settings) -> None:
    models = standard_models(default_settings)
    assert list(models) == ["naive", "taker", "taker+latency", "maker", "maker+latency"]
    assert models["maker+latency"].name == "maker+50ms"


def test_delay_target_follows_arrivals() -> None:
    from edgecosts.execution.latency import delay_target

    target = np.array([1.0, -1.0, 0.0, 1.0])
    arrival = np.array([1, 2, 2, 3])
    assert delay_target(target, arrival).tolist() == [0.0, 1.0, 0.0, 1.0]


def test_rests_orders_flags(default_settings: Settings) -> None:
    assert build_fill_model(default_settings, "maker").rests_orders
    assert not build_fill_model(default_settings, "taker").rests_orders
    assert not build_fill_model(default_settings, "naive").rests_orders
