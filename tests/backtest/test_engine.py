from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings

from edgecosts.backtest.engine import run_backtest, to_portfolio
from edgecosts.config import ContractSpec, FeeSchedule, Settings
from edgecosts.execution import MarketView, build_fill_model
from edgecosts.execution.base import FillModel, effective_target
from edgecosts.strategies import StrategyContext, get_strategy
from tests.execution.test_properties import market_and_target, models
from tests.strategies.test_strategies import DEFAULT_PARAMS

UNIT = ContractSpec(
    root="T",
    description="test",
    tick_size=0.25,
    multiplier=1.0,
    currency="USD",
    fees=FeeSchedule(exchange=0, clearing=0, broker=0),
)


@settings(max_examples=40, deadline=None)
@given(data=market_and_target(), model=models())
def test_vbt_position_equals_sum_of_fills(
    data: tuple[MarketView, np.ndarray], model: FillModel
) -> None:
    view, target = data
    fills = model.fill(view, target)
    pf = to_portfolio(view, fills, multiplier=1.0)
    assert np.allclose(pf.assets().to_numpy(), fills.position)


@settings(max_examples=40, deadline=None)
@given(data=market_and_target(), model=models())
def test_session_pnl_equals_closed_trade_pnl(
    data: tuple[MarketView, np.ndarray], model: FillModel
) -> None:
    view, target = data
    result = run_backtest(view, target, model, UNIT)
    assert result.session_pnl.sum() == pytest.approx(result.trades["pnl"].sum(), abs=1e-6)


def test_naive_pnl_matches_independent_mid_to_mid(
    small_view: MarketView,
    small_active: pd.DataFrame,
    small_ctx: StrategyContext,
    small_settings: Settings,
) -> None:
    target = get_strategy("ofi_momentum")(small_active, DEFAULT_PARAMS["ofi_momentum"], small_ctx)
    result = run_backtest(
        small_view, target, build_fill_model(small_settings, "naive"), small_settings.contract
    )
    pos = effective_target(small_view, target)
    mid = small_view.mid
    # holding pos[t] from close t to close t+1 earns pos[t] * (mid[t+1] - mid[t])
    bar_pnl = np.concatenate([[0.0], pos[:-1] * np.diff(mid)]) * small_settings.contract.multiplier
    by_session = pd.Series(bar_pnl).groupby(small_view.session).sum().to_numpy()
    assert np.allclose(result.session_pnl, by_session)


def test_costs_only_ever_reduce_pnl(
    small_view: MarketView,
    small_active: pd.DataFrame,
    small_ctx: StrategyContext,
    small_settings: Settings,
) -> None:
    target = get_strategy("vwap_reversion")(
        small_active, DEFAULT_PARAMS["vwap_reversion"], small_ctx
    )
    naive = run_backtest(
        small_view, target, build_fill_model(small_settings, "naive"), small_settings.contract
    )
    taker = run_backtest(
        small_view,
        target,
        build_fill_model(small_settings, "taker", latency_ms=0),
        small_settings.contract,
    )
    # same orders on the same bars; the taker pays spread, impact and fees on each
    assert taker.trades.shape[0] == naive.trades.shape[0]
    assert taker.session_pnl.sum() < naive.session_pnl.sum()
    assert (taker.trades["pnl_ticks"].to_numpy() <= naive.trades["pnl_ticks"].to_numpy()).all()


def test_order_size_scales_positions_and_impact(
    small_view: MarketView,
    small_active: pd.DataFrame,
    small_ctx: StrategyContext,
    small_settings: Settings,
) -> None:
    target = get_strategy("ofi_momentum")(small_active, DEFAULT_PARAMS["ofi_momentum"], small_ctx)
    model = build_fill_model(small_settings, "taker", latency_ms=0)
    one = run_backtest(small_view, target, model, small_settings.contract, order_size=1)
    big = run_backtest(small_view, target, model, small_settings.contract, order_size=50)
    assert big.trades["size"].max() == 50
    # bigger orders walk the book: worse per-contract edge
    assert big.summary["edge_ticks"] < one.summary["edge_ticks"]


def test_summary_fields(small_view: MarketView, small_settings: Settings) -> None:
    target = np.zeros(len(small_view))
    result = run_backtest(
        small_view, target, build_fill_model(small_settings, "naive"), small_settings.contract
    )
    assert result.summary["trades"] == 0
    assert result.summary["edge_ticks"] == 0
    assert result.summary["sharpe_ann"] == 0
