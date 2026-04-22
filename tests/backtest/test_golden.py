"""Seeded regression test for backtest results under every standard fill model."""

from __future__ import annotations

from edgecosts.backtest.data import ResearchData
from edgecosts.backtest.engine import run_backtest
from edgecosts.config import Settings
from edgecosts.execution.factory import standard_models
from edgecosts.market.generator import MarketData
from edgecosts.strategies import REGISTRY, get_strategy
from tests.golden_utils import check_golden
from tests.strategies.test_strategies import DEFAULT_PARAMS


def test_backtests_match_golden(small_market: MarketData, small_settings: Settings) -> None:
    rd = ResearchData.from_market(small_market, small_settings)
    payload: dict[str, dict[str, dict[str, float]]] = {}
    for name in sorted(REGISTRY):
        target = get_strategy(name)(rd.bars, DEFAULT_PARAMS[name], rd.ctx)
        payload[name] = {}
        for label, model in standard_models(small_settings).items():
            s = run_backtest(rd.view, target, model, small_settings.contract).summary
            payload[name][label] = {
                k: round(s[k], 6) for k in ("trades", "edge_ticks", "total_pnl", "fees")
            }
    check_golden("backtest_small", payload)
