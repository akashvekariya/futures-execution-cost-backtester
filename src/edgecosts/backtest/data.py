"""Everything a backtest needs, derived once from a generated market."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from edgecosts.config import Settings
from edgecosts.execution.base import MarketView
from edgecosts.market.continuous import active_bars
from edgecosts.market.generator import MarketData
from edgecosts.market.io import load_market
from edgecosts.strategies.base import StrategyContext


@dataclass(frozen=True)
class ResearchData:
    """Active-contract bars, the numpy view fill models use, and the strategy context.

    Strategies trade the active contract only and are flat at every close, so
    a position never spans a roll and every return is within one contract.
    """

    settings: Settings
    bars: pd.DataFrame
    view: MarketView
    ctx: StrategyContext

    @classmethod
    def from_market(cls, market: MarketData, settings: Settings) -> ResearchData:
        bars = active_bars(market.bars)
        view = MarketView.from_bars(bars, settings.contract.tick_size, settings.session.bar_seconds)
        return cls(settings, bars, view, StrategyContext.from_settings(settings, market.events))

    @property
    def n_sessions(self) -> int:
        return int(self.bars["session"].nunique())


def load_research_data(data_dir: str | Path, settings: Settings) -> ResearchData:
    return ResearchData.from_market(load_market(data_dir, settings), settings)
