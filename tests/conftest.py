"""Shared fixtures: configs and a small seeded market reused across tests."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from edgecosts.config import Settings, load_settings
from edgecosts.execution.base import MarketView
from edgecosts.market.continuous import active_bars
from edgecosts.market.generator import MarketData, generate_market
from edgecosts.strategies.base import StrategyContext

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"


@pytest.fixture(scope="session")
def default_settings() -> Settings:
    return load_settings(CONFIGS / "default.yaml")


@pytest.fixture(scope="session")
def small_settings() -> Settings:
    return load_settings(CONFIGS / "small.yaml")


@pytest.fixture(scope="session")
def small_market(small_settings: Settings) -> MarketData:
    return generate_market(small_settings)


@pytest.fixture(scope="session")
def medium_settings(default_settings: Settings) -> Settings:
    """Default market parameters, 40 sessions: enough for statistical checks, still fast."""
    market = default_settings.market.model_copy(update={"n_sessions": 40})
    return default_settings.model_copy(update={"market": market})


@pytest.fixture(scope="session")
def medium_market(medium_settings: Settings) -> MarketData:
    return generate_market(medium_settings)


@pytest.fixture(scope="session")
def small_active(small_market: MarketData) -> pd.DataFrame:
    return active_bars(small_market.bars)


@pytest.fixture(scope="session")
def small_ctx(small_settings: Settings, small_market: MarketData) -> StrategyContext:
    return StrategyContext.from_settings(small_settings, small_market.events)


@pytest.fixture(scope="session")
def small_view(small_active: pd.DataFrame, small_settings: Settings) -> MarketView:
    return MarketView.from_bars(
        small_active, small_settings.contract.tick_size, small_settings.session.bar_seconds
    )
