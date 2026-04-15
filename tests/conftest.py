"""Shared fixtures: configs and a small seeded market reused across tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from edgecosts.config import Settings, load_settings
from edgecosts.market.generator import MarketData, generate_market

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
