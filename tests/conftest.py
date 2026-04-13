"""Shared fixtures: configs and a small seeded market reused across tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from edgecosts.config import Settings, load_settings

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"


@pytest.fixture(scope="session")
def default_settings() -> Settings:
    return load_settings(CONFIGS / "default.yaml")


@pytest.fixture(scope="session")
def small_settings() -> Settings:
    return load_settings(CONFIGS / "small.yaml")
