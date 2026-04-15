from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from edgecosts.config import Settings
from edgecosts.market.generator import MarketData
from edgecosts.market.io import load_manifest, load_market, save_market


def test_roundtrip(tmp_path: Path, small_market: MarketData, small_settings: Settings) -> None:
    manifest = save_market(small_market, tmp_path, small_settings)
    assert manifest["config_fingerprint"] == small_settings.fingerprint()
    loaded = load_market(tmp_path, small_settings)
    for name in ("bars", "rolls", "events", "sessions", "truth"):
        pd.testing.assert_frame_equal(getattr(loaded, name), getattr(small_market, name))
    on_disk = json.loads((tmp_path / "manifest.json").read_text())
    assert on_disk["files"]["bars"]["rows"] == len(small_market.bars)


def test_refuses_data_from_other_config(
    tmp_path: Path, small_market: MarketData, small_settings: Settings, default_settings: Settings
) -> None:
    save_market(small_market, tmp_path, small_settings)
    with pytest.raises(ValueError, match="regenerate"):
        load_market(tmp_path, default_settings)


def test_missing_manifest(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="generate"):
        load_manifest(tmp_path)
