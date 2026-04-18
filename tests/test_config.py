from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from edgecosts.config import ContractSpec, FeeSchedule, SessionSpec, Settings, load_settings


def test_default_config_loads(default_settings: Settings) -> None:
    c = default_settings.contract
    assert c.tick_value == pytest.approx(10.0)
    assert c.fees.per_side == pytest.approx(1.40)
    assert default_settings.session.n_bars == 2340
    assert set(default_settings.strategies) == {
        "ofi_momentum",
        "opening_range_breakout",
        "vwap_reversion",
    }


def test_small_config_extends_default(small_settings: Settings, default_settings: Settings) -> None:
    assert small_settings.market.n_sessions == 15
    # untouched values are inherited from the parent file
    assert small_settings.contract == default_settings.contract
    assert small_settings.market.flow == default_settings.market.flow


def test_fingerprint_is_stable_and_sensitive(
    default_settings: Settings, small_settings: Settings
) -> None:
    assert default_settings.fingerprint() == default_settings.fingerprint()
    assert default_settings.fingerprint() != small_settings.fingerprint()


def test_settings_are_frozen(default_settings: Settings) -> None:
    with pytest.raises(ValidationError):
        default_settings.seed = 3  # type: ignore[misc]


def test_negative_fees_rejected() -> None:
    with pytest.raises(ValidationError):
        FeeSchedule(exchange=-0.1, clearing=0.0, broker=0.0)


def test_bad_session_length_rejected() -> None:
    with pytest.raises(ValidationError):
        SessionSpec(bar_seconds=7)  # 23400 s is not a multiple of 7


def test_bad_expiry_month_rejected() -> None:
    with pytest.raises(ValidationError):
        ContractSpec(
            root="X",
            description="x",
            tick_size=0.25,
            multiplier=1.0,
            currency="USD",
            fees=FeeSchedule(exchange=0, clearing=0, broker=0),
            expiry_months=(13,),
        )


def test_non_mapping_yaml_rejected(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text("- just\n- a list\n")
    with pytest.raises(ValueError, match="mapping"):
        load_settings(bad)


def test_odd_pbo_blocks_rejected(tmp_path: Path, default_settings: Settings) -> None:
    cfg = tmp_path / "c.yaml"
    cfg.write_text(
        f"extends: {Path(__file__).resolve().parents[1] / 'configs' / 'default.yaml'}\n"
        "research:\n  pbo_blocks: 5\n"
    )
    with pytest.raises(ValidationError):
        load_settings(cfg)
