from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd
import pytest

from edgecosts.config import Settings
from edgecosts.strategies import REGISTRY, StrategyContext, config_id, get_strategy, param_grid
from edgecosts.strategies.base import forced_flat_mask
from edgecosts.strategies.ofi_momentum import ofi_zscore
from edgecosts.strategies.opening_range import opening_range
from edgecosts.strategies.vwap_reversion import vwap_deviation

DEFAULT_PARAMS: dict[str, Mapping[str, float]] = {
    "ofi_momentum": {"lookback_minutes": 2, "entry_z": 1.5, "hold_minutes": 5},
    "opening_range_breakout": {"range_minutes": 30, "buffer_ticks": 2, "max_hold_minutes": 90},
    "vwap_reversion": {"band_z": 2.0, "vol_window_minutes": 30, "max_hold_minutes": 15},
}


@pytest.mark.parametrize("name", sorted(REGISTRY))
def test_targets_are_valid_and_obey_session_rules(
    name: str, small_active: pd.DataFrame, small_ctx: StrategyContext
) -> None:
    target = get_strategy(name)(small_active, DEFAULT_PARAMS[name], small_ctx)
    assert target.shape == (len(small_active),)
    assert set(np.unique(target)) <= {-1.0, 0.0, 1.0}
    assert np.abs(target).sum() > 0, "strategy never trades on the small market"
    assert (target[forced_flat_mask(small_active, small_ctx)] == 0).all()


def test_orb_trades_at_most_once_per_session(
    small_active: pd.DataFrame, small_ctx: StrategyContext
) -> None:
    target = get_strategy("opening_range_breakout")(
        small_active, DEFAULT_PARAMS["opening_range_breakout"], small_ctx
    )
    entries = pd.Series(np.abs(np.diff(target, prepend=0.0)) > 0).groupby(
        small_active["session"].to_numpy()
    )
    # one entry and one exit at most (plus a possible blackout flatten/resume pair)
    assert entries.sum().max() <= 4


def test_opening_range_is_frozen_after_window(small_active: pd.DataFrame) -> None:
    hi, lo = opening_range(small_active, 180)
    first = small_active["session"] == 0
    assert hi[first.to_numpy()][180:].min() == hi[first.to_numpy()][179]
    assert (hi >= lo)[~np.isnan(hi)].all()


def test_ofi_momentum_follows_the_flow(
    small_active: pd.DataFrame, small_ctx: StrategyContext
) -> None:
    params = DEFAULT_PARAMS["ofi_momentum"]
    target = get_strategy("ofi_momentum")(small_active, params, small_ctx)
    z = ofi_zscore(small_active, small_ctx.bars(params["lookback_minutes"]), small_ctx)
    entries = np.flatnonzero((target != 0) & (np.abs(z) > params["entry_z"]))
    assert entries.size > 0
    assert (np.sign(z[entries]) == target[entries]).all()


def test_vwap_reversion_fades_deviation(
    small_active: pd.DataFrame, small_ctx: StrategyContext
) -> None:
    target = get_strategy("vwap_reversion")(
        small_active, DEFAULT_PARAMS["vwap_reversion"], small_ctx
    )
    dev = vwap_deviation(small_active)
    longs, shorts = target > 0, target < 0
    # long when below VWAP and short when above, on the bar the trade starts
    start = np.diff(target, prepend=0.0) != 0
    assert (dev[longs & start] < 0).all()
    assert (dev[shorts & start] > 0).all()


def test_registry_and_grid(default_settings: Settings) -> None:
    spec = default_settings.strategies["ofi_momentum"]
    grid = param_grid(spec)
    assert len(grid) == 27
    assert len({config_id("ofi_momentum", p) for p in grid}) == 27
    assert config_id("x", {"b": 2.0, "a": 1.5}) == "x[a=1.5,b=2]"
    with pytest.raises(ValueError, match="unknown strategy"):
        get_strategy("nope")
