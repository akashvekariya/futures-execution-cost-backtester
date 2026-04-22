from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd
import pytest

from edgecosts.research.lookahead import check_lookahead, perturb_future
from edgecosts.strategies import REGISTRY, StrategyContext, get_strategy, param_grid
from edgecosts.strategies.base import hold_markers
from tests.strategies.test_strategies import DEFAULT_PARAMS


def cut_points(bars: pd.DataFrame) -> list[int]:
    n_bars = int(bars["bar"].max()) + 1
    # mid-session, right before and after an overnight gap, and late in the day
    return [n_bars // 3, n_bars - 1, n_bars, 2 * n_bars + 1500, 4 * n_bars + 2200]


@pytest.mark.parametrize("name", sorted(REGISTRY))
def test_strategies_have_no_lookahead(
    name: str, small_active: pd.DataFrame, small_ctx: StrategyContext
) -> None:
    report = check_lookahead(
        get_strategy(name), small_active, DEFAULT_PARAMS[name], small_ctx, cut_points(small_active)
    )
    assert report.ok, f"{name} changed its past at bar {report.first_changed_bar}"


@pytest.mark.parametrize("name", sorted(REGISTRY))
def test_whole_grid_has_no_lookahead(
    name: str, small_active: pd.DataFrame, small_ctx: StrategyContext, small_settings
) -> None:
    fn = get_strategy(name)
    for params in param_grid(small_settings.strategies[name])[::4]:
        report = check_lookahead(fn, small_active, params, small_ctx, [3000, 9000], seed=1)
        assert report.ok, f"{name} {params} leaks at bar {report.first_changed_bar}"


def peeks_one_bar(bars: pd.DataFrame, params: Mapping[str, float], ctx: StrategyContext):
    mid = (bars["bid"] + bars["ask"]) / 2.0
    markers = np.sign(mid.shift(-1) - mid).to_numpy()  # tomorrow's news today
    return hold_markers(markers, bars, ctx, max_hold=1)


def peeks_session_max(bars: pd.DataFrame, params: Mapping[str, float], ctx: StrategyContext):
    # subtle leak: normalising by the whole session's maximum volume
    vmax = bars.groupby("session")["volume"].transform("max")
    markers = np.where(bars["volume"] > 0.8 * vmax, 1.0, np.nan)
    return hold_markers(markers, bars, ctx, max_hold=5)


@pytest.mark.parametrize("cheater", [peeks_one_bar, peeks_session_max])
def test_detector_catches_cheaters(
    cheater, small_active: pd.DataFrame, small_ctx: StrategyContext
) -> None:
    report = check_lookahead(cheater, small_active, {}, small_ctx, cut_points(small_active))
    assert not report.ok
    assert report.first_changed_bar is not None


def test_perturb_only_touches_the_future(small_active: pd.DataFrame) -> None:
    rng = np.random.default_rng(0)
    out = perturb_future(small_active, 5000, 1.0, rng)
    pd.testing.assert_frame_equal(out.iloc[:5001], small_active.iloc[:5001])
    assert not out["bid"].iloc[5001:].equals(small_active["bid"].iloc[5001:])
    assert (out["buy_volume"] + out["sell_volume"] == out["volume"]).all()
    last = perturb_future(small_active, len(small_active) - 1, 1.0, rng)
    pd.testing.assert_frame_equal(last, small_active)
