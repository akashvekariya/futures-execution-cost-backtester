from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from edgecosts.strategies.base import (
    StrategyContext,
    forced_flat_mask,
    hold_markers,
    session_cumulative,
    session_rolling_std,
    session_rolling_sum,
)


def frame(n_sessions: int, n_bars: int) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "session": np.repeat(np.arange(n_sessions), n_bars),
            "bar": np.tile(np.arange(n_bars), n_sessions),
        }
    )


def test_rolling_sum_matches_pandas_and_resets_each_session() -> None:
    rng = np.random.default_rng(0)
    f = frame(3, 50)
    x = rng.standard_normal(150)
    got = session_rolling_sum(x, f["bar"].to_numpy(), 7)
    ref = pd.Series(x).groupby(f["session"]).rolling(7).sum().to_numpy()
    assert np.allclose(got, ref, equal_nan=True)
    assert np.isnan(got[50:56]).all()  # no window spans the overnight gap


def test_rolling_std_matches_pandas() -> None:
    rng = np.random.default_rng(1)
    f = frame(2, 40)
    x = rng.standard_normal(80) * 3 + 10
    got = session_rolling_std(x, f["bar"].to_numpy(), 5)
    ref = pd.Series(x).groupby(f["session"]).rolling(5).std().to_numpy()
    assert np.allclose(got, ref, equal_nan=True)


def test_rolling_window_validation() -> None:
    with pytest.raises(ValueError, match=">= 1"):
        session_rolling_sum(np.ones(3), np.arange(3), 0)
    with pytest.raises(ValueError, match=">= 2"):
        session_rolling_std(np.ones(3), np.arange(3), 1)


def test_session_cumulative_restarts() -> None:
    out = session_cumulative(np.ones(6), np.array([0, 0, 0, 1, 1, 1]))
    assert out.tolist() == [1, 2, 3, 1, 2, 3]


def test_forced_flat_mask(small_ctx: StrategyContext) -> None:
    n = small_ctx.session.n_bars
    f = frame(2, n)
    flat = forced_flat_mask(f, small_ctx)
    warm = small_ctx.session.bars_for_minutes(small_ctx.rules.warmup_minutes)
    close = small_ctx.session.bars_for_minutes(small_ctx.rules.flat_last_minutes)
    assert flat[:warm].all()
    assert not flat[warm]
    assert flat[n - close : n].all()


def test_event_blackout(small_ctx: StrategyContext) -> None:
    n = small_ctx.session.n_bars
    ev = min(small_ctx.event_sessions)
    f = frame(ev + 1, n)
    flat = forced_flat_mask(f, small_ctx).reshape(ev + 1, n)
    assert flat[ev, small_ctx.release_bar]
    if ev > 0 and ev - 1 not in small_ctx.event_sessions:
        assert not flat[ev - 1, small_ctx.release_bar]


def test_hold_markers_limit_and_reset(small_ctx: StrategyContext) -> None:
    n = small_ctx.session.n_bars
    f = frame(2, n)
    markers = np.full(2 * n, np.nan)
    markers[100] = 1.0  # enter long, hold 10 bars
    markers[n + 100] = -1.0
    target = hold_markers(markers, f, small_ctx, max_hold=10)
    assert target[100:110].tolist() == [1.0] * 10
    assert target[110] == 0.0
    assert target[n + 100 : n + 110].tolist() == [-1.0] * 10
    assert (target[n - 1 : n + 100] == 0).all()  # nothing leaks over the close


def test_hold_markers_exit_and_unlimited(small_ctx: StrategyContext) -> None:
    n = small_ctx.session.n_bars
    f = frame(1, n)
    markers = np.full(n, np.nan)
    markers[100], markers[150] = 1.0, 0.0
    target = hold_markers(markers, f, small_ctx, max_hold=None)
    assert target[100:150].tolist() == [1.0] * 50
    assert target[150] == 0.0
    one_bar = hold_markers(markers, f, small_ctx, max_hold=1)
    assert one_bar[100] == 1.0
    assert one_bar[101] == 0.0


def test_no_new_entries_near_close(small_ctx: StrategyContext) -> None:
    n = small_ctx.session.n_bars
    f = frame(1, n)
    markers = np.full(n, np.nan)
    late = n - small_ctx.session.bars_for_minutes(small_ctx.rules.no_entry_last_minutes) + 1
    markers[late] = 1.0
    assert (hold_markers(markers, f, small_ctx, max_hold=None) == 0).all()
