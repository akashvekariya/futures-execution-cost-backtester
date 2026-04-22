"""Shared strategy plumbing: context, session-aware rolling helpers and session rules.

A strategy is a pure function ``(bars, params, ctx) -> target`` where
``target[t]`` is the desired position after bar ``t`` closes. It may only use
rows ``<= t`` of ``bars``; calendar facts known in advance (session length,
the scheduled event calendar) come from ``ctx``. The look-ahead detector in
``edgecosts.research.lookahead`` enforces this.

Signals are built as *markers*: +1 / -1 to enter, 0 to exit, NaN for "no
news". Markers are held forward within the session, optionally for a limited
number of bars, so a position never survives the close.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from edgecosts.config import SessionRules, SessionSpec, Settings

FloatArray = np.ndarray
StrategyFn = Callable[[pd.DataFrame, Mapping[str, float], "StrategyContext"], FloatArray]


@dataclass(frozen=True)
class StrategyContext:
    session: SessionSpec
    rules: SessionRules
    tick_size: float
    event_sessions: frozenset[int]
    release_bar: int

    @classmethod
    def from_settings(cls, settings: Settings, events: pd.DataFrame) -> StrategyContext:
        release_bar = int(events["release_bar"].iloc[0]) if len(events) else -1
        return cls(
            session=settings.session,
            rules=settings.rules,
            tick_size=settings.contract.tick_size,
            event_sessions=frozenset(int(s) for s in events["session"]),
            release_bar=release_bar,
        )

    def bars(self, minutes: float) -> int:
        return max(self.session.bars_for_minutes(minutes), 1)


def session_rolling_sum(x: FloatArray, bar: np.ndarray, window: int) -> FloatArray:
    """Rolling sum over the last ``window`` bars of the same session (NaN until full)."""
    if window < 1:
        raise ValueError("window must be >= 1")
    csum = np.concatenate([[0.0], np.cumsum(np.nan_to_num(x, nan=0.0))])
    idx = np.arange(x.shape[0])
    total = csum[idx + 1] - csum[np.maximum(idx + 1 - window, 0)]
    return np.where(bar >= window - 1, total, np.nan)


def session_rolling_std(x: FloatArray, bar: np.ndarray, window: int) -> FloatArray:
    """Sample standard deviation over the last ``window`` bars of the same session."""
    if window < 2:
        raise ValueError("window must be >= 2")
    s1 = session_rolling_sum(x, bar, window)
    s2 = session_rolling_sum(x * x, bar, window)
    var = (s2 - s1 * s1 / window) / (window - 1)
    return np.asarray(np.sqrt(np.clip(var, 0.0, None)))


def session_cumulative(x: FloatArray, session: np.ndarray) -> FloatArray:
    """Cumulative sum that restarts every session."""
    out = pd.Series(x).groupby(session).cumsum()
    return out.to_numpy(dtype=float)


def forced_flat_mask(bars: pd.DataFrame, ctx: StrategyContext) -> np.ndarray:
    """Bars where the position must be flat: warm-up, the close, and around events."""
    bar = bars["bar"].to_numpy()
    n_bars = ctx.session.n_bars
    flat = bar < ctx.session.bars_for_minutes(ctx.rules.warmup_minutes)
    flat |= bar >= n_bars - ctx.session.bars_for_minutes(ctx.rules.flat_last_minutes)
    if ctx.event_sessions and ctx.release_bar >= 0:
        window = ctx.session.bars_for_minutes(ctx.rules.event_blackout_minutes)
        on_event_day = np.isin(bars["session"].to_numpy(), list(ctx.event_sessions))
        flat |= on_event_day & (np.abs(bar - ctx.release_bar) <= window)
    return np.asarray(flat)


def hold_markers(
    markers: FloatArray, bars: pd.DataFrame, ctx: StrategyContext, max_hold: int | None
) -> FloatArray:
    """Turn entry/exit markers into a target path that obeys the session rules.

    New entries are ignored in the last ``no_entry_last_minutes``; forced-flat
    bars reset the position (so it does not resume afterwards); a marker is held
    for at most ``max_hold`` bars after it was last refreshed.
    """
    bar = bars["bar"].to_numpy()
    no_entry = bar >= ctx.session.n_bars - ctx.session.bars_for_minutes(
        ctx.rules.no_entry_last_minutes
    )
    flat = forced_flat_mask(bars, ctx)
    m = np.where(no_entry & (markers != 0), np.nan, markers)
    m = np.where(flat, 0.0, m)
    if max_hold is not None and max_hold <= 1:
        target = np.nan_to_num(m, nan=0.0)
    else:
        limit = None if max_hold is None else max_hold - 1
        held = pd.Series(m).groupby(bars["session"].to_numpy()).ffill(limit=limit)
        target = held.fillna(0.0).to_numpy(dtype=float)
    return np.asarray(np.where(flat, 0.0, target))
