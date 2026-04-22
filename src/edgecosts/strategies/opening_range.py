"""Opening-range breakout.

The range is the traded high and low of the first ``range_minutes``. The
first break of that range by more than ``buffer_ticks`` sets the direction for
the day, held for at most ``max_hold_minutes``. Nothing in the generator plants
an edge here: it is the control strategy that validation should reject.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from edgecosts.strategies.base import FloatArray, StrategyContext, hold_markers


def opening_range(bars: pd.DataFrame, range_bars: int) -> tuple[FloatArray, FloatArray]:
    """Running range high/low, frozen once the range window has closed (past data only)."""
    session = bars["session"].to_numpy()
    in_range = bars["bar"].to_numpy() < range_bars
    high = pd.Series(np.where(in_range, bars["high"].to_numpy(dtype=float), np.nan))
    low = pd.Series(np.where(in_range, bars["low"].to_numpy(dtype=float), np.nan))
    run_high = high.groupby(session).cummax().groupby(session).ffill()
    run_low = low.groupby(session).cummin().groupby(session).ffill()
    return run_high.to_numpy(dtype=float), run_low.to_numpy(dtype=float)


def opening_range_breakout(
    bars: pd.DataFrame, params: Mapping[str, float], ctx: StrategyContext
) -> FloatArray:
    range_bars = ctx.bars(params["range_minutes"])
    or_high, or_low = opening_range(bars, range_bars)
    mid = ((bars["bid"] + bars["ask"]) / 2.0).to_numpy()
    buffer = params["buffer_ticks"] * ctx.tick_size
    live = bars["bar"].to_numpy() >= range_bars
    up = live & (mid > or_high + buffer)
    down = live & (mid < or_low - buffer)
    broke = pd.Series(up | down)
    first = (broke & (broke.groupby(bars["session"].to_numpy()).cumsum() == 1)).to_numpy()
    markers = np.full(mid.shape[0], np.nan)
    markers[first & up] = 1.0
    markers[first & down] = -1.0
    return hold_markers(markers, bars, ctx, max_hold=ctx.bars(params["max_hold_minutes"]))
