"""VWAP-band mean reversion.

Fade moves away from the session VWAP when the deviation exceeds ``band_z``
trailing standard deviations (``vol_window_minutes``); exit when price crosses
back through VWAP or after ``max_hold_minutes``. It is pre-declared as a maker
strategy: it wants to buy when others sell, which is exactly when resting
bids get filled and adversely selected.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from edgecosts.strategies.base import (
    FloatArray,
    StrategyContext,
    hold_markers,
    session_cumulative,
    session_rolling_std,
)


def vwap_deviation(bars: pd.DataFrame) -> FloatArray:
    session = bars["session"].to_numpy()
    mid = ((bars["bid"] + bars["ask"]) / 2.0).to_numpy()
    volume = bars["volume"].to_numpy(dtype=float)
    vwap = session_cumulative(mid * volume, session) / session_cumulative(volume, session)
    return np.asarray(mid - vwap)


def vwap_reversion(
    bars: pd.DataFrame, params: Mapping[str, float], ctx: StrategyContext
) -> FloatArray:
    dev = vwap_deviation(bars)
    scale = session_rolling_std(dev, bars["bar"].to_numpy(), ctx.bars(params["vol_window_minutes"]))
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(scale > 0, dev / scale, np.nan)
    prev = np.concatenate([[np.nan], dev[:-1]])
    same_session = np.concatenate([[False], np.diff(bars["session"].to_numpy()) == 0])
    crossed = same_session & (np.sign(dev) != np.sign(prev))
    markers = np.full(dev.shape[0], np.nan)
    markers[crossed] = 0.0
    markers[z < -params["band_z"]] = 1.0
    markers[z > params["band_z"]] = -1.0
    return hold_markers(markers, bars, ctx, max_hold=ctx.bars(params["max_hold_minutes"]))
