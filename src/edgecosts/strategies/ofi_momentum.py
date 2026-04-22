"""Order-flow-imbalance momentum.

Aggressor imbalance over the last ``lookback_minutes`` is standardised by its
own trailing volatility (about five sessions, past data only). When it is
extreme the strategy follows the flow and holds for ``hold_minutes`` after
the last confirming bar. This is the strategy aimed squarely at the planted
signal, so it is the one that *should* show a gross edge.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from edgecosts.strategies.base import (
    FloatArray,
    StrategyContext,
    hold_markers,
    session_rolling_sum,
)

NORMALISATION_SESSIONS = 5


def ofi_zscore(bars: pd.DataFrame, lookback: int, ctx: StrategyContext) -> FloatArray:
    bar = bars["bar"].to_numpy()
    signed = (bars["buy_volume"] - bars["sell_volume"]).to_numpy(dtype=float)
    volume = bars["volume"].to_numpy(dtype=float)
    ofi = session_rolling_sum(signed, bar, lookback) / session_rolling_sum(volume, bar, lookback)
    window = NORMALISATION_SESSIONS * ctx.session.n_bars
    scale = pd.Series(ofi).rolling(window, min_periods=ctx.session.n_bars // 2).std()
    return np.asarray(ofi / scale.to_numpy())


def ofi_momentum(
    bars: pd.DataFrame, params: Mapping[str, float], ctx: StrategyContext
) -> FloatArray:
    z = ofi_zscore(bars, ctx.bars(params["lookback_minutes"]), ctx)
    entry = params["entry_z"]
    markers = np.full(z.shape[0], np.nan)
    markers[z > entry] = 1.0
    markers[z < -entry] = -1.0
    return hold_markers(markers, bars, ctx, max_hold=ctx.bars(params["hold_minutes"]))
