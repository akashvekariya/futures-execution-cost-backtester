"""Session-block bootstrap for the mean edge per trade.

Trades inside a session share the same volatility regime and flow, so they
are not independent. Resampling whole sessions keeps that dependence; the
statistic is the ratio of total edge to total trades over the resampled
sessions (a clustered mean).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class BootstrapCI:
    mean: float
    low: float
    high: float
    confidence: float
    n_trades: int
    n_sessions: int

    @property
    def excludes_zero(self) -> bool:
        return self.low > 0 or self.high < 0


def session_bootstrap_mean(
    trades: pd.DataFrame,
    value: str,
    sessions: np.ndarray,
    n_resamples: int,
    confidence: float,
    seed: int,
) -> BootstrapCI:
    """Percentile CI of the mean of ``trades[value]``, resampling ``sessions`` with replacement.

    ``sessions`` lists every session in the sample, including those without trades.
    """
    per = trades.groupby("session")[value].agg(["sum", "count"])
    per = per.reindex(np.asarray(sessions), fill_value=0)
    sums, counts = per["sum"].to_numpy(float), per["count"].to_numpy(float)
    n_trades = int(counts.sum())
    if n_trades == 0:
        return BootstrapCI(0.0, 0.0, 0.0, confidence, 0, len(sessions))
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(sessions), size=(n_resamples, len(sessions)))
    tot_counts = counts[draws].sum(axis=1)
    stat = np.divide(
        sums[draws].sum(axis=1), tot_counts, out=np.zeros(n_resamples), where=tot_counts > 0
    )
    alpha = (1.0 - confidence) / 2.0
    low, high = np.quantile(stat, [alpha, 1.0 - alpha])
    return BootstrapCI(
        mean=float(sums.sum() / n_trades),
        low=float(low),
        high=float(high),
        confidence=confidence,
        n_trades=n_trades,
        n_sessions=len(sessions),
    )
