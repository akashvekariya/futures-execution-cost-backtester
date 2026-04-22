"""Look-ahead detector: scramble the future, the past signal must not move.

For each cut point ``c`` the rows after ``c`` are replaced by a perturbed
future (prices shifted by an independent random walk, volumes reshuffled).
A strategy that only uses data up to each bar produces exactly the same
targets for rows ``<= c``. Any difference is a look-ahead leak, reported with
the first bar that changed.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from edgecosts.strategies.base import StrategyContext, StrategyFn

PRICE_COLUMNS = ("bid", "ask", "high", "low", "last")
SIZE_COLUMNS = ("bid_size", "ask_size", "volume", "trades")


@dataclass(frozen=True)
class LookaheadReport:
    cut_points: tuple[int, ...]
    violations: tuple[int, ...]
    first_changed_bar: int | None

    @property
    def ok(self) -> bool:
        return not self.violations


def perturb_future(
    bars: pd.DataFrame, cut: int, tick_size: float, rng: np.random.Generator
) -> pd.DataFrame:
    """Copy of ``bars`` with every row after position ``cut`` replaced by a fake future."""
    future = np.arange(len(bars)) > cut
    n = int(future.sum())
    if n == 0:
        return bars.copy()
    columns: dict[str, np.ndarray] = {}
    shift = np.zeros(len(bars))
    shift[future] = np.cumsum(rng.integers(-3, 4, size=n)) * tick_size
    for col in PRICE_COLUMNS:
        columns[col] = bars[col].to_numpy() + shift
    order = np.arange(len(bars))
    order[future] = np.flatnonzero(future)[rng.permutation(n)]
    for col in SIZE_COLUMNS:
        columns[col] = bars[col].to_numpy()[order]
    volume = columns["volume"].astype(np.int64)
    buys = np.where(future, rng.binomial(volume, rng.random(len(bars))), bars["buy_volume"])
    columns["buy_volume"] = buys
    columns["sell_volume"] = volume - buys
    cast = {
        col: pd.Series(values, index=bars.index).astype(bars[col].dtype)
        for col, values in columns.items()
    }
    return bars.assign(**cast)


def check_lookahead(
    strategy: StrategyFn,
    bars: pd.DataFrame,
    params: Mapping[str, float],
    ctx: StrategyContext,
    cut_points: Iterable[int],
    seed: int = 0,
) -> LookaheadReport:
    """Run the detector at each cut point; see the module docstring."""
    rng = np.random.default_rng(seed)
    base = strategy(bars, params, ctx)
    cuts = tuple(int(c) for c in cut_points)
    bad: list[int] = []
    first: int | None = None
    for cut in cuts:
        scrambled = strategy(perturb_future(bars, cut, ctx.tick_size, rng), params, ctx)
        diff = np.flatnonzero(~np.isclose(base[: cut + 1], scrambled[: cut + 1], equal_nan=True))
        if diff.size:
            bad.append(cut)
            first = int(diff[0]) if first is None else min(first, int(diff[0]))
    return LookaheadReport(cuts, tuple(bad), first)
