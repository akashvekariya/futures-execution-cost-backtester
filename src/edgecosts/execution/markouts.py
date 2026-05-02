"""Markouts: what a fill is worth ``k`` bars later, the standard adverse-selection lens."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from edgecosts.execution.base import Fills, MarketView


def markouts(
    view: MarketView,
    fills: Fills,
    horizons: Sequence[int],
    passive: bool | None = None,
) -> np.ndarray:
    """Mean ``side * (mid[t + k] - fill price)`` in ticks for each horizon ``k``.

    ``passive`` selects passive fills only (True), aggressive fills only (False)
    or all fills (None). Fills whose horizon runs past the end of the data are skipped,
    and so are fills whose horizon crosses into the next session.
    """
    mask = fills.qty != 0
    if passive is not None:
        mask &= fills.passive if passive else ~fills.passive
    idx = np.flatnonzero(mask)
    side = np.sign(fills.qty[idx])
    out = np.full(len(horizons), np.nan)
    for j, k in enumerate(horizons):
        ok = idx + k < len(view)
        i, s = idx[ok], side[ok]
        same = view.session[i + k] == view.session[i]
        if same.any():
            move = s[same] * (view.mid[i[same] + k] - fills.price[i[same]])
            out[j] = float(move.mean() / view.tick_size)
    return out
