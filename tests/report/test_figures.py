from __future__ import annotations

import numpy as np
import pandas as pd

from edgecosts.market.continuous import continuous_series, roll_gaps
from edgecosts.market.generator import MarketData
from edgecosts.report import figures


def test_market_figures(small_market: MarketData, small_active: pd.DataFrame, tmp_path) -> None:
    fig = figures.intraday_profile(small_active, 1.0)
    assert len(fig.axes) == 3
    figures.save(fig, tmp_path / "profile.png")
    bars = small_market.bars
    fig = figures.roll_adjustment(
        continuous_series(bars, "unadjusted"),
        continuous_series(bars, "back_adjusted"),
        list(roll_gaps(bars)["roll_ts"]),
    )
    figures.save(fig, tmp_path / "roll.png")
    fig = figures.markout_curves(
        {"maker": np.array([-0.2, -0.1]), "taker": np.array([-0.7, -0.6])}, np.array([1, 5])
    )
    out = figures.save(fig, tmp_path / "nested" / "markouts.png")
    assert out.exists()
    assert (tmp_path / "profile.png").exists()
