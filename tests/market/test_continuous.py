"""Roll handling: only within-contract returns are trustworthy."""

from __future__ import annotations

import numpy as np
import pytest

from edgecosts.market.continuous import (
    active_bars,
    continuous_series,
    roll_gaps,
    within_contract_returns,
)
from edgecosts.market.generator import MarketData


def test_one_roll_in_small_market(small_market: MarketData) -> None:
    gaps = roll_gaps(small_market.bars)
    assert list(gaps["from_contract"]) == ["EAXH24"]
    assert list(gaps["to_contract"]) == ["EAXM24"]
    assert gaps["gap"].iloc[0] > 20  # deferred trades above the front (positive carry)


def test_unadjusted_series_has_fake_roll_return(small_market: MarketData) -> None:
    bars = small_market.bars
    raw = continuous_series(bars, "unadjusted").diff().to_numpy()
    true = within_contract_returns(bars).to_numpy()
    gaps = roll_gaps(bars)
    act = active_bars(bars)
    roll_pos = int(
        np.flatnonzero(act["ts"].to_numpy() == gaps["roll_ts"].iloc[0].to_datetime64())[0]
    )
    assert raw[roll_pos] - true[roll_pos] == pytest.approx(gaps["gap"].iloc[0])
    mask = np.ones(len(raw), dtype=bool)
    mask[[0, roll_pos]] = False
    # away from the roll the unadjusted series is fine...
    assert np.allclose(raw[mask], true[mask], equal_nan=True)


def test_back_adjusted_differences_equal_within_contract_returns(small_market: MarketData) -> None:
    bars = small_market.bars
    adj = continuous_series(bars, "back_adjusted").diff().to_numpy()
    true = within_contract_returns(bars).to_numpy()
    assert np.allclose(adj[1:], true[1:])


def test_back_adjusted_percent_returns_are_distorted(small_market: MarketData) -> None:
    bars = small_market.bars
    adj = continuous_series(bars, "back_adjusted")
    act = active_bars(bars)
    true_pct = within_contract_returns(bars).to_numpy() / act["mid"].shift().to_numpy()
    adj_pct = adj.pct_change().to_numpy()
    before_roll = act["ts"].to_numpy() < roll_gaps(bars)["roll_ts"].iloc[0].to_datetime64()
    before_roll[0] = False
    before_roll &= np.nan_to_num(true_pct) != 0
    # point moves agree but the shifted price level changes every percentage return
    assert not np.allclose(adj_pct[before_roll], true_pct[before_roll], rtol=1e-6, atol=0)
    rel_err = np.nanmax(np.abs(adj_pct[before_roll] / true_pct[before_roll] - 1))
    assert rel_err > 1e-3


def test_last_segment_is_unadjusted(small_market: MarketData) -> None:
    bars = small_market.bars
    adj = continuous_series(bars, "back_adjusted")
    raw = continuous_series(bars, "unadjusted")
    assert adj.iloc[-1] == raw.iloc[-1]
