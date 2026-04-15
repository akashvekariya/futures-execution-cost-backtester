from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from edgecosts.config import Settings
from edgecosts.market.generator import BAR_COLUMNS, MarketData, generate_market


def test_same_seed_gives_identical_market(
    small_settings: Settings, small_market: MarketData
) -> None:
    again = generate_market(small_settings)
    for name in ("bars", "rolls", "events", "sessions", "truth"):
        pd.testing.assert_frame_equal(getattr(small_market, name), getattr(again, name))


def test_different_seed_changes_market(small_settings: Settings, small_market: MarketData) -> None:
    other = generate_market(small_settings.model_copy(update={"seed": small_settings.seed + 1}))
    assert not np.array_equal(other.bars["bid"].to_numpy(), small_market.bars["bid"].to_numpy())


def test_schema(small_market: MarketData, small_settings: Settings) -> None:
    bars = small_market.bars
    assert tuple(bars.columns) == BAR_COLUMNS
    n_active = int(bars["is_active"].sum())
    assert n_active == small_settings.market.n_sessions * small_settings.session.n_bars
    assert bars["ts"].is_monotonic_increasing
    # exactly one active contract per bar timestamp
    assert bars.loc[bars["is_active"], "ts"].is_unique


def test_quote_invariants(small_market: MarketData, small_settings: Settings) -> None:
    bars = small_market.bars
    tick = small_settings.contract.tick_size
    spread_ticks = (bars["ask"] - bars["bid"]) / tick
    assert (spread_ticks >= 1).all()
    assert np.allclose(spread_ticks, spread_ticks.round())
    for col in ("bid", "ask", "high", "low", "last"):
        ticks = bars[col] / tick
        assert np.array_equal(ticks, ticks.round()), f"{col} off the tick grid"
    assert (bars["low"] <= bars["bid"]).all()
    assert (bars["high"] >= bars["ask"]).all()
    assert bars["last"].isin(pd.concat([bars["bid"], bars["ask"]])).all()
    assert (bars["buy_volume"] + bars["sell_volume"] == bars["volume"]).all()
    assert (bars["trades"] <= bars["volume"]).all()
    assert (bars["trades"] >= 1).all()
    assert (bars[["bid_size", "ask_size"]] >= 1).all().all()


def test_timestamps_inside_session(small_market: MarketData) -> None:
    ts = small_market.bars["ts"]
    seconds = ts.dt.hour * 3600 + ts.dt.minute * 60 + ts.dt.second
    assert seconds.min() == 9 * 3600 + 30 * 60 + 10  # first bar closes at 09:30:10
    assert seconds.max() == 16 * 3600  # last bar closes at 16:00:00


def test_two_contracts_overlap_around_roll(small_market: MarketData) -> None:
    bars = small_market.bars
    per_session = bars.groupby("session_date")["contract"].nunique()
    assert per_session.max() == 2
    assert per_session.iloc[-1] == 1  # after expiry only one month trades
    # the deferred month is thinner and wider
    sec = bars.loc[~bars["is_active"]]
    act = bars.loc[bars["is_active"]]
    assert sec["volume"].mean() < act["volume"].mean()
    assert (sec["ask"] - sec["bid"]).mean() > (act["ask"] - act["bid"]).mean()


def test_carry_puts_deferred_above_front(small_market: MarketData) -> None:
    bars = small_market.bars
    first = bars.loc[bars["ts"] == bars["ts"].iloc[0]]
    mids = ((first["bid"] + first["ask"]) / 2).to_numpy()
    assert mids[1] - mids[0] > 20  # three months of 3% carry at 5000 is ~37 points


def test_events_table_matches_sessions(small_market: MarketData) -> None:
    ev, sess = small_market.events, small_market.sessions
    assert len(ev) == int(sess["has_event"].sum())
    assert (ev["release_ts"].dt.hour == 10).all()


@pytest.mark.parametrize("n_sessions", [2, 3])
def test_tiny_markets_generate(small_settings: Settings, n_sessions: int) -> None:
    market = small_settings.market.model_copy(update={"n_sessions": n_sessions})
    m = generate_market(small_settings.model_copy(update={"market": market}))
    assert m.sessions.shape[0] == n_sessions
