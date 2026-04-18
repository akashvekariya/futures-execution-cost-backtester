"""The generator must reproduce the stylized facts the platform claims to handle."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from edgecosts.config import Settings
from edgecosts.market.continuous import active_bars
from edgecosts.market.generator import MarketData


@pytest.fixture(scope="module")
def act(medium_market: MarketData) -> pd.DataFrame:
    bars = active_bars(medium_market.bars)
    bars["ret"] = bars.groupby("session")["mid"].diff()
    return bars


def test_u_shaped_volatility_and_volume(act: pd.DataFrame) -> None:
    bucket = act["bar"] // 180  # 30-minute buckets
    abs_ret = act["ret"].abs().groupby(bucket).mean()
    volume = act["volume"].groupby(bucket).mean()
    middle = abs_ret.iloc[4:9].mean()
    assert abs_ret.iloc[0] > 1.2 * middle
    assert abs_ret.iloc[-1] > 1.1 * middle
    assert volume.iloc[0] > 1.2 * volume.iloc[4:9].mean()


def test_volatility_clusters(act: pd.DataFrame) -> None:
    abs_ret = act["ret"].abs().fillna(0.0)
    for lag in (1, 30, 360):
        assert abs_ret.autocorr(lag) > 0.1


def test_spreads_widen_with_volatility(act: pd.DataFrame, medium_market: MarketData) -> None:
    truth = medium_market.truth
    spread = (act["ask"] - act["bid"]).to_numpy()
    assert np.corrcoef(spread, truth["sigma"].to_numpy())[0, 1] > 0.3


def test_event_jumps_and_pre_event_spreads(act: pd.DataFrame, medium_market: MarketData) -> None:
    ev_sessions = set(medium_market.events["session"])
    assert ev_sessions, "fixture should contain at least one event session"
    is_ev = act["session"].isin(ev_sessions)
    release = act["bar"] == 180
    jump_size = act.loc[is_ev & release, "ret"].abs().mean()
    normal = act.loc[~is_ev & release, "ret"].abs().mean()
    assert jump_size > 3 * normal
    pre = act["bar"].between(170, 179)
    spread = act["ask"] - act["bid"]
    assert spread[is_ev & pre].mean() > 1.3 * spread[~is_ev & pre].mean()


def test_microstructure_noise_mean_reverts(act: pd.DataFrame) -> None:
    assert act["ret"].fillna(0.0).autocorr(1) < 0.0


def test_planted_signal_is_weak_but_real(act: pd.DataFrame, medium_settings: Settings) -> None:
    """Order-flow imbalance over the last 2 minutes predicts the next 5 minutes, weakly."""
    by = act.groupby("session")
    signed = (act["buy_volume"] - act["sell_volume"]).groupby(act["session"])
    ofi = signed.transform(lambda x: x.rolling(12).sum()) / by["volume"].transform(
        lambda x: x.rolling(12).sum()
    )
    fwd = by["mid"].shift(-30) - act["mid"]
    ok = ofi.notna() & fwd.notna()
    ic = np.corrcoef(ofi[ok], fwd[ok])[0, 1]
    # weak: far from tradeable on its own, but clearly non-zero over 90k bars
    assert 0.03 < ic < 0.15
    # a one-sigma informed flow moves the next bar by at most a tenth of its sd
    assert medium_settings.market.flow.predictive_strength <= 0.1


def test_truth_kappa_recovered(medium_market: MarketData, medium_settings: Settings) -> None:
    t = medium_market.truth
    logp = np.log(t["efficient_price"].to_numpy())
    r = np.diff(logp) - t["jump"].to_numpy()[1:]
    z = r / t["sigma"].to_numpy()[1:]
    first_bar = t["bar"].to_numpy()[1:] == 0
    f_lag = t["informed_flow"].to_numpy()[:-1]
    est = np.corrcoef(f_lag[~first_bar], z[~first_bar])[0, 1]
    assert est == pytest.approx(medium_settings.market.flow.predictive_strength, abs=0.012)
