from __future__ import annotations

import numpy as np
import pytest

from edgecosts.config import EventSpec, IntradayProfileSpec, RegimeSpec, SessionSpec
from edgecosts.market.processes import (
    ar1_path,
    bridge_excursion,
    event_effects,
    half_life_to_phi,
    intraday_variance_profile,
    regime_path,
    regime_vol_multipliers,
)


def test_half_life_to_phi() -> None:
    phi = half_life_to_phi(10)
    assert phi**10 == pytest.approx(0.5)
    with pytest.raises(ValueError, match="positive"):
        half_life_to_phi(0)


def test_ar1_path_has_target_moments() -> None:
    rng = np.random.default_rng(0)
    x = ar1_path(200_000, 0.9, 2.0, rng)
    assert x.std() == pytest.approx(2.0, rel=0.05)
    assert np.corrcoef(x[1:], x[:-1])[0, 1] == pytest.approx(0.9, abs=0.01)
    with pytest.raises(ValueError, match="phi"):
        ar1_path(10, 1.0, 1.0, rng)


def test_profile_is_u_shaped_with_unit_mean() -> None:
    u = intraday_variance_profile(IntradayProfileSpec(), SessionSpec())
    assert u.mean() == pytest.approx(1.0)
    mid = len(u) // 2
    assert u[0] > u[mid]
    assert u[-1] > u[mid]
    assert u[0] > u[-1]  # open is the louder end with the default amplitudes


def test_regimes_persist_and_multipliers_normalise() -> None:
    spec = RegimeSpec(vol_multipliers=(0.5, 1.0, 2.0), stay_probability=0.95)
    m = regime_vol_multipliers(spec)
    assert np.mean(m**2) == pytest.approx(1.0)
    states = regime_path(spec, 20_000, np.random.default_rng(1))
    stay = np.mean(states[1:] == states[:-1])
    assert stay == pytest.approx(0.95, abs=0.01)
    assert set(np.unique(states)) == {0, 1, 2}


def test_single_regime_never_switches() -> None:
    states = regime_path(RegimeSpec(vol_multipliers=(1.0,)), 50, np.random.default_rng(2))
    assert (states == 0).all()


def test_bridge_excursion_matches_closed_form() -> None:
    rng = np.random.default_rng(3)
    n = 200_000
    start, end, sigma = np.zeros(n), np.full(n, 0.5), np.ones(n)
    x = bridge_excursion(start, end, sigma, rng.random(n))
    assert (x >= 0).all()
    for level in (0.25, 0.5, 1.0):
        expected = np.exp(-2 * level * (level + 0.5))
        assert np.mean(x > level) == pytest.approx(expected, abs=0.005)


def test_event_effects_shape_and_timing() -> None:
    sess = SessionSpec()
    spec = EventSpec(probability=1.0, jump_sd_bps=30)
    ev = event_effects(spec, sess, 3, np.random.default_rng(4))
    n = sess.n_bars
    assert ev.release_bar == 180  # 10:00 is 30 minutes after a 09:30 open at 10 s bars
    vol = ev.vol_mult.reshape(3, n)
    spread = ev.spread_mult.reshape(3, n)
    depth = ev.depth_mult.reshape(3, n)
    assert vol[0, 180] == pytest.approx(spec.vol_multiplier)
    assert vol[0, 179] == 1.0
    assert vol[0, -1] < 1.01
    assert spread[0, 170] == spec.spread_multiplier
    assert depth[0, 170] == spec.depth_multiplier
    jumps = ev.jump.reshape(3, n)
    assert (jumps[:, 180] != 0).all()
    assert np.count_nonzero(jumps) == 3


def test_event_outside_session_rejected() -> None:
    from datetime import time

    with pytest.raises(ValueError, match="inside the session"):
        event_effects(
            EventSpec(release_time=time(8, 0)), SessionSpec(), 2, np.random.default_rng(0)
        )
