"""Stochastic building blocks: AR(1) paths, regimes, the U-shape and scheduled events.

Everything here is vectorised. AR(1) recursions run through
``scipy.signal.lfilter`` so a 1.2M-bar path takes milliseconds.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import lfilter

from edgecosts.config import (
    EventSpec,
    IntradayProfileSpec,
    RegimeSpec,
    SessionSpec,
    StochVolSpec,
)

FloatArray = np.ndarray


def half_life_to_phi(half_life_bars: float) -> float:
    """AR(1) coefficient whose impulse response halves after ``half_life_bars``."""
    if half_life_bars <= 0:
        raise ValueError("half life must be positive")
    return float(0.5 ** (1.0 / half_life_bars))


def ar1_path(n: int, phi: float, sd: float, rng: np.random.Generator) -> FloatArray:
    """Stationary AR(1) with unconditional standard deviation ``sd``."""
    if not 0.0 <= phi < 1.0:
        raise ValueError("phi must be in [0, 1)")
    shocks = rng.standard_normal(n)
    x0 = rng.standard_normal() * sd
    gain = np.sqrt(1.0 - phi * phi) * sd
    path, _ = lfilter([gain], [1.0, -phi], shocks, zi=[phi * x0])
    return np.asarray(path, dtype=float)


def intraday_variance_profile(spec: IntradayProfileSpec, session: SessionSpec) -> FloatArray:
    """U-shaped variance multiplier per bar, normalised to mean 1."""
    minutes = (np.arange(session.n_bars) + 0.5) * session.bar_seconds / 60.0
    total = session.seconds / 60.0
    u = (
        1.0
        + spec.open_amplitude * np.exp(-minutes / spec.open_decay_minutes)
        + spec.close_amplitude * np.exp(-(total - minutes) / spec.close_decay_minutes)
    )
    return np.asarray(u / u.mean(), dtype=float)


def regime_vol_multipliers(spec: RegimeSpec) -> FloatArray:
    """Regime vol levels rescaled so the stationary mean variance multiplier is 1."""
    m = np.asarray(spec.vol_multipliers, dtype=float)
    return np.asarray(m / np.sqrt(np.mean(m * m)), dtype=float)


def regime_path(spec: RegimeSpec, n_sessions: int, rng: np.random.Generator) -> np.ndarray:
    """Symmetric Markov chain over regimes, one state per session."""
    k = len(spec.vol_multipliers)
    states = np.empty(n_sessions, dtype=np.int64)
    states[0] = rng.integers(k)
    draws = rng.random(n_sessions)
    jumps = rng.integers(1, max(k, 2), size=n_sessions)
    for i in range(1, n_sessions):
        if k == 1 or draws[i] < spec.stay_probability:
            states[i] = states[i - 1]
        else:
            states[i] = (states[i - 1] + jumps[i]) % k
    return states


def stoch_vol_multiplier(
    spec: StochVolSpec, n: int, bar_seconds: int, rng: np.random.Generator
) -> FloatArray:
    """Log-AR(1) volatility multiplier with E[multiplier^2] = 1."""
    phi = half_life_to_phi(spec.half_life_minutes * 60.0 / bar_seconds)
    x = ar1_path(n, phi, spec.stationary_sd, rng)
    return np.asarray(np.exp(x - spec.stationary_sd**2), dtype=float)


@dataclass(frozen=True)
class EventEffects:
    """Per-bar multipliers from scheduled events (flattened sessions x bars)."""

    has_event: np.ndarray
    release_bar: int
    vol_mult: FloatArray
    spread_mult: FloatArray
    depth_mult: FloatArray
    jump: FloatArray


def _release_bar(spec: EventSpec, session: SessionSpec) -> int:
    open_s = session.open_time.hour * 3600 + session.open_time.minute * 60
    rel_s = spec.release_time.hour * 3600 + spec.release_time.minute * 60
    bar = (rel_s - open_s) // session.bar_seconds
    if not 0 <= bar < session.n_bars:
        raise ValueError("event release_time must fall inside the session")
    return int(bar)


def event_effects(
    spec: EventSpec, session: SessionSpec, n_sessions: int, rng: np.random.Generator
) -> EventEffects:
    """Jump at the release bar; spreads widen and depth thins just before; vol decays after."""
    n_bars = session.n_bars
    release = _release_bar(spec, session)
    has_event = rng.random(n_sessions) < spec.probability
    jumps = rng.standard_normal(n_sessions) * spec.jump_sd_bps * 1e-4

    offsets = np.arange(n_bars) - release
    tau = max(session.bars_for_minutes(spec.decay_minutes), 1)
    decay = np.where(offsets >= 0, np.exp(-np.clip(offsets, 0, None) / tau), 0.0)
    pre = (offsets < 0) & (offsets >= -session.bars_for_minutes(spec.pre_event_minutes))

    vol_day = 1.0 + (spec.vol_multiplier - 1.0) * decay
    spread_day = np.where(pre, spec.spread_multiplier, 1.0 + (spec.spread_multiplier - 1.0) * decay)
    depth_day = np.where(pre, spec.depth_multiplier, 1.0 - (1.0 - spec.depth_multiplier) * decay)

    mask = has_event[:, None]
    jump = np.zeros((n_sessions, n_bars))
    jump[:, release] = np.where(has_event, jumps, 0.0)
    return EventEffects(
        has_event=has_event,
        release_bar=release,
        vol_mult=np.where(mask, vol_day[None, :], 1.0).ravel(),
        spread_mult=np.where(mask, spread_day[None, :], 1.0).ravel(),
        depth_mult=np.where(mask, depth_day[None, :], 1.0).ravel(),
        jump=jump.ravel(),
    )


def bridge_excursion(
    start: FloatArray, end: FloatArray, sigma: FloatArray, u: FloatArray
) -> FloatArray:
    """Sample how far a Brownian bridge rises above ``max(start, end)``.

    Exact inverse-CDF draw: P(max > max(a, b) + x) = exp(-2 x (x + |b - a|) / sigma^2).
    """
    d = np.abs(end - start)
    u = np.clip(u, 1e-12, 1.0)
    return np.asarray((-d + np.sqrt(d * d - 2.0 * sigma * sigma * np.log(u))) / 2.0, dtype=float)
