"""Order flow: the latent informed flow (the planted edge), noise flow and volumes.

Structural model per bar ``t``::

    f_t  = phi * f_{t-1} + sqrt(1 - phi^2) * e_t        latent informed flow, unit variance
    n_t  ~ N(0, 1)                                       uninformed (noise) flow
    x_t  = (w * f_t + n_t) / sqrt(w^2 + 1)               observed standardized flow
    I_t  = tanh(gain * x_t)                              aggressor imbalance in (-1, 1)
    r_t  = sigma_t * (kappa * f_{t-1} + zeta * n_t + sqrt(1 - kappa^2 - zeta^2) * eps_t)

Noise flow moves the price permanently in the same bar (``zeta``) but carries
no information about the future. Informed flow is persistent, so last bar's
imbalance weakly predicts the next bars' returns (``kappa``): a small gross
edge that costs can eat.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from edgecosts.config import FlowSignalSpec, VolumeSpec
from edgecosts.market.processes import ar1_path, half_life_to_phi

FloatArray = np.ndarray
IntArray = np.ndarray


@dataclass(frozen=True)
class FlowPaths:
    informed: FloatArray
    noise: FloatArray
    imbalance: FloatArray


def flow_paths(
    spec: FlowSignalSpec, n: int, bar_seconds: int, rng: np.random.Generator
) -> FlowPaths:
    phi = half_life_to_phi(spec.half_life_minutes * 60.0 / bar_seconds)
    informed = ar1_path(n, phi, 1.0, rng)
    noise = rng.standard_normal(n)
    w = spec.informed_weight
    observed = (w * informed + noise) / np.sqrt(w * w + 1.0)
    imbalance = np.tanh(spec.imbalance_gain * observed)
    return FlowPaths(informed=informed, noise=noise, imbalance=imbalance)


def efficient_returns(
    spec: FlowSignalSpec, sigma: FloatArray, flow: FlowPaths, rng: np.random.Generator
) -> FloatArray:
    """Per-bar log returns of the efficient price (before jumps and overnight moves)."""
    kappa, zeta = spec.predictive_strength, spec.noise_flow_impact
    resid = np.sqrt(1.0 - kappa * kappa - zeta * zeta)
    lagged_informed = np.concatenate([[0.0], flow.informed[:-1]])
    eps = rng.standard_normal(sigma.shape[0])
    return np.asarray(sigma * (kappa * lagged_informed + zeta * flow.noise + resid * eps))


@dataclass(frozen=True)
class Volumes:
    volume: IntArray
    buy: IntArray
    sell: IntArray
    trades: IntArray


def bar_volumes(
    spec: VolumeSpec,
    vol_level: FloatArray,
    share: FloatArray,
    imbalance: FloatArray,
    rng: np.random.Generator,
) -> Volumes:
    """Poisson volume that scales with volatility, split into aggressor buys and sells."""
    noise = np.exp(spec.noise_sd * rng.standard_normal(vol_level.shape[0]) - spec.noise_sd**2 / 2)
    lam = spec.mean_per_bar * np.power(vol_level, spec.vol_elasticity) * noise * share
    volume = np.maximum(rng.poisson(lam), 1)
    buy = rng.binomial(volume, (1.0 + imbalance) / 2.0)
    sell = volume - buy
    extra = rng.poisson((volume - 1) / spec.mean_trade_size)
    trades = np.minimum(volume, 1 + extra)
    as_int = np.int32
    return Volumes(
        volume=volume.astype(as_int),
        buy=buy.astype(as_int),
        sell=sell.astype(as_int),
        trades=trades.astype(as_int),
    )
