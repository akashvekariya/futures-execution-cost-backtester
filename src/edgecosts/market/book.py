"""Top of book for one contract: noisy mid, tick-grid quotes, depth and intra-bar range.

Prices are built in integer ticks and only converted to price units at the
end, so ``ask - bid`` is always an exact multiple of the tick size.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from edgecosts.config import MarketSpec
from edgecosts.market.flow import Volumes
from edgecosts.market.processes import ar1_path, bridge_excursion

FloatArray = np.ndarray


@dataclass(frozen=True)
class QuoteStreams:
    noise: np.random.Generator
    spread: np.random.Generator
    depth: np.random.Generator
    extremes: np.random.Generator
    last: np.random.Generator


@dataclass(frozen=True)
class ContractBlock:
    """Inputs for one contract's rows, in time order."""

    fair: FloatArray  # fair price in index points (efficient price plus carry)
    sigma_price: FloatArray  # per-bar standard deviation in index points
    vol_level: FloatArray  # sigma relative to its long-run mean
    spread_mult: FloatArray
    depth_mult: FloatArray
    secondary: np.ndarray  # True while this is not the active contract
    first_bar: np.ndarray  # True on the first bar of each session


def round_half_up(x: FloatArray) -> FloatArray:
    """Round to the nearest integer with ties up, so round(x + k) == round(x) + k."""
    return np.floor(x + 0.5)


def _lognormal(rng: np.random.Generator, sd: float, n: int) -> FloatArray:
    return np.asarray(np.exp(sd * rng.standard_normal(n) - sd * sd / 2.0))


def _spread_ticks(block: ContractBlock, market: MarketSpec, rng: np.random.Generator) -> FloatArray:
    spec = market.spread
    raw = (
        spec.base_ticks
        * np.power(block.vol_level, spec.vol_elasticity)
        * block.spread_mult
        * _lognormal(rng, spec.noise_sd, block.fair.shape[0])
        + spec.deferred_extra_ticks * block.secondary
    )
    return np.asarray(np.clip(round_half_up(raw), 1, spec.max_ticks), dtype=float)


def _depth(block: ContractBlock, market: MarketSpec, rng: np.random.Generator) -> FloatArray:
    spec = market.depth
    n = int(block.fair.shape[0])
    scale = (
        spec.mean_contracts
        * np.power(block.vol_level, spec.vol_elasticity)
        * block.depth_mult
        * np.where(block.secondary, spec.deferred_multiplier, 1.0)
    )
    return np.asarray(np.maximum(round_half_up(scale * _lognormal(rng, spec.noise_sd, n)), 1))


def _range_ticks(
    bid_t: FloatArray,
    ask_t: FloatArray,
    first_bar: np.ndarray,
    wick: tuple[FloatArray, FloatArray],
    sizes: tuple[FloatArray, FloatArray],
    volumes: Volumes,
) -> tuple[FloatArray, FloatArray]:
    """Traded high/low in ticks, consistent with volume and displayed depth.

    Prints span the touch levels seen at the start and end of the bar. A wick
    beyond them needs aggressive volume to consume whole queues: it reaches at
    most ``floor(aggressive volume / displayed depth)`` extra levels, however
    far the latent mid wandered inside the bar.
    """
    up_ticks, down_ticks = wick
    bid_size, ask_size = sizes
    prev_bid = np.where(first_bar, bid_t, np.roll(bid_t, 1))
    prev_ask = np.where(first_bar, ask_t, np.roll(ask_t, 1))
    depth_levels_up = np.floor(volumes.buy / np.maximum(ask_size, 1))
    depth_levels_down = np.floor(volumes.sell / np.maximum(bid_size, 1))
    high_t = np.maximum(prev_ask, ask_t) + np.minimum(up_ticks, depth_levels_up)
    low_t = np.minimum(prev_bid, bid_t) - np.minimum(down_ticks, depth_levels_down)
    # without aggressors on a side there is no print beyond the closing quote
    high_t = np.where(volumes.buy > 0, high_t, ask_t)
    low_t = np.where(volumes.sell > 0, low_t, bid_t)
    return high_t, low_t


def quote_block(
    block: ContractBlock,
    volumes: Volumes,
    market: MarketSpec,
    tick: float,
    streams: QuoteStreams,
) -> dict[str, np.ndarray]:
    """Bid/ask, displayed sizes, traded high/low and last price for one contract."""
    n = int(block.fair.shape[0])
    noise = ar1_path(
        n, market.noise.persistence, market.noise.mid_noise_ticks * tick, streams.noise
    )
    mid = block.fair + noise
    spread = _spread_ticks(block, market, streams.spread)
    bid_t = round_half_up(mid / tick - spread / 2.0)
    ask_t = bid_t + spread
    bid_size = _depth(block, market, streams.depth)
    ask_size = _depth(block, market, streams.depth)

    prev_mid = np.where(block.first_bar, mid, np.roll(mid, 1))
    up = bridge_excursion(prev_mid, mid, block.sigma_price, streams.extremes.random(size=n))
    down = bridge_excursion(prev_mid, mid, block.sigma_price, streams.extremes.random(size=n))
    wick = (np.floor(up / tick), np.floor(down / tick))
    high_t, low_t = _range_ticks(bid_t, ask_t, block.first_bar, wick, (bid_size, ask_size), volumes)

    buy_share = volumes.buy / np.maximum(volumes.volume, 1)
    last_t = np.where(streams.last.random(size=n) < buy_share, ask_t, bid_t)

    return {
        "bid": bid_t * tick,
        "ask": ask_t * tick,
        "bid_size": bid_size.astype(np.int32),
        "ask_size": ask_size.astype(np.int32),
        "high": high_t * tick,
        "low": low_t * tick,
        "last": last_t * tick,
    }
