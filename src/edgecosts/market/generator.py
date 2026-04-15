"""Seeded, deterministic synthetic market for a fictional index future.

``generate_market(settings)`` returns bar data for every listed contract
(two months overlap around each roll), the roll schedule, the public event
calendar and a ``truth`` table with the latent state (volatility, informed
flow, efficient price) that real data never gives you. Strategies only ever
see ``bars``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from edgecosts.config import Settings
from edgecosts.market.book import ContractBlock, QuoteStreams, quote_block
from edgecosts.market.calendar import roll_schedule, session_dates
from edgecosts.market.flow import FlowPaths, Volumes, bar_volumes, efficient_returns, flow_paths
from edgecosts.market.processes import (
    EventEffects,
    event_effects,
    intraday_variance_profile,
    regime_path,
    regime_vol_multipliers,
    stoch_vol_multiplier,
)

TRADING_DAYS = 252
STREAMS = (
    "regimes",
    "stoch_vol",
    "events",
    "flow",
    "returns",
    "overnight",
    "noise",
    "spread",
    "depth",
    "volume",
    "extremes",
    "last",
)
BAR_COLUMNS = (
    "ts",
    "session_date",
    "session",
    "bar",
    "contract",
    "is_active",
    "bid",
    "ask",
    "bid_size",
    "ask_size",
    "high",
    "low",
    "last",
    "volume",
    "buy_volume",
    "sell_volume",
    "trades",
)


@dataclass(frozen=True)
class MarketData:
    bars: pd.DataFrame
    rolls: pd.DataFrame
    events: pd.DataFrame
    sessions: pd.DataFrame
    truth: pd.DataFrame


@dataclass(frozen=True)
class IndexPaths:
    """Latent index-level state, flattened over sessions x bars."""

    sigma: np.ndarray
    vol_level: np.ndarray
    flow: FlowPaths
    log_price: np.ndarray
    events: EventEffects
    regimes: np.ndarray


def make_streams(seed: int) -> dict[str, np.random.Generator]:
    """Independent child generators per component, so components never share draws."""
    children = np.random.SeedSequence(seed).spawn(len(STREAMS))
    return {
        name: np.random.default_rng(child) for name, child in zip(STREAMS, children, strict=True)
    }


def _sigma_path(
    settings: Settings, n_sessions: int, rngs: dict[str, np.random.Generator]
) -> tuple[np.ndarray, np.ndarray, EventEffects]:
    m, sess = settings.market, settings.session
    n_bars = sess.n_bars
    daily_var = m.annual_vol**2 / TRADING_DAYS
    base = np.sqrt((1.0 - m.overnight_var_share) * daily_var / n_bars)
    profile = np.tile(np.sqrt(intraday_variance_profile(m.profile, sess)), n_sessions)
    regimes = regime_path(m.regimes, n_sessions, rngs["regimes"])
    regime_mult = np.repeat(regime_vol_multipliers(m.regimes)[regimes], n_bars)
    sv = stoch_vol_multiplier(m.stoch_vol, n_sessions * n_bars, sess.bar_seconds, rngs["stoch_vol"])
    events = event_effects(m.events, sess, n_sessions, rngs["events"])
    sigma = base * profile * regime_mult * sv * events.vol_mult
    return sigma, regimes, events


def index_paths(
    settings: Settings, n_sessions: int, rngs: dict[str, np.random.Generator]
) -> IndexPaths:
    m, n_bars = settings.market, settings.session.n_bars
    sigma, regimes, events = _sigma_path(settings, n_sessions, rngs)
    flow = flow_paths(m.flow, sigma.shape[0], settings.session.bar_seconds, rngs["flow"])
    returns = efficient_returns(m.flow, sigma, flow, rngs["returns"]) + events.jump

    overnight_sd = np.sqrt(m.overnight_var_share * m.annual_vol**2 / TRADING_DAYS)
    regime_mult = regime_vol_multipliers(m.regimes)[regimes]
    gaps = overnight_sd * regime_mult * rngs["overnight"].standard_normal(n_sessions)
    gaps[0] = 0.0
    returns[::n_bars] += gaps

    log_price = np.log(m.initial_price) + np.cumsum(returns)
    return IndexPaths(
        sigma=sigma,
        vol_level=sigma / sigma.mean(),
        flow=flow,
        log_price=log_price,
        events=events,
        regimes=regimes,
    )


def listing_frame(schedule: pd.DataFrame, n_bars: int) -> pd.DataFrame:
    """One row per (session, bar, listed contract) with its volume share."""
    parts = []
    has_secondary = schedule["secondary"].notna().to_numpy()
    sec_share = schedule["secondary_share"].fillna(0.0).to_numpy()
    for role in ("active", "secondary"):
        sessions = (
            np.flatnonzero(has_secondary) if role == "secondary" else np.arange(len(schedule))
        )
        share = sec_share[sessions] if role == "secondary" else 1.0 - sec_share[sessions]
        part = pd.DataFrame(
            {
                "session": np.repeat(sessions, n_bars),
                "bar": np.tile(np.arange(n_bars), len(sessions)),
                "contract": np.repeat(schedule[role].to_numpy()[sessions], n_bars),
                "expiry": np.repeat(schedule[f"{role}_expiry"].to_numpy()[sessions], n_bars),
                "is_active": role == "active",
                "share": np.repeat(share, n_bars),
            }
        )
        parts.append(part)
    rows = pd.concat(parts, ignore_index=True)
    rows["g"] = rows["session"] * n_bars + rows["bar"]
    return rows.sort_values(["contract", "g"], kind="stable").reset_index(drop=True)


def _quote_streams(rngs: dict[str, np.random.Generator]) -> QuoteStreams:
    return QuoteStreams(
        noise=rngs["noise"],
        spread=rngs["spread"],
        depth=rngs["depth"],
        extremes=rngs["extremes"],
        last=rngs["last"],
    )


def _contract_quotes(
    settings: Settings,
    rows: pd.DataFrame,
    paths: IndexPaths,
    volumes: Volumes,
    dates: np.ndarray,
    streams: QuoteStreams,
) -> dict[str, np.ndarray]:
    """Quotes for every listed contract; ``rows`` must be sorted by (contract, g)."""
    tick = settings.contract.tick_size
    g = rows["g"].to_numpy()
    tau = (rows["expiry"].to_numpy() - dates[rows["session"].to_numpy()]) / np.timedelta64(365, "D")
    fair = np.exp(paths.log_price[g] + settings.market.carry_rate * tau.astype(float))
    first_bar = rows["bar"].to_numpy() == 0
    secondary = ~rows["is_active"].to_numpy()
    quotes: dict[str, list[np.ndarray]] = {}
    for idx in rows.groupby("contract", sort=True, observed=True).indices.values():
        block = ContractBlock(
            fair=fair[idx],
            sigma_price=paths.sigma[g[idx]] * fair[idx],
            vol_level=paths.vol_level[g[idx]],
            spread_mult=paths.events.spread_mult[g[idx]],
            depth_mult=paths.events.depth_mult[g[idx]],
            secondary=secondary[idx],
            first_bar=first_bar[idx],
        )
        vols = Volumes(
            volumes.volume[idx], volumes.buy[idx], volumes.sell[idx], volumes.trades[idx]
        )
        for key, arr in quote_block(block, vols, settings.market, tick, streams).items():
            quotes.setdefault(key, []).append(arr)
    return {k: np.concatenate(v) for k, v in quotes.items()}


def _timestamps(settings: Settings, dates: np.ndarray, rows: pd.DataFrame) -> np.ndarray:
    sess = settings.session
    open_offset = np.timedelta64(sess.open_time.hour * 3600 + sess.open_time.minute * 60, "s")
    bar_end = (rows["bar"].to_numpy() + 1) * np.timedelta64(sess.bar_seconds, "s")
    return np.asarray(
        dates[rows["session"].to_numpy()] + open_offset + bar_end, dtype="datetime64[ns]"
    )


def _assemble_bars(
    settings: Settings,
    rows: pd.DataFrame,
    quotes: dict[str, np.ndarray],
    volumes: Volumes,
    dates: np.ndarray,
) -> pd.DataFrame:
    bars = pd.DataFrame(
        {
            "ts": _timestamps(settings, dates, rows),
            "session_date": dates[rows["session"].to_numpy()].astype("datetime64[ns]"),
            "session": rows["session"].to_numpy().astype(np.int32),
            "bar": rows["bar"].to_numpy().astype(np.int16),
            "contract": pd.Categorical(rows["contract"].to_numpy()),
            "is_active": rows["is_active"].to_numpy(),
            **quotes,
            "volume": volumes.volume,
            "buy_volume": volumes.buy,
            "sell_volume": volumes.sell,
            "trades": volumes.trades,
        }
    )
    bars = bars.sort_values(["ts", "is_active"], ascending=[True, False], kind="stable")
    return bars.loc[:, list(BAR_COLUMNS)].reset_index(drop=True)


def _side_tables(
    settings: Settings, paths: IndexPaths, dates: np.ndarray
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    n_bars = settings.session.n_bars
    n_sessions = dates.shape[0]
    ev = paths.events
    release_offset = np.timedelta64(
        settings.market.events.release_time.hour * 3600
        + settings.market.events.release_time.minute * 60,
        "s",
    )
    sessions = pd.DataFrame(
        {
            "session": np.arange(n_sessions, dtype=np.int32),
            "session_date": dates.astype("datetime64[ns]"),
            "regime": paths.regimes.astype(np.int8),
            "has_event": ev.has_event,
        }
    )
    hit = np.flatnonzero(ev.has_event)
    events = pd.DataFrame(
        {
            "session": hit.astype(np.int32),
            "session_date": dates[hit].astype("datetime64[ns]"),
            "release_ts": (dates[hit] + release_offset).astype("datetime64[ns]"),
            "release_bar": np.full(hit.shape[0], ev.release_bar, dtype=np.int16),
        }
    )
    truth = pd.DataFrame(
        {
            "session": np.repeat(np.arange(n_sessions, dtype=np.int32), n_bars),
            "bar": np.tile(np.arange(n_bars, dtype=np.int16), n_sessions),
            "sigma": paths.sigma,
            "informed_flow": paths.flow.informed,
            "imbalance": paths.flow.imbalance,
            "efficient_price": np.exp(paths.log_price),
            "jump": ev.jump,
        }
    )
    return sessions, events, truth


def generate_market(settings: Settings) -> MarketData:
    """Generate the full synthetic market. Same settings and seed give identical output."""
    rngs = make_streams(settings.seed)
    days = session_dates(settings.market.start_date, settings.market.n_sessions)
    dates = days.to_numpy().astype("datetime64[D]")
    schedule = roll_schedule(settings.contract, days)
    paths = index_paths(settings, len(days), rngs)
    rows = listing_frame(schedule, settings.session.n_bars)
    g = rows["g"].to_numpy()
    volumes = bar_volumes(
        settings.market.volume,
        paths.vol_level[g],
        rows["share"].to_numpy(),
        paths.flow.imbalance[g],
        rngs["volume"],
    )
    quotes = _contract_quotes(settings, rows, paths, volumes, dates, _quote_streams(rngs))
    bars = _assemble_bars(settings, rows, quotes, volumes, dates)
    sessions, events, truth = _side_tables(settings, paths, dates)
    return MarketData(bars=bars, rolls=schedule, events=events, sessions=sessions, truth=truth)
