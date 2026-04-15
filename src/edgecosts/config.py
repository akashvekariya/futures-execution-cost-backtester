"""Typed, validated configuration loaded from YAML.

Every knob of the platform lives in one YAML file (``configs/default.yaml``).
The models below are frozen pydantic models, so a loaded ``Settings`` object is
immutable and can be hashed into run manifests.
"""

from __future__ import annotations

import hashlib
import json
from datetime import date, time
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class FeeSchedule(_Frozen):
    """Per-contract, per-side fees in the contract currency (never negative)."""

    exchange: float = Field(ge=0.0)
    clearing: float = Field(ge=0.0)
    broker: float = Field(ge=0.0)

    @property
    def per_side(self) -> float:
        return self.exchange + self.clearing + self.broker


class ContractSpec(_Frozen):
    """A fictional index-future-like contract. Values are invented, not real."""

    root: str = Field(min_length=1, max_length=8)
    description: str
    tick_size: float = Field(gt=0.0)
    multiplier: float = Field(gt=0.0)
    currency: str
    fees: FeeSchedule
    expiry_months: tuple[int, ...] = (3, 6, 9, 12)
    expiry_weekday: int = Field(default=4, ge=0, le=4)
    expiry_nth_weekday: int = Field(default=3, ge=1, le=4)
    roll_days_before_expiry: int = Field(default=8, ge=1, le=30)
    listing_lead_sessions: int = Field(default=5, ge=1, le=20)

    @property
    def tick_value(self) -> float:
        return self.tick_size * self.multiplier

    @model_validator(mode="after")
    def _months_valid(self) -> ContractSpec:
        if not self.expiry_months or any(m < 1 or m > 12 for m in self.expiry_months):
            raise ValueError("expiry_months must be calendar months 1..12")
        return self


class SessionSpec(_Frozen):
    open_time: time = time(9, 30)
    close_time: time = time(16, 0)
    bar_seconds: int = Field(default=10, ge=1, le=300)

    @property
    def seconds(self) -> int:
        start = self.open_time.hour * 3600 + self.open_time.minute * 60
        end = self.close_time.hour * 3600 + self.close_time.minute * 60
        return end - start

    @property
    def n_bars(self) -> int:
        return self.seconds // self.bar_seconds

    def bars_for_minutes(self, minutes: float) -> int:
        return round(minutes * 60 / self.bar_seconds)

    @model_validator(mode="after")
    def _divisible(self) -> SessionSpec:
        if self.seconds <= 0 or self.seconds % self.bar_seconds:
            raise ValueError("session length must be a positive multiple of bar_seconds")
        return self


class IntradayProfileSpec(_Frozen):
    """U-shape: 1 + open_amp * exp(-t/open_decay) + close_amp * exp(-(T-t)/close_decay)."""

    open_amplitude: float = Field(default=1.5, ge=0.0)
    open_decay_minutes: float = Field(default=25.0, gt=0.0)
    close_amplitude: float = Field(default=0.8, ge=0.0)
    close_decay_minutes: float = Field(default=20.0, gt=0.0)


class RegimeSpec(_Frozen):
    """Daily Markov regime switching on the volatility level."""

    vol_multipliers: tuple[float, ...] = (0.75, 1.0, 1.7)
    stay_probability: float = Field(default=0.92, gt=0.0, lt=1.0)

    @model_validator(mode="after")
    def _positive(self) -> RegimeSpec:
        if len(self.vol_multipliers) < 1 or min(self.vol_multipliers) <= 0:
            raise ValueError("vol_multipliers must be positive")
        return self


class StochVolSpec(_Frozen):
    """Intraday log-volatility AR(1): clustering inside the session."""

    half_life_minutes: float = Field(default=30.0, gt=0.0)
    stationary_sd: float = Field(default=0.25, ge=0.0, le=1.5)


class EventSpec(_Frozen):
    """Scheduled announcements: known in advance, jump at release, vol decays after."""

    probability: float = Field(default=0.15, ge=0.0, le=1.0)
    release_time: time = time(10, 0)
    jump_sd_bps: float = Field(default=20.0, ge=0.0)
    vol_multiplier: float = Field(default=3.0, ge=1.0)
    decay_minutes: float = Field(default=10.0, gt=0.0)
    pre_event_minutes: float = Field(default=2.0, ge=0.0)
    spread_multiplier: float = Field(default=2.0, ge=1.0)
    depth_multiplier: float = Field(default=0.4, gt=0.0, le=1.0)


class SpreadSpec(_Frozen):
    base_ticks: float = Field(default=1.0, gt=0.0)
    vol_elasticity: float = Field(default=1.5, ge=0.0)
    noise_sd: float = Field(default=0.25, ge=0.0)
    max_ticks: int = Field(default=8, ge=1)
    deferred_extra_ticks: float = Field(default=1.0, ge=0.0)


class DepthSpec(_Frozen):
    mean_contracts: float = Field(default=40.0, gt=0.0)
    vol_elasticity: float = Field(default=-1.0, le=0.0)
    noise_sd: float = Field(default=0.4, ge=0.0)
    deferred_multiplier: float = Field(default=0.3, gt=0.0, le=1.0)


class VolumeSpec(_Frozen):
    mean_per_bar: float = Field(default=60.0, gt=0.0)
    vol_elasticity: float = Field(default=1.0, ge=0.0)
    noise_sd: float = Field(default=0.5, ge=0.0)
    mean_trade_size: float = Field(default=2.0, ge=1.0)


class FlowSignalSpec(_Frozen):
    """The planted, weak short-horizon edge.

    A latent informed flow ``f`` (AR(1), unit variance) drives part of the
    observed aggressor imbalance and nudges the *next* bar's efficient return
    by ``predictive_strength`` standard deviations per unit of ``f``.
    """

    half_life_minutes: float = Field(default=3.0, gt=0.0)
    predictive_strength: float = Field(default=0.025, ge=0.0, lt=0.5)
    noise_flow_impact: float = Field(default=0.35, ge=0.0, lt=0.9)
    informed_weight: float = Field(default=0.8, ge=0.0)
    imbalance_gain: float = Field(default=0.6, gt=0.0)


class NoiseSpec(_Frozen):
    mid_noise_ticks: float = Field(default=0.5, ge=0.0)
    persistence: float = Field(default=0.3, ge=0.0, lt=1.0)


class MarketSpec(_Frozen):
    start_date: date = date(2024, 1, 2)
    n_sessions: int = Field(default=500, ge=2)
    initial_price: float = Field(default=5000.0, gt=0.0)
    annual_vol: float = Field(default=0.16, gt=0.0, lt=2.0)
    overnight_var_share: float = Field(default=0.2, ge=0.0, lt=1.0)
    carry_rate: float = Field(default=0.03, ge=-0.2, le=0.2)
    profile: IntradayProfileSpec = IntradayProfileSpec()
    regimes: RegimeSpec = RegimeSpec()
    stoch_vol: StochVolSpec = StochVolSpec()
    events: EventSpec = EventSpec()
    spread: SpreadSpec = SpreadSpec()
    depth: DepthSpec = DepthSpec()
    volume: VolumeSpec = VolumeSpec()
    flow: FlowSignalSpec = FlowSignalSpec()
    noise: NoiseSpec = NoiseSpec()


class TakerSpec(_Frozen):
    impact_coef_ticks: float = Field(default=0.5, ge=0.0)


class MakerSpec(_Frozen):
    touch_volume_share: float = Field(default=0.35, gt=0.0, le=1.0)
    queue_cancel_rate: float = Field(default=0.05, ge=0.0, lt=1.0)
    timeout_bars: int = Field(default=30, ge=1)
    reprice: bool = True
    exit_timeout_action: Literal["cross", "cancel"] = "cross"


class ExecutionSpec(_Frozen):
    latency_ms: float = Field(default=50.0, ge=0.0)
    taker: TakerSpec = TakerSpec()
    maker: MakerSpec = MakerSpec()


class StrategySpec(_Frozen):
    execution: Literal["taker", "maker"]
    grid: dict[str, tuple[float, ...]]

    @model_validator(mode="after")
    def _grid_nonempty(self) -> StrategySpec:
        if not self.grid or any(len(v) == 0 for v in self.grid.values()):
            raise ValueError("every grid parameter needs at least one value")
        return self


class SessionRules(_Frozen):
    warmup_minutes: float = Field(default=5.0, ge=0.0)
    no_entry_last_minutes: float = Field(default=15.0, ge=0.0)
    flat_last_minutes: float = Field(default=5.0, ge=0.0)
    event_blackout_minutes: float = Field(default=5.0, ge=0.0)


class WalkForwardSpec(_Frozen):
    n_folds: int = Field(default=6, ge=2)
    min_train_sessions: int = Field(default=150, ge=4)
    scheme: Literal["expanding", "rolling"] = "expanding"
    purge_sessions: int = Field(default=1, ge=0)
    embargo_sessions: int = Field(default=2, ge=0)


class BootstrapSpec(_Frozen):
    n_resamples: int = Field(default=2000, ge=100)
    confidence: float = Field(default=0.95, gt=0.5, lt=1.0)
    seed: int = 11


class SensitivitySpec(_Frozen):
    fee_multipliers: tuple[float, ...] = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0)
    latencies_ms: tuple[float, ...] = (0.0, 10.0, 50.0, 100.0, 250.0, 1000.0, 5000.0)
    order_sizes: tuple[int, ...] = (1, 5, 10, 25, 50, 100)


class ResearchSpec(_Frozen):
    walkforward: WalkForwardSpec = WalkForwardSpec()
    bootstrap: BootstrapSpec = BootstrapSpec()
    pbo_blocks: int = Field(default=10, ge=4)
    sensitivity: SensitivitySpec = SensitivitySpec()

    @model_validator(mode="after")
    def _even_blocks(self) -> ResearchSpec:
        if self.pbo_blocks % 2:
            raise ValueError("pbo_blocks must be even (CSCV splits blocks in halves)")
        return self


class Settings(_Frozen):
    seed: int = 7
    contract: ContractSpec
    session: SessionSpec = SessionSpec()
    market: MarketSpec = MarketSpec()
    execution: ExecutionSpec = ExecutionSpec()
    rules: SessionRules = SessionRules()
    strategies: dict[str, StrategySpec] = Field(default_factory=dict)
    research: ResearchSpec = ResearchSpec()

    def fingerprint(self) -> str:
        """Stable short hash of the full configuration, stored in run manifests."""
        payload = json.dumps(self.model_dump(mode="json"), sort_keys=True)
        return hashlib.sha256(payload.encode()).hexdigest()[:16]


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Return a new mapping with ``override`` merged into ``base`` (inputs untouched)."""
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _read_yaml(path: Path) -> dict[str, Any]:
    raw = yaml.safe_load(path.read_text())
    if not isinstance(raw, dict):
        raise ValueError(f"config {path} must be a YAML mapping")
    parent = raw.pop("extends", None)
    if parent is None:
        return raw
    return _deep_merge(_read_yaml(path.parent / str(parent)), raw)


def load_settings(path: str | Path) -> Settings:
    """Load and validate a YAML config; ``extends: other.yaml`` deep-merges a parent."""
    return Settings.model_validate(_read_yaml(Path(path)))
