"""Build fill models from settings, by name."""

from __future__ import annotations

from typing import Literal

from edgecosts.config import Settings
from edgecosts.execution.base import FillModel
from edgecosts.execution.latency import LatencyFill
from edgecosts.execution.maker import MakerFill
from edgecosts.execution.simple import NaiveFill, TakerFill

ModelKind = Literal["naive", "naive_last", "taker", "maker"]

#: The fill models every report compares, as (kind, latency_ms or None for the config value).
STANDARD_MODELS: tuple[tuple[str, ModelKind, float | None], ...] = (
    ("naive", "naive", 0.0),
    ("taker", "taker", 0.0),
    ("taker+latency", "taker", None),
    ("maker", "maker", 0.0),
    ("maker+latency", "maker", None),
)


def fee_per_contract(settings: Settings, fee_multiplier: float = 1.0) -> float:
    if fee_multiplier < 0:
        raise ValueError("fee multiplier must be non-negative")
    return settings.contract.fees.per_side * fee_multiplier


def build_fill_model(
    settings: Settings,
    kind: ModelKind,
    latency_ms: float | None = None,
    fee_multiplier: float = 1.0,
) -> FillModel:
    """A fill model of ``kind``; ``latency_ms=None`` uses the configured latency."""
    ex = settings.execution
    fee = fee_per_contract(settings, fee_multiplier)
    model: FillModel
    if kind == "naive":
        return NaiveFill("mid")
    if kind == "naive_last":
        return NaiveFill("last")
    if kind == "taker":
        model = TakerFill(fee, ex.taker.impact_coef_ticks)
    elif kind == "maker":
        model = MakerFill(
            fee_per_contract=fee,
            impact_coef_ticks=ex.taker.impact_coef_ticks,
            touch_volume_share=ex.maker.touch_volume_share,
            queue_cancel_rate=ex.maker.queue_cancel_rate,
            timeout_bars=ex.maker.timeout_bars,
            reprice=ex.maker.reprice,
            exit_timeout_action=ex.maker.exit_timeout_action,
        )
    else:
        raise ValueError(f"unknown fill model {kind!r}")
    latency = ex.latency_ms if latency_ms is None else latency_ms
    return LatencyFill(model, latency, seed=settings.seed) if latency > 0 else model


def standard_models(settings: Settings) -> dict[str, FillModel]:
    return {label: build_fill_model(settings, kind, lat) for label, kind, lat in STANDARD_MODELS}
