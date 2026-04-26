"""The pre-registered keep / rework / retire rule, parsed from docs/decision-rule.md.

The thresholds are read from the YAML block of the committed document, never
duplicated in code, so the rule that was registered is the rule that runs.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

Verdict = Literal["KEEP", "REWORK", "RETIRE"]
_YAML_BLOCK = re.compile(r"```yaml\n(.*?)```", re.DOTALL)


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class KeepRule(_Frozen):
    min_dsr: float = Field(ge=0.0, le=1.0)
    min_net_edge_ci_low_ticks: float
    max_pbo: float = Field(ge=0.0, le=1.0)
    min_fold_hit_rate: float = Field(ge=0.0, le=1.0)
    stress_fee_multiplier: float = Field(ge=1.0)
    stress_latency_multiplier: float = Field(ge=1.0)
    min_stressed_net_edge_ticks: float


class ReworkRule(_Frozen):
    min_gross_edge_ci_low_ticks: float
    min_gross_dsr: float = Field(ge=0.0, le=1.0)


class DecisionRule(_Frozen):
    rule_version: int
    seed: int
    config: str
    primary_latency_ms: float = Field(ge=0.0)
    order_size: float = Field(gt=0.0)
    trials: Literal["all_configurations"]
    keep: KeepRule
    rework: ReworkRule


def load_rule(path: str | Path) -> DecisionRule:
    """Parse the last ```yaml block of the decision-rule document."""
    text = Path(path).read_text()
    blocks = _YAML_BLOCK.findall(text)
    if not blocks:
        raise ValueError(f"no ```yaml block found in {path}")
    return DecisionRule.model_validate(yaml.safe_load(blocks[-1]))


@dataclass(frozen=True)
class StrategyEvidence:
    """Everything the rule looks at, for one strategy."""

    strategy: str
    dsr: float
    net_edge_ticks: float
    net_edge_ci_low: float
    pbo: float
    fold_hit_rate: float
    stressed_net_edge_ticks: float
    gross_edge_ticks: float
    gross_edge_ci_low: float
    gross_dsr: float


@dataclass(frozen=True)
class Decision:
    strategy: str
    verdict: Verdict
    checks: dict[str, bool]


def keep_checks(ev: StrategyEvidence, rule: KeepRule) -> dict[str, bool]:
    return {
        f"DSR >= {rule.min_dsr:g}": ev.dsr >= rule.min_dsr,
        f"net edge CI low > {rule.min_net_edge_ci_low_ticks:g}": (
            ev.net_edge_ci_low > rule.min_net_edge_ci_low_ticks
        ),
        f"PBO <= {rule.max_pbo:g}": ev.pbo <= rule.max_pbo,
        f"fold hit rate >= {rule.min_fold_hit_rate:g}": ev.fold_hit_rate >= rule.min_fold_hit_rate,
        f"stressed net edge > {rule.min_stressed_net_edge_ticks:g}": (
            ev.stressed_net_edge_ticks > rule.min_stressed_net_edge_ticks
        ),
    }


def rework_checks(ev: StrategyEvidence, rule: ReworkRule) -> dict[str, bool]:
    return {
        f"gross edge CI low > {rule.min_gross_edge_ci_low_ticks:g}": (
            ev.gross_edge_ci_low > rule.min_gross_edge_ci_low_ticks
        ),
        f"gross DSR >= {rule.min_gross_dsr:g}": ev.gross_dsr >= rule.min_gross_dsr,
    }


def decide(ev: StrategyEvidence, rule: DecisionRule) -> Decision:
    """Apply the rule in its registered order: KEEP, else REWORK, else RETIRE."""
    keep = keep_checks(ev, rule.keep)
    rework = rework_checks(ev, rule.rework)
    checks = {**{f"keep: {k}": v for k, v in keep.items()}}
    checks |= {f"rework: {k}": v for k, v in rework.items()}
    if all(keep.values()):
        return Decision(ev.strategy, "KEEP", checks)
    if all(rework.values()):
        return Decision(ev.strategy, "REWORK", checks)
    return Decision(ev.strategy, "RETIRE", checks)
