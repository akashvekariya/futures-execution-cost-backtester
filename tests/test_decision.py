from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from edgecosts.decision import StrategyEvidence, decide, load_rule
from tests.conftest import ROOT

RULE_PATH = ROOT / "docs" / "decision-rule.md"


@pytest.fixture(scope="module")
def rule():
    return load_rule(RULE_PATH)


def good() -> StrategyEvidence:
    return StrategyEvidence(
        strategy="s",
        dsr=0.99,
        net_edge_ticks=0.5,
        net_edge_ci_low=0.2,
        pbo=0.1,
        fold_hit_rate=0.8,
        stressed_net_edge_ticks=0.3,
        gross_edge_ticks=1.0,
        gross_edge_ci_low=0.8,
        gross_dsr=0.99,
    )


def test_registered_rule_values(rule) -> None:
    assert rule.seed == 7
    assert rule.primary_latency_ms == 50
    assert rule.keep.min_dsr == 0.95
    assert rule.keep.max_pbo == 0.25
    assert rule.rework.min_gross_dsr == 0.95
    assert rule.trials == "all_configurations"


def test_keep(rule) -> None:
    d = decide(good(), rule)
    assert d.verdict == "KEEP"
    assert all(v for k, v in d.checks.items() if k.startswith("keep"))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("dsr", 0.9),
        ("net_edge_ci_low", -0.01),
        ("pbo", 0.3),
        ("fold_hit_rate", 0.5),
        ("stressed_net_edge_ticks", -0.1),
    ],
)
def test_any_failed_keep_check_demotes_to_rework(rule, field: str, value: float) -> None:
    assert decide(replace(good(), **{field: value}), rule).verdict == "REWORK"


def test_retire_without_gross_evidence(rule) -> None:
    weak = replace(good(), dsr=0.1, gross_edge_ci_low=-0.2)
    assert decide(weak, rule).verdict == "RETIRE"
    luck = replace(good(), dsr=0.1, gross_dsr=0.5)
    assert decide(luck, rule).verdict == "RETIRE"


def test_rule_needs_yaml_block(tmp_path: Path) -> None:
    doc = tmp_path / "rule.md"
    doc.write_text("# no machine-readable block here\n")
    with pytest.raises(ValueError, match="yaml"):
        load_rule(doc)
