from __future__ import annotations

from pathlib import Path

import pytest

from edgecosts.config import Settings
from edgecosts.decision import load_rule
from edgecosts.report.build import (
    README_END,
    README_START,
    build_report,
    rule_provenance,
    update_readme,
)
from edgecosts.research.study import Study, save_study
from tests.conftest import ROOT

RULE = ROOT / "docs" / "decision-rule.md"


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory, small_study: Study, small_settings: Settings):
    root = tmp_path_factory.mktemp("report")
    results, docs = root / "results", root / "docs"
    save_study(small_study, results)
    readme = root / "README.md"
    readme.write_text(f"# x\n\n{README_START}\nold\n{README_END}\n\nafter\n")
    decisions = build_report(results, small_settings, load_rule(RULE), RULE, docs, readme)
    return decisions, docs, readme


def test_report_contains_every_section(built) -> None:
    decisions, docs, _ = built
    text = (docs / "report.md").read_text()
    for heading in (
        "## Decision",
        "## Gross vs net edge",
        "## Walk-forward",
        "## Deflated Sharpe",
        "## Stress and cost",
        "## Maker execution",
        "## Rule checks",
        "## Limitations",
        "## Deviations",
    ):
        assert heading in text
    assert "First appearance in this checkout" in text
    assert "before any strategy code existed" not in text
    for d in decisions.values():
        assert f"**{d.verdict}**" in text
    assert "Development run" not in text  # the small config keeps the registered seed


def test_figures_written(built) -> None:
    _, docs, _ = built
    for name in ("gross_vs_net", "oos_equity", "pbo_logits", "cost_sensitivity"):
        path = docs / "figures" / f"{name}.png"
        assert path.exists()
        assert path.stat().st_size > 10_000


def test_readme_block_replaced(built) -> None:
    _, _, readme = built
    text = readme.read_text()
    assert "old" not in text
    assert text.startswith("# x")
    assert text.rstrip().endswith("after")
    assert "| Strategy | Primary model | Verdict | Why |" in text


def test_update_readme_without_markers(tmp_path: Path) -> None:
    plain = tmp_path / "README.md"
    plain.write_text("# no markers\n")
    assert not update_readme(plain, "block")
    assert not update_readme(tmp_path / "missing.md", "block")


def test_rule_provenance_points_at_a_commit() -> None:
    text = rule_provenance(RULE)
    assert text != "not committed yet"
    assert rule_provenance(Path("/nonexistent/dir/rule.md")).startswith("unknown")
