"""End-to-end study on the small market: the whole pre-registered pipeline runs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from edgecosts.backtest.data import ResearchData
from edgecosts.config import Settings
from edgecosts.decision import decide, load_rule
from edgecosts.market.generator import MarketData
from edgecosts.research.grid import GridResult
from edgecosts.research.sensitivity import breakeven
from edgecosts.research.study import Study, load_summary, run_study, save_study
from tests.conftest import ROOT


@pytest.fixture(scope="session")
def small_study(small_market: MarketData, small_settings: Settings) -> Study:
    rd = ResearchData.from_market(small_market, small_settings)
    return run_study(rd, load_rule(ROOT / "docs" / "decision-rule.md"), log=lambda _: None)


def test_study_covers_every_strategy_and_trial(small_study: Study) -> None:
    assert set(small_study.strategies) == {
        "ofi_momentum",
        "opening_range_breakout",
        "vwap_reversion",
    }
    assert small_study.meta["n_trials"] == 81
    assert len(small_study.grid.configs) == 81
    models = set(small_study.grid.session_pnl["model"])
    assert models == {"naive", "taker", "taker+latency", "maker", "maker+latency"}


def test_costs_never_help_in_the_same_trades(small_study: Study) -> None:
    for st in small_study.strategies.values():
        naive, taker = st.model_cis["naive"], st.model_cis["taker"]
        assert taker.n_trades == naive.n_trades
        assert taker.mean < naive.mean


def test_primary_model_matches_declared_execution(small_study: Study) -> None:
    assert small_study.strategies["vwap_reversion"].primary == "maker+latency"
    assert small_study.strategies["ofi_momentum"].primary == "taker+latency"


def test_every_strategy_gets_a_verdict(small_study: Study) -> None:
    rule = load_rule(ROOT / "docs" / "decision-rule.md")
    for st in small_study.strategies.values():
        assert decide(st.evidence(), rule).verdict in {"KEEP", "REWORK", "RETIRE"}


def test_fee_curve_is_linear_and_decreasing(small_study: Study) -> None:
    curves = small_study.sensitivity
    fees = curves[(curves["dimension"] == "fee_multiplier") & (curves["execution"] == "taker")]
    for _, c in fees.groupby("strategy"):
        y = c.sort_values("value")["edge_ticks"].to_numpy()
        assert np.all(np.diff(y) < 0)
        assert np.allclose(np.diff(np.diff(y)), 0.0, atol=1e-9)


def test_save_and_load(small_study: Study, tmp_path: Path) -> None:
    path = save_study(small_study, tmp_path)
    summary = load_summary(tmp_path)
    assert path.name == "summary.json"
    assert set(summary["strategies"]) == set(small_study.strategies)  # type: ignore[arg-type]
    grid = GridResult.load(tmp_path)
    assert len(grid.session_pnl) == len(small_study.grid.session_pnl)
    for name in ("walkforward_selections", "oos_session_pnl", "pbo_splits", "sensitivity"):
        assert (tmp_path / f"{name}.parquet").exists()
    with pytest.raises(FileNotFoundError, match="walkforward"):
        load_summary(tmp_path / "missing")


def test_breakeven() -> None:
    import pandas as pd

    curve = pd.DataFrame(
        {
            "execution": "taker",
            "dimension": "fee_multiplier",
            "value": [0.0, 1.0, 2.0],
            "edge_ticks": [1.0, 0.5, -0.5],
        }
    )
    assert breakeven(curve, "taker", "fee_multiplier") == pytest.approx(1.5)
    assert breakeven(curve.assign(edge_ticks=[1.0, 0.9, 0.8]), "taker", "fee_multiplier") is None
    assert breakeven(curve.assign(edge_ticks=[-1.0, -2, -3]), "taker", "fee_multiplier") == 0.0
    assert breakeven(curve, "maker", "fee_multiplier") is None
