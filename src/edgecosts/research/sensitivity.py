"""Cost-sensitivity curves: net edge against fees, latency and order size (capacity)."""

from __future__ import annotations

import json
from collections.abc import Sequence

import numpy as np
import pandas as pd

from edgecosts.backtest.data import ResearchData
from edgecosts.backtest.engine import run_backtest
from edgecosts.execution.factory import ModelKind, build_fill_model
from edgecosts.strategies import get_strategy


def _row(dimension: str, value: float, summary: dict[str, float]) -> dict[str, float | str]:
    return {
        "dimension": dimension,
        "value": value,
        "edge_ticks": summary["edge_ticks"],
        "sharpe_ann": summary["sharpe_ann"],
        "trades": summary["trades"],
        "pnl_per_contract_ticks": summary["pnl_per_contract_ticks"],
    }


def cost_curves(
    rd: ResearchData,
    strategy: str,
    params_json: str,
    kinds: Sequence[ModelKind] = ("taker", "maker"),
    sessions: np.ndarray | None = None,
) -> pd.DataFrame:
    """Net edge per trade as each cost driver moves, others held at the defaults.

    ``sessions`` restricts the evaluation (for example to out-of-sample sessions).
    """
    s = rd.settings
    sens = s.research.sensitivity
    params = json.loads(params_json)
    target = get_strategy(strategy)(rd.bars, params, rd.ctx)
    if sessions is not None:
        target = np.where(np.isin(rd.view.session, sessions), target, 0.0)
    rows: list[dict[str, float | str]] = []
    naive = run_backtest(rd.view, target, build_fill_model(s, "naive"), s.contract).summary
    rows.append({"execution": "naive", **_row("reference", 0.0, naive)})
    for kind in kinds:
        for mult in sens.fee_multipliers:
            model = build_fill_model(s, kind, fee_multiplier=mult)
            out = run_backtest(rd.view, target, model, s.contract).summary
            rows.append({"execution": kind, **_row("fee_multiplier", mult, out)})
        for lat in sens.latencies_ms:
            model = build_fill_model(s, kind, latency_ms=lat)
            out = run_backtest(rd.view, target, model, s.contract).summary
            rows.append({"execution": kind, **_row("latency_ms", lat, out)})
        for size in sens.order_sizes:
            model = build_fill_model(s, kind)
            out = run_backtest(rd.view, target, model, s.contract, order_size=size).summary
            rows.append({"execution": kind, **_row("order_size", float(size), out)})
    return pd.DataFrame(rows).assign(strategy=strategy, params=params_json)


def breakeven(curve: pd.DataFrame, execution: str, dimension: str) -> float | None:
    """First value of ``dimension`` where net edge turns non-positive (linear interpolation)."""
    c = curve[(curve["execution"] == execution) & (curve["dimension"] == dimension)]
    c = c.sort_values("value")
    x, y = c["value"].to_numpy(), c["edge_ticks"].to_numpy()
    if y.size == 0 or y[0] <= 0:
        return None if y.size == 0 else float(x[0])
    for i in range(1, y.size):
        if y[i] <= 0:
            return float(x[i - 1] + (x[i] - x[i - 1]) * y[i - 1] / (y[i - 1] - y[i]))
    return None
