"""Run every (strategy, parameter set) under every fill model, once.

Sessions are independent (every strategy is flat at the close), so a single
full-sample backtest per configuration and model gives the session P&L for
any fold: selection and out-of-sample evaluation are just different slices
of the same matrix. Signals are computed once per configuration and reused
across fill models.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from edgecosts.backtest.data import ResearchData
from edgecosts.backtest.engine import BacktestResult, run_backtest
from edgecosts.execution.base import FillModel
from edgecosts.execution.factory import standard_models
from edgecosts.strategies import config_id, get_strategy, param_grid

TABLES = ("configs", "session_pnl", "trades", "fill_stats")
TRADE_COLUMNS = ("session", "pnl_ticks", "move_ticks", "size", "fees", "entry_idx")


@dataclass(frozen=True)
class GridResult:
    configs: pd.DataFrame
    session_pnl: pd.DataFrame
    trades: pd.DataFrame
    fill_stats: pd.DataFrame

    def pnl_matrix(self, model: str, strategy: str | None = None) -> pd.DataFrame:
        """Sessions x configurations matrix of session P&L under one model."""
        rows = self.session_pnl[self.session_pnl["model"] == model]
        if strategy is not None:
            rows = rows[rows["strategy"] == strategy]
        wide = rows.pivot(index="session", columns="config_id", values="pnl")
        order = [c for c in self.configs["config_id"] if c in wide.columns]
        return wide.loc[:, order]

    def trades_for(self, model: str, config: str) -> pd.DataFrame:
        t = self.trades
        return t[(t["model"] == model) & (t["config_id"] == config)]

    def save(self, out_dir: str | Path) -> None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        for name in TABLES:
            getattr(self, name).to_parquet(out / f"grid_{name}.parquet", index=False)

    @classmethod
    def load(cls, out_dir: str | Path) -> GridResult:
        tables = {n: pd.read_parquet(Path(out_dir) / f"grid_{n}.parquet") for n in TABLES}
        return cls(**tables)


def _frames(
    strategy: str, cid: str, label: str, result: BacktestResult
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    pnl = pd.DataFrame(
        {
            "strategy": strategy,
            "config_id": cid,
            "model": label,
            "session": result.sessions,
            "pnl": result.session_pnl,
        }
    )
    trades = result.trades.loc[:, list(TRADE_COLUMNS)].assign(
        strategy=strategy, config_id=cid, model=label
    )
    stats: dict[str, object] = {"strategy": strategy, "config_id": cid, "model": label}
    stats |= vars(result.fills.stats) | {"trades": len(result.trades)}
    return pnl, trades, stats


def run_grid(
    rd: ResearchData,
    models: Mapping[str, FillModel] | None = None,
    strategies: Sequence[str] | None = None,
    log: Callable[[str], None] | None = None,
) -> GridResult:
    """Backtest every configuration of every strategy under every model."""
    models = models if models is not None else standard_models(rd.settings)
    names = list(strategies) if strategies is not None else list(rd.settings.strategies)
    configs, pnls, trades, stats = [], [], [], []
    for name in names:
        fn = get_strategy(name)
        for params in param_grid(rd.settings.strategies[name]):
            cid = config_id(name, params)
            configs.append({"strategy": name, "config_id": cid, "params": json.dumps(params)})
            target = fn(rd.bars, params, rd.ctx)
            for label, model in models.items():
                result = run_backtest(rd.view, target, model, rd.settings.contract)
                p, t, s = _frames(name, cid, label, result)
                pnls.append(p)
                trades.append(t)
                stats.append(s)
            if log is not None:
                log(f"  {cid}")
    trade_frame = pd.concat(trades, ignore_index=True)
    trade_frame["pnl_ticks"] = trade_frame["pnl_ticks"].astype(np.float32)
    trade_frame["move_ticks"] = trade_frame["move_ticks"].astype(np.float32)
    return GridResult(
        configs=pd.DataFrame(configs),
        session_pnl=pd.concat(pnls, ignore_index=True),
        trades=trade_frame,
        fill_stats=pd.DataFrame(stats),
    )
