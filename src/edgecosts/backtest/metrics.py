"""Performance statistics on session P&L and per-trade edge."""

from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def sharpe(pnl: np.ndarray) -> float:
    """Per-period Sharpe ratio (mean / sample std). Zero when undefined."""
    x = np.asarray(pnl, dtype=float)
    if x.shape[0] < 2:
        return 0.0
    sd = float(x.std(ddof=1))
    return float(x.mean() / sd) if sd > 0 else 0.0


def annualised_sharpe(pnl: np.ndarray) -> float:
    return sharpe(pnl) * float(np.sqrt(TRADING_DAYS))


def max_drawdown(pnl: np.ndarray) -> float:
    """Largest peak-to-trough fall of cumulative P&L (a non-negative number)."""
    equity = np.concatenate([[0.0], np.cumsum(pnl)])
    return float(np.max(np.maximum.accumulate(equity) - equity))


def summarise(session_pnl: np.ndarray, trades: pd.DataFrame, tick_value: float) -> dict[str, float]:
    n_trades = len(trades)
    contracts = float(trades["size"].sum()) * 2 if n_trades else 0.0
    return {
        "sessions": float(session_pnl.shape[0]),
        "total_pnl": float(session_pnl.sum()),
        "sharpe_ann": annualised_sharpe(session_pnl),
        "max_drawdown": max_drawdown(session_pnl),
        "trades": float(n_trades),
        "trades_per_session": n_trades / max(session_pnl.shape[0], 1),
        "edge_ticks": float(trades["pnl_ticks"].mean()) if n_trades else 0.0,
        "gross_move_ticks": float(trades["move_ticks"].mean()) if n_trades else 0.0,
        "hit_rate": float((trades["pnl"] > 0).mean()) if n_trades else 0.0,
        "fees": float(trades["fees"].sum()) if n_trades else 0.0,
        "contracts_per_session": contracts / max(session_pnl.shape[0], 1),
        "pnl_per_contract_ticks": (
            float(session_pnl.sum()) / tick_value / (contracts / 2) if contracts else 0.0
        ),
    }
