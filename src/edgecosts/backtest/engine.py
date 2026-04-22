"""Fills in, vectorbt portfolio out.

The fill model decides *whether* and *at what price* each order trades; vectorbt
does the accounting. Prices are passed in currency per contract (points x
multiplier) so vectorbt's cash P&L is the futures P&L; bars without a fill get
``size = NaN`` and are skipped by ``Portfolio.from_orders``. Cash is set high
enough that it never binds (futures are margined, not paid for) but low enough
to keep cents exact in float64; ``run_backtest`` checks that vectorbt filled
every order it was given.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import vectorbt as vbt

from edgecosts.backtest.metrics import summarise
from edgecosts.config import ContractSpec
from edgecosts.execution.base import FillModel, Fills, MarketView

INIT_CASH = 1e8


def to_portfolio(
    view: MarketView, fills: Fills, multiplier: float, index: pd.Index | None = None
) -> vbt.Portfolio:
    """Build the vectorbt portfolio for one fill path."""
    idx = index if index is not None else pd.RangeIndex(len(view))

    def series(values: np.ndarray) -> pd.Series:
        return pd.Series(values, index=idx)

    return vbt.Portfolio.from_orders(
        close=series(view.mid * multiplier),
        size=series(fills.vbt_size),
        price=series(fills.price * multiplier),
        size_type="amount",
        direction="both",
        fees=0.0,
        fixed_fees=series(fills.fee),
        init_cash=INIT_CASH,
        freq=f"{view.bar_seconds}s",
    )


def session_pnl(pf: vbt.Portfolio, view: MarketView) -> tuple[np.ndarray, np.ndarray]:
    """P&L per session (currency) and the session ids, in session order."""
    value = pf.value().to_numpy()
    pnl = np.diff(value, prepend=INIT_CASH)
    frame = pd.Series(pnl).groupby(view.session).sum()
    return frame.to_numpy(), frame.index.to_numpy()


def trade_table(pf: vbt.Portfolio, view: MarketView, contract: ContractSpec) -> pd.DataFrame:
    """Closed trades with per-contract edge in ticks."""
    rec = pf.trades.records_arr
    mult, tick = contract.multiplier, contract.tick_size
    direction = np.where(rec["direction"] == 0, 1.0, -1.0)
    entry, exit_ = rec["entry_price"] / mult, rec["exit_price"] / mult
    fees = rec["entry_fees"] + rec["exit_fees"]
    return pd.DataFrame(
        {
            "entry_idx": rec["entry_idx"].astype(np.int64),
            "exit_idx": rec["exit_idx"].astype(np.int64),
            "session": view.session[rec["entry_idx"]],
            "direction": direction,
            "size": rec["size"],
            "entry_price": entry,
            "exit_price": exit_,
            "pnl": rec["pnl"],
            "fees": fees,
            "pnl_ticks": rec["pnl"] / rec["size"] / contract.tick_value,
            "move_ticks": direction * (exit_ - entry) / tick,
        }
    )


@dataclass(frozen=True)
class BacktestResult:
    model: str
    sessions: np.ndarray
    session_pnl: np.ndarray
    trades: pd.DataFrame
    fills: Fills
    tick_value: float
    summary: dict[str, float] = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "summary", summarise(self.session_pnl, self.trades, self.tick_value)
        )


def run_backtest(
    view: MarketView,
    target: np.ndarray,
    model: FillModel,
    contract: ContractSpec,
    order_size: float = 1.0,
) -> BacktestResult:
    """Simulate fills for ``target * order_size`` and account for them with vectorbt."""
    fills = model.fill(view, np.asarray(target, dtype=float) * order_size)
    pf = to_portfolio(view, fills, contract.multiplier)
    if not np.allclose(pf.assets().to_numpy(), fills.position):
        raise RuntimeError("vectorbt rejected orders; raise INIT_CASH for this order size")
    pnl, sessions = session_pnl(pf, view)
    return BacktestResult(
        model=model.name,
        sessions=sessions,
        session_pnl=pnl,
        trades=trade_table(pf, view, contract),
        fills=fills,
        tick_value=contract.tick_value,
    )
