"""Walk-forward selection over the configuration grid.

In each fold the configuration with the best *training* Sharpe is chosen and
judged only on the following test block. Stitching the test blocks gives an
out-of-sample record that no parameter choice has seen.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from edgecosts.research.pbo import column_sharpe
from edgecosts.research.splits import Fold


@dataclass(frozen=True)
class WalkForwardResult:
    strategy: str
    model: str
    selections: pd.DataFrame
    oos_pnl: pd.Series
    oos_trades: pd.DataFrame

    @property
    def fold_hit_rate(self) -> float:
        return float((self.selections["test_pnl"] > 0).mean())

    @property
    def modal_config(self) -> str:
        """The configuration chosen in the most folds (first one on ties)."""
        counts = self.selections["config_id"].value_counts(sort=False)
        return str(counts.idxmax())

    @property
    def oos_sessions(self) -> np.ndarray:
        return self.oos_pnl.index.to_numpy()


def select_config(pnl: pd.DataFrame, train_sessions: np.ndarray) -> tuple[str, float]:
    """Configuration with the highest training Sharpe and that Sharpe."""
    scores = column_sharpe(pnl.loc[train_sessions].to_numpy())
    best = int(np.argmax(scores))
    return str(pnl.columns[best]), float(scores[best])


def walk_forward(
    strategy: str,
    model: str,
    pnl: pd.DataFrame,
    trades: pd.DataFrame,
    folds: Sequence[Fold],
) -> WalkForwardResult:
    """Select on each fold's training sessions, evaluate on its test sessions.

    ``pnl`` is a sessions x configurations matrix; ``trades`` holds the trades
    of all configurations under the same model (``config_id`` and ``session``).
    """
    sessions = pnl.index.to_numpy()
    rows, oos, oos_trades = [], [], []
    for fold in folds:
        train, test = sessions[fold.train], sessions[fold.test]
        cid, train_sr = select_config(pnl, train)
        test_pnl = pnl.loc[test, cid]
        oos.append(test_pnl)
        chosen = trades[(trades["config_id"] == cid) & trades["session"].isin(test)]
        oos_trades.append(chosen.assign(fold=fold.index))
        rows.append(
            {
                "fold": fold.index,
                "config_id": cid,
                "train_sessions": len(train),
                "train_sharpe": train_sr,
                "test_first": int(test[0]),
                "test_last": int(test[-1]),
                "test_pnl": float(test_pnl.sum()),
            }
        )
    return WalkForwardResult(
        strategy=strategy,
        model=model,
        selections=pd.DataFrame(rows),
        oos_pnl=pd.concat(oos).rename("pnl"),
        oos_trades=pd.concat(oos_trades, ignore_index=True),
    )
