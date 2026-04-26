"""Probability of Backtest Overfitting by combinatorially symmetric cross-validation.

Bailey, Borwein, Lopez de Prado and Zhu (2017). Rows of the performance
matrix (sessions) are cut into ``S`` blocks. For every way of choosing half of
the blocks as in-sample, the configuration with the best in-sample Sharpe is
located in the out-of-sample ranking. ``PBO`` is the share of splits where
that winner lands at or below the out-of-sample median: how often picking the
best backtest picks a below-median strategy.

In-sample rows within ``purge`` before or ``embargo`` after an out-of-sample
block are dropped, as in the walk-forward.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np

from edgecosts.research.splits import block_index, purge_and_embargo


@dataclass(frozen=True)
class PBOResult:
    pbo: float
    logits: np.ndarray
    is_sharpe: np.ndarray  # in-sample Sharpe of the chosen configuration, per split
    oos_sharpe: np.ndarray  # its out-of-sample Sharpe, per split
    n_splits: int

    @property
    def prob_oos_loss(self) -> float:
        return float(np.mean(self.oos_sharpe < 0))

    @property
    def degradation_slope(self) -> float:
        """Slope of OOS on IS Sharpe across splits (near zero or negative = no persistence)."""
        if np.ptp(self.is_sharpe) == 0:
            return 0.0
        return float(np.polyfit(self.is_sharpe, self.oos_sharpe, 1)[0])


def column_sharpe(m: np.ndarray) -> np.ndarray:
    """Per-column mean / sample std; zero for constant columns."""
    sd = m.std(axis=0, ddof=1)
    mean = m.mean(axis=0)
    return np.asarray(np.divide(mean, sd, out=np.zeros_like(mean), where=sd > 0))


def _relative_rank(values: np.ndarray, j: int) -> float:
    """Rank of column ``j`` among ``values`` scaled into (0, 1); ties share the average rank."""
    below = float(np.sum(values < values[j]))
    ties = float(np.sum(values == values[j]))
    rank = below + (ties + 1.0) / 2.0
    return rank / (float(values.shape[0]) + 1.0)


def cscv_pbo(perf: np.ndarray, n_blocks: int, purge: int = 0, embargo: int = 0) -> PBOResult:
    """PBO of choosing the best column of ``perf`` (rows = periods, columns = configs)."""
    m = np.asarray(perf, dtype=float)
    if m.ndim != 2 or m.shape[1] < 2:
        raise ValueError("perf must be a 2-D matrix with at least two configurations")
    if n_blocks % 2:
        raise ValueError("n_blocks must be even")
    blocks = block_index(m.shape[0], n_blocks)
    logits, is_sr, oos_sr = [], [], []
    for chosen in itertools.combinations(range(n_blocks), n_blocks // 2):
        is_rows = np.concatenate([blocks[b] for b in chosen])
        oos_rows = np.concatenate([blocks[b] for b in range(n_blocks) if b not in chosen])
        is_rows = purge_and_embargo(is_rows, oos_rows, purge, embargo)
        is_scores = column_sharpe(m[is_rows])
        oos_scores = column_sharpe(m[oos_rows])
        best = int(np.argmax(is_scores))
        omega = _relative_rank(oos_scores, best)
        logits.append(np.log(omega / (1.0 - omega)))
        is_sr.append(is_scores[best])
        oos_sr.append(oos_scores[best])
    lam = np.asarray(logits)
    return PBOResult(
        pbo=float(np.mean(lam <= 0)),
        logits=lam,
        is_sharpe=np.asarray(is_sr),
        oos_sharpe=np.asarray(oos_sr),
        n_splits=lam.shape[0],
    )
