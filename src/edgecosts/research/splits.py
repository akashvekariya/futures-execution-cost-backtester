"""Walk-forward and block splits with purging and embargo, over sessions.

* **Purge**: drop training sessions in the ``purge`` sessions just *before* a
  test block, whose labels or features could overlap it.
* **Embargo**: drop training sessions in the ``embargo`` sessions just *after*
  a test block, whose features were computed from test data (strategies here
  normalise by up to five past sessions).

In a forward-only walk-forward the embargo is vacuous (training never follows
the test block) but it matters in the combinatorial splits used by CSCV.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np


@dataclass(frozen=True)
class Fold:
    index: int
    train: np.ndarray
    test: np.ndarray


def contiguous_runs(idx: np.ndarray) -> list[tuple[int, int]]:
    """(first, last) of each run of consecutive integers in sorted ``idx``."""
    if idx.size == 0:
        return []
    breaks = np.flatnonzero(np.diff(idx) != 1)
    starts = np.concatenate([[idx[0]], idx[breaks + 1]])
    ends = np.concatenate([idx[breaks], [idx[-1]]])
    return [(int(s), int(e)) for s, e in zip(starts, ends, strict=True)]


def purge_and_embargo(train: np.ndarray, test: np.ndarray, purge: int, embargo: int) -> np.ndarray:
    """Training indices that do not sit within ``purge`` before or ``embargo`` after a test run."""
    if purge < 0 or embargo < 0:
        raise ValueError("purge and embargo must be non-negative")
    keep = np.ones(train.shape[0], dtype=bool)
    for first, last in contiguous_runs(np.sort(test)):
        keep &= ~((train >= first - purge) & (train <= last + embargo))
    return train[keep]


def walk_forward_splits(
    n_sessions: int,
    n_folds: int,
    min_train: int,
    purge: int = 0,
    embargo: int = 0,
    scheme: Literal["expanding", "rolling"] = "expanding",
) -> list[Fold]:
    """Contiguous test blocks after ``min_train`` sessions, each trained on the past only."""
    if min_train + n_folds > n_sessions:
        raise ValueError("not enough sessions for the requested folds")
    blocks = np.array_split(np.arange(min_train, n_sessions), n_folds)
    folds = []
    for k, test in enumerate(blocks):
        start = int(test[0])
        first = 0 if scheme == "expanding" else max(start - min_train, 0)
        train = purge_and_embargo(np.arange(first, start), test, purge, embargo)
        folds.append(Fold(index=k, train=train, test=test))
    return folds


def block_index(n_rows: int, n_blocks: int) -> list[np.ndarray]:
    """Row indices of ``n_blocks`` contiguous, near-equal blocks."""
    if n_blocks < 2 or n_blocks > n_rows:
        raise ValueError("need 2 <= n_blocks <= n_rows")
    return list(np.array_split(np.arange(n_rows), n_blocks))
