from __future__ import annotations

import numpy as np
import pytest

from edgecosts.research.splits import (
    block_index,
    contiguous_runs,
    purge_and_embargo,
    walk_forward_splits,
)


def test_contiguous_runs() -> None:
    assert contiguous_runs(np.array([1, 2, 3, 7, 8, 10])) == [(1, 3), (7, 8), (10, 10)]
    assert contiguous_runs(np.array([], dtype=int)) == []


def test_purge_and_embargo_drop_neighbours_of_test() -> None:
    train = np.arange(20)
    test = np.arange(8, 12)
    kept = purge_and_embargo(train, test, purge=2, embargo=3)
    assert set(kept) == set(range(6)) | set(range(15, 20))
    with pytest.raises(ValueError, match="non-negative"):
        purge_and_embargo(train, test, -1, 0)


def test_walk_forward_expanding() -> None:
    folds = walk_forward_splits(100, n_folds=4, min_train=40, purge=1, embargo=2)
    assert len(folds) == 4
    tests = np.concatenate([f.test for f in folds])
    assert np.array_equal(tests, np.arange(40, 100))  # every later session tested exactly once
    for f in folds:
        assert f.train.max() < f.test.min() - 1  # purge gap of one session
        assert f.train.min() == 0
    assert len(folds[-1].train) > len(folds[0].train)


def test_walk_forward_rolling_has_fixed_window() -> None:
    folds = walk_forward_splits(100, n_folds=3, min_train=30, purge=0, scheme="rolling")
    assert all(len(f.train) == 30 for f in folds)
    assert all(f.train.max() == f.test.min() - 1 for f in folds)


def test_walk_forward_validation() -> None:
    with pytest.raises(ValueError, match="not enough"):
        walk_forward_splits(10, n_folds=5, min_train=8)


def test_block_index() -> None:
    blocks = block_index(10, 4)
    assert [len(b) for b in blocks] == [3, 3, 2, 2]
    with pytest.raises(ValueError, match="n_blocks"):
        block_index(3, 4)
