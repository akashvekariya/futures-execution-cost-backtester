from __future__ import annotations

import numpy as np
import pandas as pd

from edgecosts.research.splits import walk_forward_splits
from edgecosts.research.walkforward import select_config, walk_forward


def synthetic(n: int = 120) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(0)
    pnl = pd.DataFrame(rng.normal(0, 1, (n, 3)), columns=["a", "b", "c"])
    pnl["b"] += 0.8  # the genuinely better configuration
    trades = pd.DataFrame(
        {
            "config_id": np.repeat(["a", "b", "c"], n),
            "session": np.tile(np.arange(n), 3),
            "pnl_ticks": pnl.to_numpy().T.ravel(),
        }
    )
    return pnl, trades


def test_select_config_uses_training_rows_only() -> None:
    pnl, _ = synthetic()
    pnl.loc[100:, "c"] += 50  # spectacular, but only in the future
    cid, sr = select_config(pnl, np.arange(0, 90))
    assert cid == "b"
    assert sr > 0


def test_walk_forward_stitches_test_blocks() -> None:
    pnl, trades = synthetic()
    folds = walk_forward_splits(len(pnl), n_folds=4, min_train=40, purge=1)
    wf = walk_forward("s", "m", pnl, trades, folds)
    assert list(wf.selections["config_id"]) == ["b"] * 4
    assert wf.modal_config == "b"
    assert np.array_equal(wf.oos_sessions, np.arange(40, 120))
    assert wf.fold_hit_rate == 1.0
    assert set(wf.oos_trades["session"]) == set(range(40, 120))
    assert (wf.oos_trades["config_id"] == "b").all()
    assert wf.selections["train_sessions"].is_monotonic_increasing
