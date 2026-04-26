from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from edgecosts.research.bootstrap import session_bootstrap_mean


def trades(n_sessions: int, per: int, mean: float, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "session": np.repeat(np.arange(n_sessions), per),
            "edge": rng.normal(mean, 5.0, n_sessions * per),
        }
    )


def test_ci_covers_mean_and_detects_edge() -> None:
    t = trades(300, 10, 1.0, 0)
    ci = session_bootstrap_mean(t, "edge", np.arange(300), 1000, 0.95, seed=3)
    assert ci.low < ci.mean < ci.high
    assert ci.mean == pytest.approx(t["edge"].mean())
    assert ci.excludes_zero
    assert ci.n_trades == 3000


def test_no_edge_ci_contains_zero() -> None:
    ci = session_bootstrap_mean(trades(200, 5, 0.0, 1), "edge", np.arange(200), 1000, 0.95, 4)
    assert ci.low < 0 < ci.high
    assert not ci.excludes_zero


def test_session_clustering_widens_the_interval() -> None:
    rng = np.random.default_rng(2)
    n, per = 200, 20
    session_shock = np.repeat(rng.normal(0, 3.0, n), per)
    t = pd.DataFrame({"session": np.repeat(np.arange(n), per), "edge": session_shock})
    t["edge"] += rng.normal(0, 1.0, n * per)
    clustered = session_bootstrap_mean(t, "edge", np.arange(n), 1000, 0.95, 5)
    naive_se = t["edge"].std() / np.sqrt(len(t))
    assert (clustered.high - clustered.low) / 3.92 > 2 * naive_se


def test_empty_trades() -> None:
    empty = pd.DataFrame({"session": [], "edge": []})
    ci = session_bootstrap_mean(empty, "edge", np.arange(5), 100, 0.95, 0)
    assert ci.n_trades == 0
    assert ci.mean == 0.0
