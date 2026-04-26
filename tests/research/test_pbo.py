from __future__ import annotations

import numpy as np
import pytest

from edgecosts.research.pbo import column_sharpe, cscv_pbo


def test_noise_overfits_about_half_the_time() -> None:
    rng = np.random.default_rng(0)
    out = cscv_pbo(rng.standard_normal((400, 30)), n_blocks=10)
    assert out.n_splits == 252
    assert 0.3 < out.pbo < 0.7
    assert abs(out.degradation_slope) < 1.0


def test_dominant_strategy_does_not_overfit() -> None:
    rng = np.random.default_rng(1)
    m = rng.standard_normal((400, 30))
    m[:, 7] += 0.5
    out = cscv_pbo(m, n_blocks=8, purge=2, embargo=2)
    assert out.pbo < 0.05
    assert out.prob_oos_loss < 0.05


def test_validation() -> None:
    with pytest.raises(ValueError, match="two configurations"):
        cscv_pbo(np.zeros((10, 1)), 4)
    with pytest.raises(ValueError, match="even"):
        cscv_pbo(np.zeros((10, 3)), 5)


def test_column_sharpe_handles_constants() -> None:
    m = np.column_stack([np.ones(5), np.arange(5.0)])
    assert column_sharpe(m)[0] == 0.0
    assert column_sharpe(m)[1] > 0


def test_flat_in_sample_gives_zero_slope() -> None:
    out = cscv_pbo(np.zeros((40, 3)), 4)
    assert out.degradation_slope == 0.0
