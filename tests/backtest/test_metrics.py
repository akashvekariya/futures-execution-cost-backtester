from __future__ import annotations

import numpy as np
import pytest

from edgecosts.backtest.metrics import annualised_sharpe, max_drawdown, sharpe


def test_sharpe() -> None:
    assert sharpe(np.array([1.0, 2.0, 3.0])) == pytest.approx(2.0)
    assert sharpe(np.array([1.0])) == 0.0
    assert sharpe(np.array([2.0, 2.0])) == 0.0
    assert annualised_sharpe(np.array([1.0, 2.0, 3.0])) == pytest.approx(2.0 * np.sqrt(252))


def test_max_drawdown() -> None:
    assert max_drawdown(np.array([1.0, -3.0, 1.0, 5.0, -1.0])) == pytest.approx(3.0)
    assert max_drawdown(np.array([1.0, 1.0])) == 0.0
