from __future__ import annotations

import numpy as np
import pytest

from edgecosts.research.dsr import deflated_sharpe, expected_max_sharpe, probabilistic_sharpe


def test_paper_numerical_example() -> None:
    """Bailey and Lopez de Prado (2014), section 5: SR 2.5 annual, N=100, V=0.5, T=1250."""
    var_daily = 0.5 / 250
    sr0 = expected_max_sharpe(100, var_daily)
    assert sr0 == pytest.approx(0.1132, abs=1e-4)
    sr = 2.5 / np.sqrt(250)
    dsr = probabilistic_sharpe(sr, sr0, T=1250, skew=-3.0, kurt=10.0)
    assert dsr == pytest.approx(0.9004, abs=1e-3)


def test_single_trial_is_not_deflated() -> None:
    assert expected_max_sharpe(1, 0.01) == 0.0
    assert expected_max_sharpe(10, 0.0) == 0.0
    with pytest.raises(ValueError, match="trial"):
        expected_max_sharpe(0, 0.1)


def test_more_trials_need_a_higher_bar() -> None:
    bars = [expected_max_sharpe(n, 0.01) for n in (2, 10, 100, 1000)]
    assert bars == sorted(bars)


def test_psr_basics() -> None:
    assert probabilistic_sharpe(0.0, 0.0, 100, 0.0, 3.0) == pytest.approx(0.5)
    assert probabilistic_sharpe(0.2, 0.0, 500, 0.0, 3.0) > 0.99
    # fat tails and negative skew make the same Sharpe less convincing
    calm = probabilistic_sharpe(0.1, 0.0, 250, 0.0, 3.0)
    wild = probabilistic_sharpe(0.1, 0.0, 250, -2.0, 12.0)
    assert wild < calm
    with pytest.raises(ValueError, match="two"):
        probabilistic_sharpe(0.1, 0.0, 1, 0.0, 3.0)


def test_deflated_sharpe_on_noise_is_unconvincing() -> None:
    rng = np.random.default_rng(0)
    trials = rng.standard_normal((500, 200))  # 200 worthless strategies
    srs = trials.mean(axis=0) / trials.std(axis=0, ddof=1)
    best = trials[:, int(np.argmax(srs))]
    out = deflated_sharpe(best, srs)
    assert out.n_trials == 200
    assert out.sr > 0.1  # the best one looks good on its own...
    assert out.dsr < 0.95  # ...but not after deflation


def test_deflated_sharpe_keeps_a_real_edge() -> None:
    rng = np.random.default_rng(1)
    trials = rng.standard_normal((500, 50))
    trials[:, 0] += 0.3  # one genuinely good strategy
    srs = trials.mean(axis=0) / trials.std(axis=0, ddof=1)
    out = deflated_sharpe(trials[:, 0], srs)
    assert out.dsr > 0.99


def test_constant_returns() -> None:
    out = deflated_sharpe(np.zeros(10), np.array([0.0, 0.1]))
    assert out.sr == 0.0
    assert out.kurt == 3.0
