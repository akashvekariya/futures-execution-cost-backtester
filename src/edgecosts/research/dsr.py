"""Probabilistic and Deflated Sharpe Ratios (Bailey and Lopez de Prado, 2012 and 2014).

All Sharpe ratios here are *per period* (per session), not annualised.

``PSR(SR*)`` is the probability that the true Sharpe ratio exceeds ``SR*``
given an observed ``SR`` over ``T`` periods with the observed skewness and
(non-excess) kurtosis. The Deflated Sharpe Ratio is ``PSR(SR0)`` where
``SR0`` is the Sharpe ratio the best of ``N`` worthless trials would reach
by luck:

    SR0 = sqrt(V[SR_n]) * ((1 - g) * Z(1 - 1/N) + g * Z(1 - 1/(N e)))

with ``g`` the Euler-Mascheroni constant and ``Z`` the standard normal quantile.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

EULER_GAMMA = 0.5772156649015329


def expected_max_sharpe(n_trials: int, var_sr: float) -> float:
    """Expected maximum Sharpe ratio of ``n_trials`` skill-less strategies."""
    if n_trials < 1:
        raise ValueError("need at least one trial")
    if n_trials == 1 or var_sr <= 0:
        return 0.0
    z1 = stats.norm.ppf(1.0 - 1.0 / n_trials)
    z2 = stats.norm.ppf(1.0 - 1.0 / (n_trials * np.e))
    return float(np.sqrt(var_sr) * ((1.0 - EULER_GAMMA) * z1 + EULER_GAMMA * z2))


def probabilistic_sharpe(sr: float, sr_star: float, T: int, skew: float, kurt: float) -> float:
    """P(true SR > sr_star). ``kurt`` is Pearson kurtosis (3 for a normal)."""
    if T < 2:
        raise ValueError("need at least two observations")
    denom = 1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr * sr
    denom = max(denom, 1e-12)
    z = (sr - sr_star) * np.sqrt(T - 1.0) / np.sqrt(denom)
    return float(stats.norm.cdf(z))


@dataclass(frozen=True)
class DeflatedSharpe:
    sr: float
    sr0: float
    dsr: float
    n_trials: int
    var_sr: float
    T: int
    skew: float
    kurt: float


def deflated_sharpe(returns: np.ndarray, trial_srs: np.ndarray) -> DeflatedSharpe:
    """DSR of a return series selected out of trials with per-period Sharpe ``trial_srs``."""
    x = np.asarray(returns, dtype=float)
    srs = np.asarray(trial_srs, dtype=float)
    sd = x.std(ddof=1)
    sr = float(x.mean() / sd) if sd > 0 else 0.0
    skew = float(stats.skew(x)) if sd > 0 else 0.0
    kurt = float(stats.kurtosis(x, fisher=False)) if sd > 0 else 3.0
    var_sr = float(srs.var(ddof=1)) if srs.shape[0] > 1 else 0.0
    sr0 = expected_max_sharpe(srs.shape[0], var_sr)
    return DeflatedSharpe(
        sr=sr,
        sr0=sr0,
        dsr=probabilistic_sharpe(sr, sr0, x.shape[0], skew, kurt),
        n_trials=int(srs.shape[0]),
        var_sr=var_sr,
        T=int(x.shape[0]),
        skew=skew,
        kurt=kurt,
    )
