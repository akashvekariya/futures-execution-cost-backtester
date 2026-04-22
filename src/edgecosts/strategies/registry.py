"""Strategy registry and parameter-grid expansion."""

from __future__ import annotations

import itertools
from collections.abc import Mapping

from edgecosts.config import StrategySpec
from edgecosts.strategies.base import StrategyFn
from edgecosts.strategies.ofi_momentum import ofi_momentum
from edgecosts.strategies.opening_range import opening_range_breakout
from edgecosts.strategies.vwap_reversion import vwap_reversion

REGISTRY: dict[str, StrategyFn] = {
    "ofi_momentum": ofi_momentum,
    "opening_range_breakout": opening_range_breakout,
    "vwap_reversion": vwap_reversion,
}


def get_strategy(name: str) -> StrategyFn:
    try:
        return REGISTRY[name]
    except KeyError:
        raise ValueError(f"unknown strategy {name!r}; known: {sorted(REGISTRY)}") from None


def param_grid(spec: StrategySpec) -> list[dict[str, float]]:
    """Cartesian product of the grid, in a stable order."""
    names = list(spec.grid)
    return [
        dict(zip(names, values, strict=True))
        for values in itertools.product(*(spec.grid[n] for n in names))
    ]


def config_id(strategy: str, params: Mapping[str, float]) -> str:
    """Readable, unique id such as ``ofi_momentum[entry_z=1.5,hold_minutes=5,...]``."""
    inner = ",".join(f"{k}={params[k]:g}" for k in sorted(params))
    return f"{strategy}[{inner}]"
