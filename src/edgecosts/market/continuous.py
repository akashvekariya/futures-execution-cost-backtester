"""Continuous futures series and why returns must be computed within one contract.

Around a roll the active contract changes from the expiring month to the next
one, which trades at a different price (carry). Three ways to look at it:

* **unadjusted**: concatenate the active contract's prices. The roll shows up
  as a fake price jump equal to the calendar spread.
* **back-adjusted** (additive): shift all earlier prices by each roll gap so
  the series is continuous. Point differences are now right, but the price
  *level* of old data is fictional, so percentage returns are distorted (and a
  long history can even go negative).
* **within-contract returns**: difference each contract only against itself.
  This is the ground truth the other two should be checked against.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd


def add_mid(bars: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with a ``mid`` column."""
    return bars.assign(mid=(bars["bid"] + bars["ask"]) / 2.0)


def active_bars(bars: pd.DataFrame) -> pd.DataFrame:
    """The bars of the active (most liquid) contract only, in time order, with ``mid``."""
    act = bars.loc[bars["is_active"]].sort_values("ts", kind="stable")
    return add_mid(act).reset_index(drop=True)


def within_contract_returns(bars: pd.DataFrame) -> pd.Series:
    """Mid-price change of the active contract versus *its own* previous bar.

    On the first bar after a roll the previous bar of the new contract exists
    because it was already listed as the deferred month.
    """
    allbars = add_mid(bars).sort_values(["contract", "ts"], kind="stable")
    allbars["ret"] = allbars.groupby("contract", observed=True)["mid"].diff()
    act = allbars.loc[allbars["is_active"]].sort_values("ts", kind="stable")
    return act["ret"].reset_index(drop=True).rename("within_contract_return")


def roll_gaps(bars: pd.DataFrame) -> pd.DataFrame:
    """Calendar-spread gap at each roll, measured on the last bar before the switch."""
    act = active_bars(bars)
    switch = act["contract"].astype(str).ne(act["contract"].astype(str).shift())
    switch.iloc[0] = False
    rows = []
    for pos in np.flatnonzero(switch.to_numpy()):
        prev_ts = act["ts"].iloc[pos - 1]
        old, new = str(act["contract"].iloc[pos - 1]), str(act["contract"].iloc[pos])
        at_prev = bars.loc[bars["ts"] == prev_ts].set_index(
            bars.loc[bars["ts"] == prev_ts, "contract"].astype(str)
        )
        mids = (at_prev["bid"] + at_prev["ask"]) / 2.0
        if new not in mids.index:
            raise ValueError(f"{new} was not listed before its roll; cannot measure the gap")
        rows.append(
            {
                "roll_ts": act["ts"].iloc[pos],
                "from_contract": old,
                "to_contract": new,
                "gap": float(mids[new] - mids[old]),
            }
        )
    return pd.DataFrame(rows, columns=["roll_ts", "from_contract", "to_contract", "gap"])


def continuous_series(
    bars: pd.DataFrame, method: Literal["unadjusted", "back_adjusted"]
) -> pd.Series:
    """Continuous mid-price series of the active contract, indexed by bar timestamp."""
    act = active_bars(bars)
    series = act.set_index("ts")["mid"].rename(f"mid_{method}")
    if method == "unadjusted":
        return series
    gaps = roll_gaps(bars)
    adjustment = np.zeros(len(series))
    ts = series.index.to_numpy()
    for roll_ts, gap in zip(gaps["roll_ts"], gaps["gap"], strict=True):
        adjustment[ts < np.datetime64(roll_ts)] += gap
    return series + adjustment
