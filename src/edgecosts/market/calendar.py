"""Trading calendar, quarterly expiries and the roll schedule.

Rules (all fictional and configurable):

* sessions are weekdays; there is no holiday calendar;
* a contract expires on the n-th given weekday of its expiry month;
* it stops being the *active* (most liquid) contract on its roll date,
  ``roll_days_before_expiry`` calendar days before expiry, but keeps trading
  as the *secondary* contract until expiry;
* the next contract is listed ``listing_lead_sessions`` sessions before the
  roll, so two months overlap around every roll.
"""

from __future__ import annotations

import calendar as _cal
from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import pandas as pd

from edgecosts.config import ContractSpec

MONTH_CODES = {
    1: "F",
    2: "G",
    3: "H",
    4: "J",
    5: "K",
    6: "M",
    7: "N",
    8: "Q",
    9: "U",
    10: "V",
    11: "X",
    12: "Z",
}
SECONDARY_SHARE_FLOOR = 0.05
SECONDARY_SHARE_PEAK = 0.40


@dataclass(frozen=True)
class ContractMonth:
    code: str
    expiry: date
    roll_date: date


def nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    """Date of the n-th ``weekday`` (Mon=0) in a month."""
    first_weekday, _ = _cal.monthrange(year, month)
    offset = (weekday - first_weekday) % 7
    return date(year, month, 1 + offset + 7 * (n - 1))


def contract_code(root: str, expiry: date) -> str:
    return f"{root}{MONTH_CODES[expiry.month]}{expiry.year % 100:02d}"


def session_dates(start: date, n_sessions: int) -> pd.DatetimeIndex:
    """``n_sessions`` consecutive weekdays starting on or after ``start``."""
    return pd.bdate_range(start=start, periods=n_sessions)


def list_contracts(spec: ContractSpec, first: date, last: date) -> list[ContractMonth]:
    """All contract months whose roll window touches ``[first, last]``, plus one more."""
    out: list[ContractMonth] = []
    year = first.year
    while True:
        for month in sorted(spec.expiry_months):
            expiry = nth_weekday(year, month, spec.expiry_weekday, spec.expiry_nth_weekday)
            if expiry < first:
                continue
            roll = expiry - timedelta(days=spec.roll_days_before_expiry)
            out.append(ContractMonth(contract_code(spec.root, expiry), expiry, roll))
            if roll > last and len(out) >= 2:
                return out
        year += 1


def _active_index(session_days: np.ndarray, rolls: np.ndarray) -> np.ndarray:
    """Index of the active contract per session: the first one whose roll is later."""
    return np.searchsorted(rolls, session_days, side="right")


def roll_schedule(spec: ContractSpec, sessions: pd.DatetimeIndex) -> pd.DataFrame:
    """Per session: active contract, secondary (deferred or expiring) contract and its share.

    ``secondary_share`` is the fraction of total volume that trades in the
    secondary contract. It ramps up into the roll and decays into expiry.
    """
    if not sessions.is_monotonic_increasing:
        raise ValueError("sessions must be sorted ascending")
    contracts = list_contracts(spec, sessions[0].date(), sessions[-1].date())
    days = sessions.to_numpy().astype("datetime64[D]")
    rolls = np.array([c.roll_date for c in contracts], dtype="datetime64[D]")
    expiries = np.array([c.expiry for c in contracts], dtype="datetime64[D]")
    active = _active_index(days, rolls)
    # session position of each roll date (first session on/after the roll)
    roll_pos = np.searchsorted(days, rolls, side="left")

    rows = []
    for pos, (day, k) in enumerate(zip(days, active, strict=True)):
        secondary, share = _secondary_for(pos, day, int(k), roll_pos, expiries, days, spec)
        rows.append(
            {
                "session_date": pd.Timestamp(day),
                "active": contracts[k].code,
                "active_expiry": pd.Timestamp(expiries[k]),
                "secondary": contracts[secondary].code if secondary is not None else None,
                "secondary_expiry": (
                    pd.Timestamp(expiries[secondary]) if secondary is not None else pd.NaT
                ),
                "secondary_share": share,
            }
        )
    out = pd.DataFrame(rows)
    for col in ("session_date", "active_expiry", "secondary_expiry"):
        out[col] = pd.to_datetime(out[col]).astype("datetime64[ns]")
    return out


def _secondary_for(
    pos: int,
    day: np.datetime64,
    k: int,
    roll_pos: np.ndarray,
    expiries: np.ndarray,
    days: np.ndarray,
    spec: ContractSpec,
) -> tuple[int | None, float]:
    lead = spec.listing_lead_sessions
    # deferred contract listed ahead of the coming roll
    sessions_to_roll = int(roll_pos[k]) - pos
    if 1 <= sessions_to_roll <= lead and k + 1 < len(expiries):
        ramp = (lead - sessions_to_roll) / max(lead - 1, 1)
        return k + 1, SECONDARY_SHARE_FLOOR + (SECONDARY_SHARE_PEAK - SECONDARY_SHARE_FLOOR) * ramp
    # previous (expiring) contract still trading after its roll
    if k >= 1 and day <= expiries[k - 1]:
        start = int(roll_pos[k - 1])
        end = int(np.searchsorted(days, expiries[k - 1], side="right")) - 1
        span = max(end - start, 1)
        decay = (pos - start) / span
        return k - 1, SECONDARY_SHARE_PEAK - (SECONDARY_SHARE_PEAK - SECONDARY_SHARE_FLOOR) * decay
    return None, float("nan")
