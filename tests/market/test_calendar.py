from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from edgecosts.config import Settings
from edgecosts.market.calendar import (
    contract_code,
    list_contracts,
    nth_weekday,
    roll_schedule,
    session_dates,
)


def test_nth_weekday_third_friday() -> None:
    assert nth_weekday(2024, 3, weekday=4, n=3) == date(2024, 3, 15)
    assert nth_weekday(2024, 6, weekday=4, n=3) == date(2024, 6, 21)
    assert nth_weekday(2024, 12, weekday=4, n=3) == date(2024, 12, 20)


def test_contract_code_uses_month_letters() -> None:
    assert contract_code("EAX", date(2024, 3, 15)) == "EAXH24"
    assert contract_code("EAX", date(2025, 12, 19)) == "EAXZ25"


def test_session_dates_skip_weekends() -> None:
    days = session_dates(date(2024, 3, 1), 6)
    assert len(days) == 6
    assert all(d.weekday() < 5 for d in days)
    assert days[0] == pd.Timestamp("2024-03-01")
    assert days[1] == pd.Timestamp("2024-03-04")  # Friday -> Monday


def test_list_contracts_covers_window(default_settings: Settings) -> None:
    contracts = list_contracts(default_settings.contract, date(2024, 1, 2), date(2024, 12, 31))
    codes = [c.code for c in contracts]
    assert codes[:4] == ["EAXH24", "EAXM24", "EAXU24", "EAXZ24"]
    h24 = contracts[0]
    assert h24.expiry == date(2024, 3, 15)
    assert h24.roll_date == date(2024, 3, 7)  # 8 calendar days before expiry


def test_roll_schedule_active_and_secondary(default_settings: Settings) -> None:
    sessions = session_dates(date(2024, 2, 26), 20)
    sched = roll_schedule(default_settings.contract, sessions).set_index("session_date")
    # well before the roll only the front trades
    assert sched.loc["2024-02-26", "active"] == "EAXH24"
    assert pd.isna(sched.loc["2024-02-26", "secondary"])
    # five sessions before the roll the June contract is listed as secondary
    assert sched.loc["2024-02-29", "secondary"] == "EAXM24"
    assert sched.loc["2024-03-06", "active"] == "EAXH24"
    # roll date: June becomes active, March keeps trading until expiry
    assert sched.loc["2024-03-07", "active"] == "EAXM24"
    assert sched.loc["2024-03-15", "secondary"] == "EAXH24"
    assert pd.isna(sched.loc["2024-03-18", "secondary"])


def test_secondary_share_peaks_at_roll(default_settings: Settings) -> None:
    sessions = session_dates(date(2024, 2, 26), 20)
    sched = roll_schedule(default_settings.contract, sessions).set_index("session_date")
    share = sched["secondary_share"].fillna(0.0)
    assert share.max() <= 0.5
    assert share.loc["2024-03-06"] > share.loc["2024-02-29"]  # ramps into the roll
    assert share.loc["2024-03-07"] > share.loc["2024-03-15"]  # decays into expiry
    assert (share[sched["secondary"].isna()] == 0).all()


def test_roll_schedule_needs_sorted_sessions(default_settings: Settings) -> None:
    sessions = session_dates(date(2024, 2, 26), 5)[::-1]
    with pytest.raises(ValueError, match="sorted"):
        roll_schedule(default_settings.contract, pd.DatetimeIndex(sessions))
