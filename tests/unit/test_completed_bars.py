"""Unit tests for strategy.completed_bars (KST session truncation)."""

from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from strategy.completed_bars import (
    classify_market,
    last_completed_session_date,
    truncate_incomplete_bars,
)

KST = ZoneInfo("Asia/Seoul")


def _panel() -> pd.DataFrame:
    # Mon 2024-06-03 .. Fri 2024-06-07 plus Mon 2024-06-10
    idx = pd.to_datetime(
        [
            "2024-06-03",
            "2024-06-04",
            "2024-06-05",
            "2024-06-06",
            "2024-06-07",
            "2024-06-10",
        ]
    )
    return pd.DataFrame(
        {
            "005930.KS": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "AAPL": [10.0, 11.0, 12.0, 13.0, 14.0, 15.0],
        },
        index=idx,
    )


def test_classify_market_kr_vs_us() -> None:
    assert classify_market("005930.KS") == "KR"
    assert classify_market("035420.KQ") == "KR"
    assert classify_market("AAPL") == "US"
    assert classify_market("VOO") == "US"


def test_kr_mid_session_excludes_today_kr_keeps_prior_us() -> None:
    # Tuesday 2024-06-11 10:30 KST — KR open, US prior session already closed.
    now = datetime(2024, 6, 11, 10, 30, tzinfo=KST)
    assert last_completed_session_date("KR", now) == datetime(2024, 6, 10).date()
    # US Monday 2024-06-10 session closed at 16:00 ET = Tue 05:00 KST (EDT),
    # so by 10:30 KST Tuesday the Monday US bar is complete.
    assert last_completed_session_date("US", now) == datetime(2024, 6, 10).date()

    panel = _panel()
    # Extend panel with a incomplete Tue row for KR/US
    panel.loc[pd.Timestamp("2024-06-11"), "005930.KS"] = 99.0
    panel.loc[pd.Timestamp("2024-06-11"), "AAPL"] = 99.0
    result = truncate_incomplete_bars(panel, now_kst=now)
    assert result.kr_asof_date == datetime(2024, 6, 10).date()
    assert pd.Timestamp("2024-06-11") not in result.frame.index
    assert pd.Timestamp("2024-06-10") in result.frame.index
    assert result.truncated_bars >= 1


def test_us_evening_session_excludes_incomplete_us_keeps_kr() -> None:
    # Monday 2024-06-10 23:30 KST — KR already closed; US cash session open.
    now = datetime(2024, 6, 10, 23, 30, tzinfo=KST)
    assert last_completed_session_date("KR", now) == datetime(2024, 6, 10).date()
    # US Monday session still open at 10:30 ET → asof = prior weekday Fri 06-07
    assert last_completed_session_date("US", now) == datetime(2024, 6, 7).date()

    panel = _panel()
    result = truncate_incomplete_bars(panel, now_kst=now)
    assert result.frame["005930.KS"].dropna().index.max() == pd.Timestamp("2024-06-10")
    assert result.frame["AAPL"].dropna().index.max() == pd.Timestamp("2024-06-07")
    assert result.truncated_bars >= 1


def test_after_both_closes_keeps_same_calendar_day() -> None:
    # Tuesday 2024-06-11 06:30 KST — US Monday closed (05:00 KST EDT), KR not yet open.
    # KR asof still prior day Mon 06-10; US asof Mon 06-10.
    now = datetime(2024, 6, 11, 6, 30, tzinfo=KST)
    assert last_completed_session_date("KR", now) == datetime(2024, 6, 10).date()
    assert last_completed_session_date("US", now) == datetime(2024, 6, 10).date()

    # Wednesday 2024-06-12 06:30 KST after US Tue close, KR Tue closed previous day
    now2 = datetime(2024, 6, 12, 6, 30, tzinfo=KST)
    assert last_completed_session_date("KR", now2) == datetime(2024, 6, 11).date()
    assert last_completed_session_date("US", now2) == datetime(2024, 6, 11).date()


def test_weekend_uses_prior_weekday() -> None:
    # Saturday 2024-06-08 12:00 KST
    now = datetime(2024, 6, 8, 12, 0, tzinfo=KST)
    assert last_completed_session_date("KR", now) == datetime(2024, 6, 7).date()
    assert last_completed_session_date("US", now) == datetime(2024, 6, 7).date()


def test_naive_now_kst_treated_as_seoul() -> None:
    now = datetime(2024, 6, 10, 10, 0)  # naive
    assert last_completed_session_date("KR", now) == datetime(2024, 6, 7).date()
