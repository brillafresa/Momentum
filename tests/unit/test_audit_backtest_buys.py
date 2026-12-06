"""
Offline tests for the backtest-buys L&I audit helpers (v5.2.1 harness).

Purpose
-------
Lock the pure parts of ``harness.audit_backtest_buys_leveraged_inverse``
(snapshot parsing + review-candidate classification) with mock snapshot dicts
and mock yfinance lookups — no network, no BackTestMomentum files.

Usage (from repo root)
----------------------
    python -m pytest tests/unit/test_audit_backtest_buys.py -q
"""

from __future__ import annotations

from harness.audit_backtest_buys_leveraged_inverse import (
    collect_us_buy_tickers,
    review_candidates,
)


def test_collect_us_buy_tickers_skips_non_us_and_dedupes() -> None:
    snapshots = [
        {"events": {"new_buys": [{"ticker": "tsla"}, {"ticker": "005930.KS"}, {"ticker": "CHAU"}]}},
        {"events": {"new_buys": [{"ticker": "TSLA"}, {"ticker": "0700.HK"}, {"ticker": "7203.T"}]}},
        {"events": {"new_buys": []}},
        {"events": {}},
        {},
    ]
    assert collect_us_buy_tickers(snapshots) == ["CHAU", "TSLA"]


def test_review_candidates_flags_only_unblocked_leveraged_funds() -> None:
    lookups = {
        # Missed L&I fund (not curated, name/category leveraged) → candidate.
        "NEWLI": {"quoteType": "ETF", "longName": "Acme China Bull Fund", "category": "Trading--Leveraged Equity"},
        # Already blocked by curated list → not a candidate.
        "CHAU": {
            "quoteType": "ETF",
            "longName": "Direxion Daily CSI 300 China A Share Bull 2X Shares",
            "category": "Trading--Leveraged Equity",
        },
        # Plain 1x ETFs → not candidates.
        "QQQ": {"quoteType": "ETF", "longName": "Invesco QQQ Trust", "category": "Large Growth"},
        "SHV": {"quoteType": "ETF", "longName": "iShares Short Treasury Bond ETF", "category": "Ultrashort Bond"},
        # Stocks / unresolved are ignored.
        "UCTT": {"quoteType": "EQUITY", "longName": "Ultra Clean Holdings, Inc."},
        "GONE": {"error": "HTTPError"},
    }
    got = [t for t, _ in review_candidates(lookups)]
    # SHV's name contains "Short" (suspect token) and it is not blocked → surfaced for
    # human review; the audit never auto-adds tickers.
    assert got == ["NEWLI", "SHV"]
