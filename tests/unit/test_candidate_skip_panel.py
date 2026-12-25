"""Skip keeps rejected candidates visible and restores them when unchecked."""

from __future__ import annotations

import pandas as pd

from strategy.decision_engine import run_daily_decision
from strategy.models import PortfolioState, ReasonCode
from ui.session_store import (
    apply_skip_checkbox,
    candidate_review_panel_visible,
    entry_candidates_from_decision,
    rejected_tickers_for_review_panel,
)


def _snap() -> pd.DataFrame:
    return pd.DataFrame.from_dict(
        {
            "TOP": {
                "FMS": 9.0,
                "Tradeable": True,
                "Close": 50.0,
                "Low": 49.0,
                "MED3": 50.0,
                "Close_KRW": 50.0,
                "EMA20": 48.0,
                "EMA50": 47.0,
                "R_1M": 0.2,
            },
            "NXT": {
                "FMS": 8.0,
                "Tradeable": True,
                "Close": 40.0,
                "Low": 39.0,
                "MED3": 40.0,
                "Close_KRW": 40.0,
                "EMA20": 38.0,
                "EMA50": 37.0,
                "R_1M": 0.15,
            },
        },
        orient="index",
    )


def _decide(rejected):
    return run_daily_decision(
        PortfolioState(),
        100_000_000,
        50_000_000,
        _snap(),
        {"US": "NORMAL", "KR": "NORMAL"},
        rejected,
        asof="2026-12-12",
        dry_run=True,
    )


def test_rejected_candidate_stays_displayable_after_skip():
    first = _decide([])
    candidates = entry_candidates_from_decision(
        first.reason_by_ticker, first.diagnostics
    )
    assert "TOP" in candidates

    rejected = apply_skip_checkbox([], "TOP", True)
    after = _decide(rejected)
    assert after.reason_by_ticker.get("TOP") == ReasonCode.HUMAN_REJECTED.value
    candidates_after = entry_candidates_from_decision(
        after.reason_by_ticker, after.diagnostics
    )
    assert "TOP" not in candidates_after
    shown = rejected_tickers_for_review_panel(rejected, candidates_after)
    assert shown == ["TOP"]
    assert candidate_review_panel_visible(candidates_after, rejected) is True


def test_panel_visible_when_every_candidate_is_skipped():
    first = _decide([])
    candidates = entry_candidates_from_decision(
        first.reason_by_ticker, first.diagnostics
    )
    rejected = list(candidates)
    after = _decide(rejected)
    candidates_after = entry_candidates_from_decision(
        after.reason_by_ticker, after.diagnostics
    )
    assert candidates_after == []
    assert candidate_review_panel_visible(candidates_after, rejected) is True
    shown = rejected_tickers_for_review_panel(rejected, candidates_after)
    assert set(shown) == set(rejected)


def test_unchecking_skip_restores_original_candidate():
    first = _decide([])
    original = entry_candidates_from_decision(
        first.reason_by_ticker, first.diagnostics
    )
    rejected = apply_skip_checkbox([], "TOP", True)
    skipped = _decide(rejected)
    skipped_cands = entry_candidates_from_decision(
        skipped.reason_by_ticker, skipped.diagnostics
    )
    assert "TOP" not in skipped_cands
    assert "NXT" in skipped_cands

    restored_rejects = apply_skip_checkbox(rejected, "TOP", False)
    restored = _decide(restored_rejects)
    restored_cands = entry_candidates_from_decision(
        restored.reason_by_ticker, restored.diagnostics
    )
    assert restored_rejects == []
    assert restored.reason_by_ticker.get("TOP") == ReasonCode.NEW_ENTRY.value
    assert "TOP" in restored_cands
    assert restored_cands == original
