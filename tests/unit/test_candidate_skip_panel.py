"""Skip keeps rejected candidates visible and restores them when unchecked."""

from __future__ import annotations

import pandas as pd

from strategy.decision_engine import run_daily_decision
from strategy.models import PortfolioState, PositionState, ReasonCode, SlotStatus
from strategy.order_planner import build_execution_plan
from ui.session_store import (
    apply_rejected_asof_release,
    apply_skip_checkbox,
    candidate_review_panel_visible,
    empty_session,
    entry_candidates_from_decision,
    load_session,
    rejected_tickers_for_review_panel,
    save_session,
    snapshot_rejected_market_asof,
)


def _row(fms: float, close: float = 50.0) -> dict:
    return {
        "FMS": fms,
        "Tradeable": True,
        "Close": close,
        "Low": close - 1.0,
        "MED3": close,
        "Close_KRW": close,
        "EMA20": close - 2.0,
        "EMA50": close - 3.0,
        "R_1M": 0.2,
    }


def _snap_two() -> pd.DataFrame:
    return pd.DataFrame.from_dict(
        {"TOP": _row(9.0, 50.0), "NXT": _row(8.0, 40.0)},
        orient="index",
    )


def _snap_ranked() -> pd.DataFrame:
    rows = {
        "TOP": _row(9.0, 50.0),
        "NXT": _row(8.0, 40.0),
        "TRD": _row(7.0, 30.0),
    }
    for i in range(24):
        rows[f"H{i:02d}"] = _row(3.0, 10.0)
    return pd.DataFrame.from_dict(rows, orient="index")


def _one_slot_state() -> PortfolioState:
    """Twenty-four IN names so only one new-entry slot remains."""
    state = PortfolioState()
    for i in range(24):
        ticker = f"H{i:02d}"
        state.positions[ticker] = PositionState(
            ticker=ticker,
            slot_status=SlotStatus.IN.value,
            shares=10,
            avg_price=10.0,
            cost_basis_krw=100.0,
            market="US",
        )
    return state


def _decide(rejected, snap=None, state=None):
    return run_daily_decision(
        state if state is not None else PortfolioState(),
        100_000_000,
        50_000_000,
        snap if snap is not None else _snap_two(),
        {"US": "NORMAL", "KR": "NORMAL"},
        rejected,
        asof="2026-12-12",
        dry_run=True,
    )


def _candidates_and_buys(decision):
    plan = build_execution_plan(decision.intents, decision.next_state, [])
    candidates = entry_candidates_from_decision(
        decision.reason_by_ticker,
        decision.diagnostics,
        plan,
    )
    buys = [
        str(item.ticker)
        for item in plan.scheduled_buys
        if str(item.reason_code) in {"NEW_ENTRY", "READMIT"}
    ]
    return candidates, buys, plan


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
        after.reason_by_ticker, after.diagnostics, rejected=rejected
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
        after.reason_by_ticker, after.diagnostics, rejected=rejected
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
        skipped.reason_by_ticker, skipped.diagnostics, rejected=rejected
    )
    assert "TOP" not in skipped_cands
    assert "NXT" in skipped_cands

    restored_rejects = apply_skip_checkbox(rejected, "TOP", False)
    restored = _decide(restored_rejects)
    restored_cands = entry_candidates_from_decision(
        restored.reason_by_ticker, restored.diagnostics, rejected=restored_rejects
    )
    assert restored_rejects == []
    assert restored.reason_by_ticker.get("TOP") == ReasonCode.NEW_ENTRY.value
    assert "TOP" in restored_cands
    assert restored_cands == original


def test_skip_promotes_next_ranked_candidate_into_review_and_buys():
    snap = _snap_ranked()
    state = _one_slot_state()
    first = _decide([], snap=snap, state=state)
    candidates, buys, _plan = _candidates_and_buys(first)
    assert candidates == ["TOP"]
    assert buys == ["TOP"]

    rejected = apply_skip_checkbox([], "TOP", True)
    after_top = _decide(rejected, snap=snap, state=state)
    candidates, buys, _plan = _candidates_and_buys(after_top)
    candidates = entry_candidates_from_decision(
        after_top.reason_by_ticker,
        after_top.diagnostics,
        _plan,
        rejected,
    )
    assert "NXT" in candidates
    assert "NXT" in buys
    assert "TOP" not in candidates
    assert "TRD" not in candidates

    rejected = apply_skip_checkbox(rejected, "NXT", True)
    after_nxt = _decide(rejected, snap=snap, state=state)
    _cands, buys, plan = _candidates_and_buys(after_nxt)
    candidates = entry_candidates_from_decision(
        after_nxt.reason_by_ticker,
        after_nxt.diagnostics,
        plan,
        rejected,
    )
    assert candidates == ["TRD"]
    assert buys == ["TRD"]

    restored_rejects = apply_skip_checkbox(rejected, "NXT", False)
    restored = _decide(restored_rejects, snap=snap, state=state)
    _cands, buys, plan = _candidates_and_buys(restored)
    candidates = entry_candidates_from_decision(
        restored.reason_by_ticker,
        restored.diagnostics,
        plan,
        restored_rejects,
    )
    assert "NXT" in candidates
    assert "NXT" in buys
    assert "TRD" not in candidates
    assert "TRD" not in buys


def test_skip_all_ranked_candidates_leaves_rejected_rows():
    snap = _snap_ranked()
    state = _one_slot_state()
    rejected = ["TOP", "NXT", "TRD"]
    after = _decide(rejected, snap=snap, state=state)
    _cands, buys, plan = _candidates_and_buys(after)
    candidates = entry_candidates_from_decision(
        after.reason_by_ticker,
        after.diagnostics,
        plan,
        rejected,
    )
    rejected_rows = rejected_tickers_for_review_panel(rejected, candidates)
    assert candidates == []
    assert buys == []
    assert rejected_rows == ["TOP", "NXT", "TRD"]
    assert candidate_review_panel_visible(candidates, rejected) is True


def test_merge_includes_scheduled_buy_missing_from_reason_and_diagnostics():
    plan = {
        "scheduled_buys": [
            {"ticker": "ONLYPLAN", "reason_code": "NEW_ENTRY"},
            {"ticker": "READPLAN", "reason_code": "READMIT"},
            {"ticker": "TIER", "reason_code": "BUY_TIER1"},
        ]
    }
    cands = entry_candidates_from_decision(
        {"HOLDME": "HOLD"},
        {"new_buys": []},
        plan,
        rejected=["SKIPME"],
    )
    assert cands == ["ONLYPLAN", "READPLAN"]
    skipped = entry_candidates_from_decision(
        {"ONLYPLAN": "NEW_ENTRY"},
        {"new_buys": ["ONLYPLAN"]},
        plan,
        rejected=["ONLYPLAN"],
    )
    assert "ONLYPLAN" not in skipped
    assert "READPLAN" in skipped


def test_kr_skip_releases_when_kr_asof_advances_us_skip_stays():
    session = empty_session("2026-12-30")
    session["rejected_tickers"] = ["053800.KQ", "AAPL"]
    session["rejected_market_asof"] = snapshot_rejected_market_asof(
        {"KR": "2026-12-30", "US": "2026-12-30"}
    )
    changed = apply_rejected_asof_release(
        session, {"KR": "2026-12-31", "US": "2026-12-30"}
    )
    assert changed is True
    assert session["rejected_tickers"] == ["AAPL"]
    assert session["rejected_market_asof"] == {"KR": "2026-12-31", "US": "2026-12-30"}


def test_old_session_skip_without_asof_is_not_auto_released(tmp_path):
    session = empty_session("2026-12-30")
    session["rejected_tickers"] = ["053800.KQ", "AAPL"]
    save_session(tmp_path, session)
    loaded = load_session(tmp_path, "2026-12-30")
    loaded.pop("rejected_market_asof", None)
    changed = apply_rejected_asof_release(
        loaded, {"KR": "2026-12-31", "US": "2026-12-31"}
    )
    assert changed is False
    assert loaded["rejected_tickers"] == ["053800.KQ", "AAPL"]
