"""Offline tests for ui.session_store."""

from __future__ import annotations

from pathlib import Path

import json

from ui.session_store import (
    apply_skip_checkbox,
    bump_plan_generation,
    candidate_review_panel_visible,
    checklist_item_id,
    checklist_widget_key,
    empty_session,
    entry_candidates_from_decision,
    load_session,
    load_settings,
    rejected_tickers_for_review_panel,
    retain_checked_ids_for_plan,
    save_session,
    save_settings,
    session_path,
    toggle_checked,
)


def test_session_roundtrip_and_checkbox(tmp_path: Path):
    sess = empty_session("2026-12-13")
    sess["rejected_tickers"] = ["AAA"]
    save_session(tmp_path, sess)
    loaded = load_session(tmp_path, "2026-12-13")
    assert loaded["date"] == "2026-12-13"
    assert loaded["rejected_tickers"] == ["AAA"]
    assert loaded["committed"] is False
    assert loaded["pre_holdings"] is None
    sess["pre_holdings"] = {"035900.KQ": 25.0, "122870.KQ": 2.0}
    save_session(tmp_path, sess)
    again_pre = load_session(tmp_path, "2026-12-13")
    assert again_pre["pre_holdings"]["035900.KQ"] == 25.0

    item_id = checklist_item_id(
        "emergency",
        {"ticker": "AAA", "side": "SELL", "qty": 10, "reason_code": "EXIT_HARD_STOP"},
    )
    updated = toggle_checked(loaded, item_id, True)
    assert item_id in updated["checked_ids"]
    save_session(tmp_path, updated)
    again = load_session(tmp_path, "2026-12-13")
    assert item_id in again["checked_ids"]
    unchecked = toggle_checked(again, item_id, False)
    assert item_id not in unchecked["checked_ids"]


def test_settings_ignored_tickers(tmp_path: Path):
    assert load_settings(tmp_path)["ignored_tickers"] == ["2563"]
    save_settings(tmp_path, {"ignored_tickers": ["2563", "CASH"]})
    assert load_settings(tmp_path)["ignored_tickers"] == ["2563", "CASH"]


def test_entry_candidates_from_decision():
    cands = entry_candidates_from_decision(
        {"A": "NEW_ENTRY", "B": "READMIT", "C": "HOLD"},
        {"new_buys": ["A", "D"]},
    )
    assert cands == ["A", "B", "D"]


def test_rejected_panel_helpers_keep_skipped_rows_visible():
    rejected = apply_skip_checkbox(["KEEP"], "TOP", True)
    assert rejected == ["KEEP", "TOP"]
    shown = rejected_tickers_for_review_panel(rejected, ["NXT"])
    assert shown == ["KEEP", "TOP"]
    assert candidate_review_panel_visible([], rejected) is True
    assert candidate_review_panel_visible([], []) is False
    restored = apply_skip_checkbox(rejected, "TOP", False)
    assert restored == ["KEEP"]


def _sched_sell_item(ticker: str = "293490.KQ", qty: int = 8) -> dict:
    return {
        "ticker": ticker,
        "side": "SELL",
        "qty": qty,
        "reason_code": "SCHEDULED_LIQ",
    }


def test_empty_session_starts_plan_seq_zero():
    sess = empty_session("2026-12-23")
    assert sess["plan_seq"] == 0
    assert sess["checked_ids"] == []


def test_old_session_json_without_plan_seq_loads_as_zero(tmp_path: Path):
    path = session_path(tmp_path, "2026-12-23")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "date": "2026-12-23",
                "checked_ids": ["sched_sell:SELL:293490.KQ:8:SCHEDULED_LIQ:None"],
                "committed": True,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    loaded = load_session(tmp_path, "2026-12-23")
    assert loaded["plan_seq"] == 0
    assert loaded["checked_ids"] == ["sched_sell:SELL:293490.KQ:8:SCHEDULED_LIQ:None"]
    assert loaded["committed"] is True


def test_bump_plan_generation_clears_same_ticker_qty_check(tmp_path: Path):
    """Morning check of 293490.KQ 8 must not survive an afternoon plan bump."""
    sess = empty_session("2026-12-23")
    sess["plan_seq"] = 1
    item_id = checklist_item_id("sched_sell", _sched_sell_item())
    assert item_id == "sched_sell:SELL:293490.KQ:8:SCHEDULED_LIQ:None"
    sess = toggle_checked(sess, item_id, True)
    assert item_id in sess["checked_ids"]
    key_morning = checklist_widget_key(1, item_id)
    assert key_morning == f"chk_1_{item_id}"

    bump_plan_generation(sess)
    assert sess["plan_seq"] == 2
    assert sess["checked_ids"] == []
    key_afternoon = checklist_widget_key(sess["plan_seq"], item_id)
    assert key_afternoon == f"chk_2_{item_id}"
    assert key_morning != key_afternoon

    save_session(tmp_path, sess)
    loaded = load_session(tmp_path, "2026-12-23")
    assert loaded["plan_seq"] == 2
    assert loaded["checked_ids"] == []


def test_same_plan_seq_save_reload_keeps_checked_ids(tmp_path: Path):
    """F5 simulation: same generation reload keeps the current round's checks."""
    sess = empty_session("2026-12-23")
    sess["plan_seq"] = 1
    item_id = checklist_item_id("sched_sell", _sched_sell_item())
    sess = toggle_checked(sess, item_id, True)
    save_session(tmp_path, sess)
    loaded = load_session(tmp_path, "2026-12-23")
    assert loaded["plan_seq"] == 1
    assert item_id in loaded["checked_ids"]
    assert checklist_widget_key(loaded["plan_seq"], item_id) == f"chk_1_{item_id}"


def test_retain_checked_ids_for_plan_drops_only_vanished_items():
    sess = empty_session("2026-12-23")
    sess["plan_seq"] = 1
    keep = checklist_item_id("sched_sell", _sched_sell_item())
    drop = checklist_item_id(
        "sched_buy",
        {"ticker": "AAA", "side": "BUY", "qty": 3, "reason_code": "NEW_ENTRY"},
    )
    sess["checked_ids"] = [keep, drop]
    retain_checked_ids_for_plan(
        sess,
        {
            "emergency_sells": [],
            "scheduled_sells": [_sched_sell_item()],
            "scheduled_buys": [],
            "trailing_auto_orders": [],
        },
    )
    assert sess["plan_seq"] == 1
    assert sess["checked_ids"] == [keep]
