"""Offline tests for ui.session_store."""

from __future__ import annotations

from pathlib import Path

from ui.session_store import (
    checklist_item_id,
    empty_session,
    entry_candidates_from_decision,
    load_session,
    load_settings,
    save_session,
    save_settings,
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
