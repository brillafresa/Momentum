"""Offline tests for ui.session_store."""

from __future__ import annotations

from pathlib import Path

import json

from ui.session_store import (
    apply_skip_checkbox,
    bump_plan_generation,
    candidate_review_panel_visible,
    checklist_ids_for_plan,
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
    assert loaded["pre_auto_rp_cash_krw"] is None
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


def _cancel_buy_item(**kw) -> dict:
    row = {
        "ticker": "RCEL",
        "name": "아비타 메디컬",
        "market": "US",
        "side": "BUY",
        "qty": 34.0,
        "reservation_id": "850",
        "reason_code": "850",
        "sell_reason_code": "FORCE_LIQ_G2",
        "sell_qty": 37,
    }
    row.update(kw)
    return row


def test_cancel_buy_conflict_is_checklist_item_and_check_is_tracked():
    item = _cancel_buy_item()
    item_id = checklist_item_id("cancel_buy", item)
    assert item_id == "cancel_buy:BUY:RCEL:34.0:850:None:850"
    planner_row = {
        "ticker": "RCEL",
        "market": "US",
        "side": "BUY",
        "qty": 34.0,
        "reservation_id": "850",
        "sell_qty": 37,
    }
    assert checklist_item_id("cancel_buy", planner_row) == item_id
    plan = {
        "emergency_sells": [],
        "scheduled_sells": [
            {
                "ticker": "RCEL",
                "side": "SELL",
                "qty": 37,
                "reason_code": "FORCE_LIQ_G2",
            }
        ],
        "scheduled_buys": [],
        "trailing_auto_orders": [],
        "cancel_buy_reservations": [item],
    }
    ids = checklist_ids_for_plan(plan)
    assert item_id in ids
    sess = empty_session("2026-12-26")
    sess["plan_seq"] = 2
    sess = toggle_checked(sess, item_id, True)
    assert item_id in sess["checked_ids"]
    retain_checked_ids_for_plan(sess, plan)
    assert item_id in sess["checked_ids"]
    bump_plan_generation(sess)
    assert sess["checked_ids"] == []


def test_old_plan_mapping_without_cancel_buy_key_has_no_cancel_ids():
    ids = checklist_ids_for_plan(
        {
            "emergency_sells": [],
            "scheduled_sells": [_sched_sell_item()],
            "scheduled_buys": [],
            "trailing_auto_orders": [],
        }
    )
    assert all(not item_id.startswith("cancel_buy:") for item_id in ids)


def test_old_session_json_without_cancel_buy_field_still_loads(tmp_path: Path):
    path = session_path(tmp_path, "2026-12-25")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "date": "2026-12-25",
                "execution_plan": {
                    "emergency_sells": [],
                    "scheduled_sells": [
                        {
                            "ticker": "RCEL",
                            "side": "SELL",
                            "qty": 37,
                            "urgency": "SCHEDULED",
                            "reason_code": "FORCE_LIQ_G2",
                        }
                    ],
                    "scheduled_buys": [],
                    "trailing_auto_orders": [],
                },
                "checked_ids": ["sched_sell:SELL:RCEL:37:FORCE_LIQ_G2:None"],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    loaded = load_session(tmp_path, "2026-12-25")
    plan = loaded.get("execution_plan") or {}
    assert "cancel_buy_reservations" not in plan
    assert loaded["checked_ids"] == ["sched_sell:SELL:RCEL:37:FORCE_LIQ_G2:None"]
    ids = checklist_ids_for_plan(plan)
    assert all(not item_id.startswith("cancel_buy:") for item_id in ids)
    assert "sched_sell:SELL:RCEL:37:FORCE_LIQ_G2:None" in ids


def test_empty_session_has_rejected_market_asof_none():
    sess = empty_session("2026-12-31")
    assert sess["rejected_market_asof"] is None
    assert sess["rejected_tickers"] == []


def test_old_session_json_without_rejected_market_asof_loads_as_none(tmp_path: Path):
    path = session_path(tmp_path, "2026-12-30")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "date": "2026-12-30",
                "rejected_tickers": ["053800.KQ", "AAPL"],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    loaded = load_session(tmp_path, "2026-12-30")
    assert loaded["rejected_tickers"] == ["053800.KQ", "AAPL"]
    assert loaded["rejected_market_asof"] is None
    assert loaded["pre_auto_rp_cash_krw"] is None


def test_rp_sell_checklist_id_precedes_sched_buy_and_survives_retain():
    rp_item = {
        "ticker": "USDRP838",
        "side": "SELL",
        "qty": 0,
        "reason_code": "RP_LIQUIDATE",
        "target_value_krw": 1_200_000.0,
        "market": "US",
    }
    buy_item = {
        "ticker": "AAA",
        "side": "BUY",
        "qty": 3,
        "reason_code": "NEW_ENTRY",
    }
    rp_id = checklist_item_id("rp_sell", rp_item)
    buy_id = checklist_item_id("sched_buy", buy_item)
    plan = {
        "cancel_buy_reservations": [],
        "rp_sells": [rp_item],
        "emergency_sells": [],
        "scheduled_sells": [],
        "scheduled_buys": [buy_item],
        "trailing_auto_orders": [],
    }
    ids = checklist_ids_for_plan(plan)
    assert ids.index(rp_id) < ids.index(buy_id)
    sess = empty_session("2026-12-31")
    sess["plan_seq"] = 3
    sess = toggle_checked(sess, rp_id, True)
    sess = toggle_checked(sess, buy_id, True)
    retain_checked_ids_for_plan(sess, plan)
    assert rp_id in sess["checked_ids"]
    assert buy_id in sess["checked_ids"]
    committed = dict(plan)
    retain_checked_ids_for_plan(sess, committed)
    assert rp_id in sess["checked_ids"]
