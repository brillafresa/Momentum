"""Operator-facing short labels for gate / slot / verify codes."""

from __future__ import annotations

from ui.human_labels import (
    format_gates_us_kr,
    format_slot_status,
    label_gate,
    label_verify_status,
)


def test_gate_labels_short_korean():
    assert label_gate("BRAKE_ZERO") == "매수중단"
    assert label_gate("BRAKE_HALF") == "반감"
    assert label_gate("NORMAL") == "정상"
    assert format_gates_us_kr("BRAKE_ZERO", "BRAKE_ZERO") == "매수중단 / 매수중단"
    assert format_gates_us_kr("NORMAL", "BRAKE_HALF") == "정상 / 반감"


def test_slot_and_verify_labels():
    assert format_slot_status("IN") == "보유"
    assert format_slot_status("OUT", "SELL_TREND") == "청산중·추세청산"
    assert format_slot_status("OUT", "SELL_FORCE") == "청산중·강제청산"
    assert label_verify_status("RESERVED_OK") == "예약OK"
    assert label_verify_status("MISSING") == "미이행"
    assert label_verify_status("CANCELLED_OK") == "취소OK"
