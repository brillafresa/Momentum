"""Short operator-facing labels for cockpit enums / codes."""

from __future__ import annotations

from typing import Any, Optional

_GATE = {
    "NORMAL": "정상",
    "BRAKE_HALF": "반감",
    "BRAKE_ZERO": "매수중단",
    "HALF": "반감",
    "ZERO": "매수중단",
}

_SLOT = {
    "IN": "보유",
    "OUT": "청산중",
}

_OUT_REASON = {
    "SELL_TREND": "추세청산",
    "SELL_FORCE": "강제청산",
}

_VERIFY = {
    "EXECUTED": "체결",
    "RESERVED_OK": "예약OK",
    "AUTO_ORDER_OK": "감시OK",
    "MISSING": "미이행",
    "QTY_MISMATCH": "수량불일치",
    "MISMATCH": "불일치",
    "CANCELLED_OK": "취소OK",
}

_AUTO_ACTION = {
    "REGISTER": "등록",
    "MODIFY": "정정",
    "DELETE": "삭제",
    "UNCHANGED": "유지",
}


def label_gate(code: Any) -> str:
    """``BRAKE_ZERO`` → ``매수중단``."""
    raw = str(code or "").strip()
    if not raw or raw in {"—", "-", "None"}:
        return "—"
    return _GATE.get(raw.upper(), raw)


def format_gates_us_kr(us: Any, kr: Any) -> str:
    """Status-bar / caption pair, e.g. ``매수중단 / 매수중단``."""
    return f"{label_gate(us)} / {label_gate(kr)}"


def label_slot(code: Any) -> str:
    raw = str(code or "").strip()
    if not raw or raw in {"—", "-"}:
        return "—"
    return _SLOT.get(raw.upper(), raw)


def label_out_reason(code: Any) -> str:
    raw = str(code or "").strip()
    if not raw or raw in {"—", "-", "None", "null"}:
        return "—"
    return _OUT_REASON.get(raw.upper(), raw)


def format_slot_status(slot: Any, out_reason: Any = None) -> str:
    """``IN`` / ``OUT+SELL_TREND`` → ``보유`` / ``청산중·추세청산``."""
    base = label_slot(slot)
    if str(slot or "").upper() != "OUT":
        return base
    reason = label_out_reason(out_reason)
    if reason == "—":
        return base
    return f"{base}·{reason}"


def label_verify_status(code: Any) -> str:
    raw = str(code or "").strip()
    if not raw:
        return "—"
    return _VERIFY.get(raw.upper(), raw)


def label_auto_action(code: Any) -> str:
    raw = str(code or "").strip()
    if not raw:
        return "—"
    return _AUTO_ACTION.get(raw.upper(), raw)
