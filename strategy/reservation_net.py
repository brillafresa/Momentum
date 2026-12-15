"""Net execution intents against open HTS reservations (0632/9453).

Morning plans must not re-instruct sells/buys that already have a live reservation,
otherwise unfilled overnight orders stack with the next business day's slice.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Set, Tuple

from strategy.models import OrderIntent, ReservationOrder

# Closed / dead statuses. Do NOT use bare "완료" — Kairos uses "접수완료" for live orders.
_CLOSED_STATUS_TOKENS = ("취소", "오류", "거부", "폐기", "만료", "체결완료", "처리완료")
_OPEN_STATUS_EXACT = {
    "정상",
    "접수",
    "접수완료",
    "미체결",
    "대기",
}


def _date_prefix(raw: object) -> Optional[str]:
    text = str(raw or "").strip()
    if len(text) >= 10 and text[4] in "-/.":
        return text[:10].replace("/", "-").replace(".", "-")
    return text or None


def is_open_reservation(
    row: ReservationOrder,
    *,
    asof: Optional[str] = None,
) -> bool:
    """True when the row should suppress a matching new intent / count as reserved.

    ``asof`` (YYYY-MM-DD): reservations whose execution ``target_date`` is strictly
    before asof are treated as past / stale and do not stay open.
    """
    if bool(getattr(row, "is_error", False)):
        return False
    status = str(getattr(row, "status", "") or "").strip()
    if any(tok in status for tok in _CLOSED_STATUS_TOKENS):
        return False
    qty = float(getattr(row, "qty", 0.0) or 0.0)
    filled = float(getattr(row, "filled_qty", 0.0) or 0.0)
    # Prefer residual qty when HTS provides sizes; if qty is missing/0 but status is
    # still live (e.g. 정상 / 접수완료), treat as open so we never double-book.
    if qty > 0 and (qty - filled) <= 1e-9:
        return False
    if asof:
        asof_day = _date_prefix(asof)
        target = _date_prefix(getattr(row, "target_date", None))
        if asof_day and target and target < asof_day:
            return False
    if status and status not in _OPEN_STATUS_EXACT:
        # Unknown non-closed label: still conservative — keep as open.
        pass
    return True


def open_reservation_keys(
    reservations: Sequence[ReservationOrder],
    *,
    asof: Optional[str] = None,
) -> Set[Tuple[str, str]]:
    """Return ``{(ticker, SIDE)}`` for open reservations."""
    out: Set[Tuple[str, str]] = set()
    for row in reservations:
        if not is_open_reservation(row, asof=asof):
            continue
        ticker = str(getattr(row, "ticker", "") or "").strip()
        side = str(getattr(row, "side", "") or "").strip().upper()
        if not ticker or side not in {"BUY", "SELL"}:
            continue
        out.add((ticker, side))
    return out


def filter_intents_against_reservations(
    intents: Sequence[OrderIntent],
    reservations: Sequence[ReservationOrder],
    *,
    asof: Optional[str] = None,
) -> Tuple[List[OrderIntent], List[OrderIntent]]:
    """Drop intents already covered by an open reservation of the same side.

    Returns ``(kept, suppressed)``.
    """
    covered = open_reservation_keys(reservations, asof=asof)
    if not covered:
        return list(intents), []
    kept: List[OrderIntent] = []
    suppressed: List[OrderIntent] = []
    for intent in intents:
        key = (str(intent.ticker), str(intent.side).upper())
        if key in covered:
            suppressed.append(intent)
        else:
            kept.append(intent)
    return kept, suppressed
