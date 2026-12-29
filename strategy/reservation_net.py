"""Net execution intents against open HTS reservations (0632/9453).

Morning plans must not re-instruct sells/buys that already have a live reservation,
otherwise unfilled overnight orders stack with the next business day's slice.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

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


def _reservation_market(row: ReservationOrder) -> str:
    """Normalize the row market to KR or US, inferring from the ticker suffix."""
    market = str(getattr(row, "market", "") or "").strip().upper()
    if market in {"KR", "US"}:
        return market
    ticker = str(getattr(row, "ticker", "") or "").strip().upper()
    if ticker.endswith(".KS") or ticker.endswith(".KQ"):
        return "KR"
    return "US"


def is_open_reservation(
    row: ReservationOrder,
    *,
    asof: Optional[str] = None,
    market_asof: Optional[Mapping[str, Any]] = None,
) -> bool:
    """True when the row should suppress a matching new intent / count as reserved.

    ``asof`` (YYYY-MM-DD): reservations whose execution ``target_date`` is strictly
    before asof are treated as past / stale and do not stay open.
    ``market_asof`` (``KR``/``US`` closed session dates): after that market's
    close, a reservation whose ``target_date`` is on or before the closed day
    is expired. ``market_asof=None`` keeps the calendar-only contract.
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
    target = _date_prefix(getattr(row, "target_date", None))
    if asof:
        asof_day = _date_prefix(asof)
        if asof_day and target and target < asof_day:
            return False
    if market_asof:
        market = _reservation_market(row)
        closed_day = _date_prefix(market_asof.get(market))
        if closed_day and target and target <= closed_day:
            return False
    if status and status not in _OPEN_STATUS_EXACT:
        # Unknown non-closed label: still conservative — keep as open.
        pass
    return True


def open_reservation_keys(
    reservations: Sequence[ReservationOrder],
    *,
    asof: Optional[str] = None,
    market_asof: Optional[Mapping[str, Any]] = None,
) -> Set[Tuple[str, str]]:
    """Return ``{(ticker, SIDE)}`` for open reservations."""
    out: Set[Tuple[str, str]] = set()
    for row in reservations:
        if not is_open_reservation(row, asof=asof, market_asof=market_asof):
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
    market_asof: Optional[Mapping[str, Any]] = None,
) -> Tuple[List[OrderIntent], List[OrderIntent]]:
    """Drop intents already covered by an open reservation of the same side.

    Returns ``(kept, suppressed)``.
    """
    covered = open_reservation_keys(reservations, asof=asof, market_asof=market_asof)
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


def _intent_attr(intent: Any, key: str, default: Any = None) -> Any:
    if isinstance(intent, Mapping):
        return intent.get(key, default)
    return getattr(intent, key, default)


def _reserved_display_qty(row: ReservationOrder) -> float:
    """Residual reserved size when HTS sizes exist; otherwise the raw qty."""
    qty = float(getattr(row, "qty", 0.0) or 0.0)
    filled = float(getattr(row, "filled_qty", 0.0) or 0.0)
    if qty > 0:
        return max(0.0, qty - filled)
    return qty


def find_conflicting_buy_reservations(
    intents: Sequence[Any],
    reservations: Sequence[ReservationOrder],
    *,
    asof: Optional[str] = None,
    market_asof: Optional[Mapping[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Match SELL intents to live BUY reservations on the same ticker.

    Cancelled, filled, error, calendar-stale, or market-closed BUY rows do not match.
    Same-side netting is unchanged; this helper only reports opposite-side conflicts.
    """
    sell_by_ticker: Dict[str, Any] = {}
    for intent in intents or []:
        side = str(_intent_attr(intent, "side", "") or "").strip().upper()
        if side != "SELL":
            continue
        ticker = str(_intent_attr(intent, "ticker", "") or "").strip()
        if ticker and ticker not in sell_by_ticker:
            sell_by_ticker[ticker] = intent
    if not sell_by_ticker:
        return []

    out: List[Dict[str, Any]] = []
    seen: Set[Tuple[str, str, str]] = set()
    for row in reservations or []:
        if not is_open_reservation(row, asof=asof, market_asof=market_asof):
            continue
        side = str(getattr(row, "side", "") or "").strip().upper()
        if side != "BUY":
            continue
        ticker = str(getattr(row, "ticker", "") or "").strip()
        if ticker not in sell_by_ticker:
            continue
        reservation_id = str(getattr(row, "reservation_id", "") or "")
        target_date = getattr(row, "target_date", None)
        key = (ticker, reservation_id, str(target_date or ""))
        if key in seen:
            continue
        seen.add(key)
        intent = sell_by_ticker[ticker]
        market = str(
            getattr(row, "market", "") or _intent_attr(intent, "market", "") or ""
        ).strip().upper()
        out.append(
            {
                "ticker": ticker,
                "name": str(getattr(row, "name", "") or "").strip(),
                "market": market,
                "side": "BUY",
                "qty": _reserved_display_qty(row),
                "filled_qty": float(getattr(row, "filled_qty", 0.0) or 0.0),
                "target_date": target_date,
                "reservation_id": reservation_id,
                "status": str(getattr(row, "status", "") or ""),
                "sell_reason_code": str(
                    _intent_attr(intent, "reason_code", "") or ""
                ),
                "sell_qty": int(_intent_attr(intent, "qty", 0) or 0),
            }
        )
    return out
