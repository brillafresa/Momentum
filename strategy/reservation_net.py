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


def _price_type_token(row: ReservationOrder) -> str:
    return str(getattr(row, "price_type", "") or "").strip()


def _reservation_matches_intent_price(intent: OrderIntent, row: ReservationOrder) -> bool:
    """Market intents ignore non-empty non-market price types.

    Empty ``price_type`` stays compatible for legacy fixtures. A limit intent
    does not force 시장가.
    """
    if getattr(intent, "limit_price", None) is not None:
        return True
    price_type = _price_type_token(row)
    if not price_type:
        return True
    return price_type == "시장가"


def _compatible_open_qty(
    intent: OrderIntent,
    reservations: Sequence[ReservationOrder],
    *,
    asof: Optional[str] = None,
    market_asof: Optional[Mapping[str, Any]] = None,
) -> Optional[float]:
    """Sum live same-side qty whose price type can cover ``intent``.

    Returns None when no compatible live reservation exists.
    """
    ticker = str(getattr(intent, "ticker", "") or "").strip()
    side = str(getattr(intent, "side", "") or "").strip().upper()
    if not ticker or side not in {"BUY", "SELL"}:
        return None
    total = 0.0
    found = False
    for row in reservations:
        if not is_open_reservation(row, asof=asof, market_asof=market_asof):
            continue
        row_ticker = str(getattr(row, "ticker", "") or "").strip()
        row_side = str(getattr(row, "side", "") or "").strip().upper()
        if row_ticker != ticker or row_side != side:
            continue
        if not _reservation_matches_intent_price(intent, row):
            continue
        found = True
        total += float(getattr(row, "qty", 0.0) or 0.0)
    if not found:
        return None
    return total


def filter_intents_against_reservations(
    intents: Sequence[OrderIntent],
    reservations: Sequence[ReservationOrder],
    *,
    asof: Optional[str] = None,
    market_asof: Optional[Mapping[str, Any]] = None,
) -> Tuple[List[OrderIntent], List[OrderIntent]]:
    """Drop intents already covered by a matching open reservation.

    A live reservation suppresses a market intent only when no live same-side
    row has a non-empty non-market price type, and when ``intent.qty > 0`` the
    live same-side qty sum equals ``intent.qty`` (tolerance ``1e-6``). Empty
    ``price_type`` stays compatible. Wrong type or qty keeps the intent so the
    operator can re-instruct.

    Returns ``(kept, suppressed)``.
    """
    kept: List[OrderIntent] = []
    suppressed: List[OrderIntent] = []
    for intent in intents:
        reserved_qty = _compatible_open_qty(
            intent, reservations, asof=asof, market_asof=market_asof
        )
        intent_qty = float(getattr(intent, "qty", 0) or 0)
        if getattr(intent, "limit_price", None) is not None:
            covered = reserved_qty is not None and (
                intent_qty <= 0 or abs(reserved_qty - intent_qty) < 1e-6
            )
        else:
            live_qty = _live_same_side_qty(
                intent, reservations, asof=asof, market_asof=market_asof
            )
            wrong_type = _live_same_side_has_wrong_price_type(
                intent, reservations, asof=asof, market_asof=market_asof
            )
            qty_ok = intent_qty <= 0 or (
                live_qty is not None and abs(live_qty - intent_qty) < 1e-6
            )
            covered = (
                (not wrong_type)
                and reserved_qty is not None
                and qty_ok
            )
        if covered:
            suppressed.append(intent)
        else:
            kept.append(intent)
    return kept, suppressed


def _live_same_side_rows(
    intent: OrderIntent,
    reservations: Sequence[ReservationOrder],
    *,
    asof: Optional[str] = None,
    market_asof: Optional[Mapping[str, Any]] = None,
) -> List[ReservationOrder]:
    """Open reservations on the same ticker and side as ``intent``."""
    ticker = str(getattr(intent, "ticker", "") or "").strip()
    side = str(getattr(intent, "side", "") or "").strip().upper()
    out: List[ReservationOrder] = []
    if not ticker or side not in {"BUY", "SELL"}:
        return out
    for row in reservations or []:
        if not is_open_reservation(row, asof=asof, market_asof=market_asof):
            continue
        if str(getattr(row, "ticker", "") or "").strip() != ticker:
            continue
        if str(getattr(row, "side", "") or "").strip().upper() != side:
            continue
        out.append(row)
    return out


def _live_same_side_qty(
    intent: OrderIntent,
    reservations: Sequence[ReservationOrder],
    *,
    asof: Optional[str] = None,
    market_asof: Optional[Mapping[str, Any]] = None,
) -> Optional[float]:
    """Sum live same-side qty, or None when no live row exists."""
    rows = _live_same_side_rows(
        intent, reservations, asof=asof, market_asof=market_asof
    )
    if not rows:
        return None
    return float(sum(float(getattr(row, "qty", 0.0) or 0.0) for row in rows))


def _live_same_side_has_wrong_price_type(
    intent: OrderIntent,
    reservations: Sequence[ReservationOrder],
    *,
    asof: Optional[str] = None,
    market_asof: Optional[Mapping[str, Any]] = None,
) -> bool:
    """True when a live same-side row has a non-empty non-market price type."""
    for row in _live_same_side_rows(
        intent, reservations, asof=asof, market_asof=market_asof
    ):
        price_type = _price_type_token(row)
        if price_type and price_type != "시장가":
            return True
    return False


def merge_cancel_reservation_rows(
    primary: Sequence[Mapping[str, Any]],
    extra: Sequence[Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    """Keep first-seen cancel rows, keyed by ticker, side, and reservation id."""
    out: List[Dict[str, Any]] = []
    seen: Set[Tuple[str, str, str, str]] = set()
    for row in list(primary or []) + list(extra or []):
        mapping = dict(row)
        ticker = str(mapping.get("ticker") or "").strip()
        side = str(mapping.get("side") or "").strip().upper()
        rid = str(mapping.get("reservation_id") or "")
        target = str(mapping.get("target_date") or "")
        key = (ticker, side, rid, target)
        if key in seen:
            continue
        seen.add(key)
        out.append(mapping)
    return out


def _reservation_cancel_row(row: ReservationOrder, *, reason: str) -> Dict[str, Any]:
    """Checklist/verify row for a live reservation that must be cancelled."""
    return {
        "ticker": str(getattr(row, "ticker", "") or "").strip(),
        "name": str(getattr(row, "name", "") or "").strip(),
        "market": str(getattr(row, "market", "") or "").strip().upper(),
        "side": str(getattr(row, "side", "") or "").strip().upper(),
        "qty": _reserved_display_qty(row),
        "filled_qty": float(getattr(row, "filled_qty", 0.0) or 0.0),
        "target_date": getattr(row, "target_date", None),
        "reservation_id": str(getattr(row, "reservation_id", "") or ""),
        "status": str(getattr(row, "status", "") or ""),
        "price_type": _price_type_token(row),
        "reason": reason,
        "reason_code": reason,
    }


def find_wrong_same_side_reservations(
    intents: Sequence[OrderIntent],
    reservations: Sequence[ReservationOrder],
    *,
    asof: Optional[str] = None,
    market_asof: Optional[Mapping[str, Any]] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Live same-side reservations that cannot cover a kept market intent.

    Wrong price type or qty keeps the intent. Cancel every live same-side row
    for that ticker and side, except legacy ``price_type == ""``.
    Returns ``(cancel_buys, cancel_sells)``.
    """
    cancel_buys: List[Dict[str, Any]] = []
    cancel_sells: List[Dict[str, Any]] = []
    seen: Set[Tuple[str, str, str]] = set()
    for intent in intents or []:
        if getattr(intent, "limit_price", None) is not None:
            continue
        ticker = str(getattr(intent, "ticker", "") or "").strip()
        side = str(getattr(intent, "side", "") or "").strip().upper()
        if not ticker or side not in {"BUY", "SELL"}:
            continue
        live: List[ReservationOrder] = []
        wrong_type = False
        live_qty = 0.0
        for row in reservations or []:
            if not is_open_reservation(row, asof=asof, market_asof=market_asof):
                continue
            if str(getattr(row, "ticker", "") or "").strip() != ticker:
                continue
            if str(getattr(row, "side", "") or "").strip().upper() != side:
                continue
            live.append(row)
            live_qty += float(getattr(row, "qty", 0.0) or 0.0)
            price_type = _price_type_token(row)
            if price_type and price_type != "시장가":
                wrong_type = True
        if not live:
            continue
        intent_qty = float(getattr(intent, "qty", 0) or 0)
        qty_mismatch = intent_qty > 0 and abs(live_qty - intent_qty) >= 1e-6
        if not wrong_type and not qty_mismatch:
            continue
        reason = "WRONG_PRICE_TYPE" if wrong_type else "QTY_MISMATCH"
        bucket = cancel_buys if side == "BUY" else cancel_sells
        for row in live:
            if _price_type_token(row) == "":
                continue
            rid = str(getattr(row, "reservation_id", "") or "")
            key = (ticker, side, rid or str(getattr(row, "target_date", "") or ""))
            if key in seen:
                continue
            seen.add(key)
            bucket.append(_reservation_cancel_row(row, reason=reason))
    return cancel_buys, cancel_sells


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
