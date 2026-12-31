"""2nd-upload fulfillment checks against ExecutionPlan."""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional

from strategy.hts_parser import auto_rp_cash_krw_from_ignored
from strategy.models import (
    AutoOrderAction,
    ExecutionPlan,
    HtsHolding,
    HtsParseResult,
    OrderIntent,
    Side,
    VerifyItem,
    VerifyResult,
    VerifyStatus,
)
from strategy.reservation_net import is_open_reservation

RP_DROP_TOLERANCE = 0.95


def _holdings_qty(parsed: HtsParseResult) -> Dict[str, float]:
    return {h.ticker: float(h.shares) for h in parsed.holdings}


def holdings_qty_snapshot(parsed: Optional[HtsParseResult]) -> Dict[str, float]:
    """Ticker → morning share count for session persistence."""
    if parsed is None:
        return {}
    return _holdings_qty(parsed)


def _market_for_ticker(ticker: str) -> str:
    text = str(ticker or "")
    if text.endswith(".KS") or text.endswith(".KQ"):
        return "KR"
    return "US"


def parse_from_holdings_qty(shares: Mapping[str, Any]) -> HtsParseResult:
    """Rebuild a qty-only parse so verify can run from a saved morning snapshot."""
    holdings: List[HtsHolding] = []
    for raw_ticker, raw_qty in dict(shares or {}).items():
        ticker = str(raw_ticker or "").strip()
        if not ticker:
            continue
        try:
            qty = float(raw_qty)
        except (TypeError, ValueError):
            continue
        if qty <= 0:
            continue
        market = _market_for_ticker(ticker)
        holdings.append(
            HtsHolding(
                ticker=ticker,
                name=ticker,
                market=market,
                shares=qty,
                avg_price=0.0,
                last_price=0.0,
                cost_basis_krw=0.0,
                eval_amount_krw=0.0,
                pnl_krw=0.0,
                return_pct=0.0,
                row_type="stock_kr" if market == "KR" else "stock_us",
            )
        )
    return HtsParseResult(holdings=holdings)


def resolve_verify_pre_parse(
    preview_parse: Optional[HtsParseResult],
    saved_holdings: Optional[Mapping[str, Any]],
) -> Optional[HtsParseResult]:
    """Morning baseline for 2nd-upload verify.

    Prefer live/rehydrated ``preview_parse``. If that is gone, use committed
    ``pre_holdings``. Never substitute the 2nd-upload parse as the morning book.
    """
    if preview_parse is not None:
        return preview_parse
    if saved_holdings is None:
        return None
    if not isinstance(saved_holdings, Mapping):
        return None
    return parse_from_holdings_qty(saved_holdings)


def _reservations_by_ticker(parsed: HtsParseResult) -> Dict[str, List]:
    out: Dict[str, List] = {}
    for r in parsed.reservations:
        out.setdefault(r.ticker, []).append(r)
    return out


def _token(value: Any) -> str:
    """Strip a parsed HTS label; missing values become empty."""
    return str(value or "").strip()


def _is_unset_above(value: str) -> bool:
    """True when 이상조건 is blank or an explicit unset token."""
    return value in {"", "미설정", "-", "0"}


def _is_unset_trailing(value: str) -> bool:
    """True when 트레일링스탑 is blank or an explicit unset token."""
    return value in {"", "미설정", "-"}


def _check_live_reservations(
    intent: OrderIntent,
    live_rows: List[Any],
    category: str,
) -> VerifyItem:
    """Judge live same-side reservations for qty and, when market, price type.

    Empty ``price_type`` keeps legacy fixtures on ``RESERVED_OK``. A Korean
    (or any) intent that already carries ``limit_price`` is not forced to
    시장가.
    """
    ticker = intent.ticker
    total_qty = sum(float(getattr(row, "qty", 0.0) or 0.0) for row in live_rows)
    if float(intent.qty or 0) > 0 and abs(total_qty - float(intent.qty)) >= 1e-6:
        return VerifyItem(
            ticker,
            category,
            VerifyStatus.QTY_MISMATCH.value,
            f"expected {intent.qty} got reserved {total_qty}",
        )
    if intent.limit_price is None:
        for row in live_rows:
            price_type = _token(getattr(row, "price_type", ""))
            if price_type and price_type != "시장가":
                return VerifyItem(
                    ticker,
                    category,
                    VerifyStatus.MISMATCH.value,
                    f"want 시장가, got {price_type}",
                )
    return VerifyItem(ticker, category, VerifyStatus.RESERVED_OK.value, "reservation present")


def _auto_order_setting_mismatch(existing: Any) -> Optional[str]:
    """Return a mismatch detail when a live trail order is mis-typed or over-set."""
    order_type = _token(getattr(existing, "order_type", ""))
    if order_type and order_type != "시장가":
        return f"want 시장가, got {order_type}"
    above = _token(getattr(existing, "above_condition", ""))
    if above and not _is_unset_above(above):
        return f"unexpected 이상조건={above}"
    trailing = _token(getattr(existing, "trailing_stop", ""))
    if trailing and not _is_unset_trailing(trailing):
        return f"unexpected 트레일링스탑={trailing}"
    return None


def _auto_by_ticker(parsed: HtsParseResult) -> Dict[str, object]:
    return {a.ticker: a for a in parsed.auto_orders}


def _check_sell(
    intent: OrderIntent,
    pre_qty: float,
    post_qty: Optional[float],
    reservations: Dict[str, List],
    *,
    asof: Optional[str] = None,
    market_asof: Optional[Mapping[str, Any]] = None,
) -> VerifyItem:
    ticker = intent.ticker
    if post_qty is None:
        # Remaining qty 0 is a completed liquidation, even when the instruction
        # was only a daily slice. Missing morning qty is not a fill.
        if pre_qty <= 0:
            return VerifyItem(
                ticker, "sell", VerifyStatus.MISSING.value, "position gone unexpected"
            )
        dropped = pre_qty
        if abs(dropped - float(intent.qty or 0)) < 1e-6:
            return VerifyItem(ticker, "sell", VerifyStatus.EXECUTED.value, "fully sold")
        return VerifyItem(
            ticker,
            "sell",
            VerifyStatus.EXECUTED.value,
            f"fully sold (slice {intent.qty}, dropped {dropped})",
        )

    dropped = pre_qty - post_qty
    # Require an actual share decrease. (qty==0 and dropped==0 used to false-pass as
    # EXECUTED "sold 0.0" when 1차/2차 잔고가 동일하고 intent.qty가 0인 경우.)
    if intent.qty > 0 and abs(dropped - float(intent.qty)) < 1e-6 and dropped > 0:
        return VerifyItem(ticker, "sell", VerifyStatus.EXECUTED.value, f"sold {dropped}")
    if float(intent.qty or 0) == 0 and intent.target_value_krw and dropped > 0:
        return VerifyItem(ticker, "sell", VerifyStatus.EXECUTED.value, "value sell progress")
    if dropped > 0 and abs(dropped - float(intent.qty or 0)) >= 1e-6:
        return VerifyItem(
            ticker,
            "sell",
            VerifyStatus.QTY_MISMATCH.value,
            f"expected {intent.qty} got {dropped}",
        )
    # no fill — check live reservation (접수완료/정상 등; 취소·과거 실행일 제외)
    res = reservations.get(ticker) or []
    sell_res = [
        r
        for r in res
        if r.side == "SELL" and is_open_reservation(r, asof=asof, market_asof=market_asof)
    ]
    if sell_res:
        return _check_live_reservations(intent, sell_res, "sell")
    return VerifyItem(ticker, "sell", VerifyStatus.MISSING.value, "no fill / no reservation")


def _check_buy(
    intent: OrderIntent,
    pre_qty: float,
    post_qty: Optional[float],
    reservations: Dict[str, List],
    *,
    asof: Optional[str] = None,
    market_asof: Optional[Mapping[str, Any]] = None,
) -> VerifyItem:
    ticker = intent.ticker
    post = 0.0 if post_qty is None else post_qty
    gained = post - pre_qty
    if abs(gained - intent.qty) < 1e-6:
        return VerifyItem(ticker, "buy", VerifyStatus.EXECUTED.value, f"bought {gained}")
    if gained > 0:
        return VerifyItem(
            ticker,
            "buy",
            VerifyStatus.QTY_MISMATCH.value,
            f"expected {intent.qty} got {gained}",
        )
    res = reservations.get(ticker) or []
    buy_res = [
        r
        for r in res
        if r.side == "BUY" and is_open_reservation(r, asof=asof, market_asof=market_asof)
    ]
    if buy_res:
        return _check_live_reservations(intent, buy_res, "buy")
    return VerifyItem(ticker, "buy", VerifyStatus.MISSING.value, "no fill / no reservation")


def _cancel_row_value(row: Any, key: str, default: Any = None) -> Any:
    """Read a cancel-buy plan row that may be a dict or a simple object."""
    if isinstance(row, Mapping):
        return row.get(key, default)
    return getattr(row, key, default)


def _is_buy_side(side: Any) -> bool:
    """True when the reservation side is a buy (BUY / 매수)."""
    text = str(side or "").strip()
    return text.upper() == "BUY" or "매수" in text


def _is_sell_side(side: Any) -> bool:
    """True when the reservation side is a sell (SELL / 매도)."""
    text = str(side or "").strip()
    return text.upper() == "SELL" or "매도" in text


def _reservation_market_of(row: Any) -> str:
    """Market of a parsed reservation: explicit market, else ticker suffix."""
    market = str(getattr(row, "market", "") or "").strip().upper()
    if market in {"KR", "US"}:
        return market
    return _market_for_ticker(str(getattr(row, "ticker", "") or ""))


def _loaded_reservation_markets(post_parse: HtsParseResult) -> List[str]:
    """Markets whose 0632/9453 file was uploaded on the 2nd pass.

    ``parse_hts_bundle`` and constructors that pass ``loaded_reservation_markets``
    are followed strictly. An empty list on a hand-built parse (legacy tests)
    infers a market when ``reservations`` already has a row for that market.
    """
    explicit = [
        str(m).strip().upper()
        for m in (getattr(post_parse, "loaded_reservation_markets", None) or [])
        if str(m).strip()
    ]
    if explicit:
        return explicit
    inferred: List[str] = []
    seen = set()
    for row in post_parse.reservations or []:
        market = _reservation_market_of(row)
        if market not in seen:
            seen.add(market)
            inferred.append(market)
    return inferred


def _missing_reservation_upload_detail(market: str) -> str:
    """Detail text when the 2nd-upload reservation CSV for ``market`` is absent."""
    return "no 0632 upload" if market == "KR" else "no 9453 upload"


def _buy_rows_for_ticker(post_parse: HtsParseResult, ticker: str) -> List[Any]:
    """Post-parse BUY reservations for ``ticker``."""
    return [
        row
        for row in (post_parse.reservations or [])
        if str(getattr(row, "ticker", "") or "") == ticker and _is_buy_side(getattr(row, "side", ""))
    ]


def _sell_rows_for_ticker(post_parse: HtsParseResult, ticker: str) -> List[Any]:
    """Post-parse SELL reservations for ``ticker``."""
    return [
        row
        for row in (post_parse.reservations or [])
        if str(getattr(row, "ticker", "") or "") == ticker and _is_sell_side(getattr(row, "side", ""))
    ]


def _cancel_reason(row: Any) -> str:
    """WRONG_PRICE_TYPE / QTY_MISMATCH, else empty for classic cancel-buy conflicts."""
    reason = str(
        _cancel_row_value(row, "reason", "")
        or _cancel_row_value(row, "reason_code", "")
        or ""
    ).strip()
    return reason


def _plan_side_intent(plan: ExecutionPlan, ticker: str, side: str) -> Optional[OrderIntent]:
    """First plan intent for ``ticker`` on ``side``."""
    want = str(side or "").strip().upper()
    if want == "BUY":
        blocks = list(plan.scheduled_buys)
    else:
        blocks = list(plan.emergency_sells) + list(plan.scheduled_sells)
    for intent in blocks:
        if str(intent.ticker or "") == ticker and str(intent.side or "").upper() == want:
            return intent
    return None


def _matched_cancel_buy_row(buy_rows: List[Any], reservation_id: str) -> Optional[Any]:
    """Prefer the plan's reservation_id when it is non-empty."""
    rid = str(reservation_id or "").strip()
    if not rid:
        return None
    for row in buy_rows:
        if str(getattr(row, "reservation_id", "") or "").strip() == rid:
            return row
    return None


def _row_filled_or_complete(row: Any) -> bool:
    """True when a reservation row shows a fill or 체결완료."""
    filled = float(getattr(row, "filled_qty", 0.0) or 0.0)
    status = str(getattr(row, "status", "") or "")
    return filled > 0 or "체결완료" in status


def _check_cancel_buy(
    row: Any,
    *,
    pre_qty: float,
    post_qty: Optional[float],
    post_parse: Optional[HtsParseResult],
    asof: Optional[str] = None,
    market_asof: Optional[Mapping[str, Any]] = None,
) -> VerifyItem:
    """Verify that a live BUY reservation was cancelled on the 2nd upload.

    Missing 0632/9453 is MISSING (no false pass). Still-open or filled is
    MISMATCH. A cancelled or removed reservation on an uploaded file is
    CANCELLED_OK.
    """
    ticker = str(_cancel_row_value(row, "ticker", "") or "")
    market = str(_cancel_row_value(row, "market", "") or "").strip().upper()
    if market not in {"KR", "US"}:
        market = _market_for_ticker(ticker)
    if post_parse is None:
        return VerifyItem(ticker, "cancel_buy", VerifyStatus.MISSING.value, "no post parse")
    loaded = _loaded_reservation_markets(post_parse)
    if market not in loaded:
        return VerifyItem(
            ticker,
            "cancel_buy",
            VerifyStatus.MISSING.value,
            _missing_reservation_upload_detail(market),
        )

    reservation_id = str(_cancel_row_value(row, "reservation_id", "") or "").strip()
    buy_rows = _buy_rows_for_ticker(post_parse, ticker)
    matched = _matched_cancel_buy_row(buy_rows, reservation_id)
    if reservation_id:
        inspect = [matched] if matched is not None else []
    else:
        inspect = buy_rows

    for item in inspect:
        if item is not None and is_open_reservation(
            item, asof=asof, market_asof=market_asof
        ):
            return VerifyItem(
                ticker,
                "cancel_buy",
                VerifyStatus.MISMATCH.value,
                "buy reservation still open",
            )

    filled_rows = [matched] if matched is not None else ([] if reservation_id else buy_rows)
    if any(_row_filled_or_complete(item) for item in filled_rows if item is not None):
        return VerifyItem(
            ticker, "cancel_buy", VerifyStatus.MISMATCH.value, "buy reservation filled"
        )

    post = 0.0 if post_qty is None else float(post_qty)
    if post > float(pre_qty) + 1e-6:
        return VerifyItem(
            ticker, "cancel_buy", VerifyStatus.MISMATCH.value, "buy reservation filled"
        )

    return VerifyItem(
        ticker,
        "cancel_buy",
        VerifyStatus.CANCELLED_OK.value,
        "buy reservation cancelled",
    )


def _check_wrong_reservation_cancel(
    row: Any,
    *,
    side: str,
    category: str,
    intent: Optional[OrderIntent],
    pre_qty: float,
    post_qty: Optional[float],
    post_parse: Optional[HtsParseResult],
    asof: Optional[str] = None,
    market_asof: Optional[Mapping[str, Any]] = None,
) -> VerifyItem:
    """Cancel is done when no remaining live row differs from the market intent.

    A replacement 시장가 reservation with matching qty must not fail this check.
    Buy/sell re-instruct is judged separately.
    """
    ticker = str(_cancel_row_value(row, "ticker", "") or "")
    market = str(_cancel_row_value(row, "market", "") or "").strip().upper()
    if market not in {"KR", "US"}:
        market = _market_for_ticker(ticker)
    if post_parse is None:
        return VerifyItem(ticker, category, VerifyStatus.MISSING.value, "no post parse")
    loaded = _loaded_reservation_markets(post_parse)
    if market not in loaded:
        return VerifyItem(
            ticker,
            category,
            VerifyStatus.MISSING.value,
            _missing_reservation_upload_detail(market),
        )

    side_u = str(side or "").strip().upper()
    rows = (
        _buy_rows_for_ticker(post_parse, ticker)
        if side_u == "BUY"
        else _sell_rows_for_ticker(post_parse, ticker)
    )
    live = [
        item
        for item in rows
        if is_open_reservation(item, asof=asof, market_asof=market_asof)
    ]
    for item in live:
        price_type = _token(getattr(item, "price_type", ""))
        if price_type and price_type != "시장가":
            return VerifyItem(
                ticker,
                category,
                VerifyStatus.MISMATCH.value,
                f"wrong price_type still open: {price_type}",
            )
    live_qty = sum(float(getattr(item, "qty", 0.0) or 0.0) for item in live)
    if intent is not None and float(intent.qty or 0) > 0 and live_qty > 0:
        if abs(live_qty - float(intent.qty)) >= 1e-6:
            return VerifyItem(
                ticker,
                category,
                VerifyStatus.MISMATCH.value,
                f"mismatched qty still open: {live_qty}",
            )

    reservation_id = str(_cancel_row_value(row, "reservation_id", "") or "").strip()
    matched = _matched_cancel_buy_row(rows, reservation_id)
    filled_rows = [matched] if matched is not None else []
    if any(_row_filled_or_complete(item) for item in filled_rows if item is not None):
        return VerifyItem(
            ticker, category, VerifyStatus.MISMATCH.value, "reservation filled"
        )

    post = 0.0 if post_qty is None else float(post_qty)
    if side_u == "BUY" and post > float(pre_qty) + 1e-6:
        return VerifyItem(
            ticker, category, VerifyStatus.MISMATCH.value, "buy reservation filled"
        )
    if side_u == "SELL" and post + 1e-6 < float(pre_qty):
        return VerifyItem(
            ticker, category, VerifyStatus.MISMATCH.value, "sell reservation filled"
        )

    detail = (
        "buy reservation cancelled" if side_u == "BUY" else "sell reservation cancelled"
    )
    return VerifyItem(ticker, category, VerifyStatus.CANCELLED_OK.value, detail)


def parse_auto_rp_cash_krw(parsed: Optional[HtsParseResult]) -> float:
    """Auto RP KRW from a parse: ``auto_rp_cash_krw``, else ignored 0621 rows."""
    if parsed is None:
        return 0.0
    direct = float(getattr(parsed, "auto_rp_cash_krw", 0.0) or 0.0)
    if direct > 0:
        return direct
    ignored = auto_rp_cash_krw_from_ignored(
        getattr(parsed, "ignored_holdings", None) or []
    )
    if ignored > 0:
        return float(ignored)
    return direct


def resolve_pre_auto_rp_cash_krw(
    pre_parse: Optional[HtsParseResult],
    fallback: Optional[float] = None,
) -> float:
    """Morning auto RP for 2nd-upload verify.

    Prefer the live/rehydrated parse. A qty-only ``pre_holdings`` rebuild has
    no RP rows, so the committed ``pre_auto_rp_cash_krw`` snapshot is the fallback.
    """
    parsed_val = parse_auto_rp_cash_krw(pre_parse)
    if parsed_val > 0:
        return parsed_val
    if fallback is None:
        return parsed_val
    try:
        return float(fallback)
    except (TypeError, ValueError):
        return parsed_val


def _check_rp_sell(
    intent: OrderIntent,
    *,
    pre_rp_krw: float,
    post_parse: Optional[HtsParseResult],
) -> VerifyItem:
    """Verify overnight auto RP dropped by the planned KRW sell amount."""
    ticker = str(intent.ticker or "")
    sell_krw = float(intent.target_value_krw or 0.0)
    if post_parse is None:
        return VerifyItem(ticker, "rp_sell", VerifyStatus.MISSING.value, "no post parse")
    post_rp_krw = parse_auto_rp_cash_krw(post_parse)
    dropped_krw = float(pre_rp_krw) - float(post_rp_krw)
    if dropped_krw >= sell_krw * RP_DROP_TOLERANCE or post_rp_krw <= 0:
        return VerifyItem(
            ticker,
            "rp_sell",
            VerifyStatus.EXECUTED.value,
            f"RP dropped {dropped_krw:,.0f} KRW",
        )
    if dropped_krw > 0:
        return VerifyItem(
            ticker,
            "rp_sell",
            VerifyStatus.QTY_MISMATCH.value,
            f"expected ~{sell_krw:,.0f} KRW, dropped {dropped_krw:,.0f} KRW",
        )
    return VerifyItem(
        ticker,
        "rp_sell",
        VerifyStatus.MISSING.value,
        "RP balance unchanged",
    )


def verify_execution(
    plan: ExecutionPlan,
    *,
    pre_parse: HtsParseResult,
    post_parse: Optional[HtsParseResult] = None,
    asof: Optional[str] = None,
    market_asof: Optional[Mapping[str, Any]] = None,
    pre_auto_rp_cash_krw: Optional[float] = None,
) -> VerifyResult:
    """Compare plan vs optional 2nd-pass parse (0621 required in post for fills)."""
    result = VerifyResult()
    pre_qty = _holdings_qty(pre_parse)
    post_qty = _holdings_qty(post_parse) if post_parse is not None else None
    reservations = _reservations_by_ticker(post_parse) if post_parse is not None else {}
    post_auto = _auto_by_ticker(post_parse) if post_parse is not None else {}

    def post_shares(ticker: str) -> Optional[float]:
        if post_qty is None:
            return None
        return post_qty.get(ticker)

    for cancel_row in list(getattr(plan, "cancel_buy_reservations", None) or []):
        ticker = str(_cancel_row_value(cancel_row, "ticker", "") or "")
        reason = _cancel_reason(cancel_row)
        if reason in {"WRONG_PRICE_TYPE", "QTY_MISMATCH"}:
            result.items.append(
                _check_wrong_reservation_cancel(
                    cancel_row,
                    side="BUY",
                    category="cancel_buy",
                    intent=_plan_side_intent(plan, ticker, "BUY"),
                    pre_qty=pre_qty.get(ticker, 0.0),
                    post_qty=post_shares(ticker),
                    post_parse=post_parse,
                    asof=asof,
                    market_asof=market_asof,
                )
            )
        else:
            result.items.append(
                _check_cancel_buy(
                    cancel_row,
                    pre_qty=pre_qty.get(ticker, 0.0),
                    post_qty=post_shares(ticker),
                    post_parse=post_parse,
                    asof=asof,
                    market_asof=market_asof,
                )
            )

    for cancel_row in list(getattr(plan, "cancel_sell_reservations", None) or []):
        ticker = str(_cancel_row_value(cancel_row, "ticker", "") or "")
        result.items.append(
            _check_wrong_reservation_cancel(
                cancel_row,
                side="SELL",
                category="cancel_sell",
                intent=_plan_side_intent(plan, ticker, "SELL"),
                pre_qty=pre_qty.get(ticker, 0.0),
                post_qty=post_shares(ticker),
                post_parse=post_parse,
                asof=asof,
                market_asof=market_asof,
            )
        )

    pre_rp_krw = resolve_pre_auto_rp_cash_krw(pre_parse, pre_auto_rp_cash_krw)
    for intent in list(getattr(plan, "rp_sells", None) or []):
        result.items.append(
            _check_rp_sell(intent, pre_rp_krw=pre_rp_krw, post_parse=post_parse)
        )

    for intent in list(plan.emergency_sells) + list(plan.scheduled_sells):
        result.items.append(
            _check_sell(
                intent,
                pre_qty.get(intent.ticker, 0.0),
                post_shares(intent.ticker),
                reservations,
                asof=asof,
                market_asof=market_asof,
            )
        )

    for intent in plan.scheduled_buys:
        result.items.append(
            _check_buy(
                intent,
                pre_qty.get(intent.ticker, 0.0),
                post_shares(intent.ticker),
                reservations,
                asof=asof,
                market_asof=market_asof,
            )
        )

    for diff in plan.trailing_auto_orders:
        if post_parse is None:
            result.items.append(
                VerifyItem(diff.ticker, "auto", VerifyStatus.MISSING.value, "no post parse")
            )
            continue
        existing = post_auto.get(diff.ticker)
        if diff.action == AutoOrderAction.DELETE.value:
            if existing is None:
                result.items.append(
                    VerifyItem(diff.ticker, "auto", VerifyStatus.AUTO_ORDER_OK.value, "deleted")
                )
            else:
                result.items.append(
                    VerifyItem(diff.ticker, "auto", VerifyStatus.MISMATCH.value, "still present")
                )
            continue
        if existing is None:
            result.items.append(
                VerifyItem(diff.ticker, "auto", VerifyStatus.MISSING.value, "auto not registered")
            )
            continue
        setting_mismatch = _auto_order_setting_mismatch(existing)
        if setting_mismatch:
            result.items.append(
                VerifyItem(
                    diff.ticker,
                    "auto",
                    VerifyStatus.MISMATCH.value,
                    setting_mismatch,
                )
            )
            continue
        trig_ok = (
            existing.trigger_price is not None
            and abs(float(existing.trigger_price) - float(diff.target_trigger)) < 1e-6
        )
        qty_ok = (not existing.qty_is_pct) and existing.qty is not None and int(existing.qty) == int(
            diff.target_qty
        )
        if trig_ok and qty_ok:
            result.items.append(
                VerifyItem(diff.ticker, "auto", VerifyStatus.AUTO_ORDER_OK.value, diff.action)
            )
        else:
            result.items.append(
                VerifyItem(
                    diff.ticker,
                    "auto",
                    VerifyStatus.MISMATCH.value,
                    f"want trig={diff.target_trigger} qty={diff.target_qty}",
                )
            )

    return result
