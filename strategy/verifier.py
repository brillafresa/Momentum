"""2nd-upload fulfillment checks against ExecutionPlan."""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence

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


def _auto_by_ticker(parsed: HtsParseResult) -> Dict[str, object]:
    return {a.ticker: a for a in parsed.auto_orders}


def _check_sell(
    intent: OrderIntent,
    pre_qty: float,
    post_qty: Optional[float],
    reservations: Dict[str, List],
    *,
    asof: Optional[str] = None,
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
    sell_res = [r for r in res if r.side == "SELL" and is_open_reservation(r, asof=asof)]
    if sell_res:
        return VerifyItem(ticker, "sell", VerifyStatus.RESERVED_OK.value, "reservation present")
    return VerifyItem(ticker, "sell", VerifyStatus.MISSING.value, "no fill / no reservation")


def _check_buy(
    intent: OrderIntent,
    pre_qty: float,
    post_qty: Optional[float],
    reservations: Dict[str, List],
    *,
    asof: Optional[str] = None,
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
    buy_res = [r for r in res if r.side == "BUY" and is_open_reservation(r, asof=asof)]
    if buy_res:
        return VerifyItem(ticker, "buy", VerifyStatus.RESERVED_OK.value, "reservation present")
    return VerifyItem(ticker, "buy", VerifyStatus.MISSING.value, "no fill / no reservation")


def verify_execution(
    plan: ExecutionPlan,
    *,
    pre_parse: HtsParseResult,
    post_parse: Optional[HtsParseResult] = None,
    asof: Optional[str] = None,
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

    for intent in list(plan.emergency_sells) + list(plan.scheduled_sells):
        result.items.append(
            _check_sell(
                intent,
                pre_qty.get(intent.ticker, 0.0),
                post_shares(intent.ticker),
                reservations,
                asof=asof,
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
