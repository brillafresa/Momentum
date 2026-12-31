"""Build ExecutionPlan: emergency/scheduled sells & buys + trailing auto-order diffs."""

from __future__ import annotations

import math
from typing import Any, Iterable, List, Mapping, Optional, Sequence, Tuple

from strategy.hts_parser import auto_rp_cash_krw_from_ignored, normalize_number
from strategy.models import (
    AutoOrderAction,
    AutoWatchOrder,
    ExecutionPlan,
    OrderIntent,
    OrderUrgency,
    PortfolioState,
    ReasonCode,
    ReservationOrder,
    Side,
    TrailingAutoDiff,
)
from strategy.reservation_net import (
    filter_intents_against_reservations,
    find_wrong_same_side_reservations,
    find_conflicting_buy_reservations,
    merge_cancel_reservation_rows,
    is_open_reservation,
)
from strategy.rules import ChampionRules

RP_BUY_BUFFER_PCT = 0.10
DEFAULT_AUTO_RP_CODE = "USDRP838"


def round_krx_tick(price: float) -> float:
    """Round to KRX tick size (seven bands)."""
    p = float(price)
    if p < 1000:
        tick = 1
    elif p < 5000:
        tick = 5
    elif p < 10000:
        tick = 10
    elif p < 50000:
        tick = 50
    elif p < 100000:
        tick = 100
    elif p < 500000:
        tick = 500
    else:
        tick = 1000
    return math.floor(p / tick + 1e-12) * tick


def round_us_tick(price: float) -> float:
    """US equity tick: 0.01 (floor to cent; pre-round kills 500*0.93 binary noise)."""
    return math.floor(round(float(price), 10) * 100.0 + 1e-12) / 100.0


def round_tick(price: float, market: str) -> float:
    if str(market).upper() == "KR":
        return round_krx_tick(price)
    return round_us_tick(price)


def _trailing_qty(shares: int, frac: float) -> int:
    if shares <= 0:
        return 0
    return min(shares, max(1, int(math.ceil(shares * float(frac)))))


def build_execution_plan(
    intents: Sequence[OrderIntent],
    state: PortfolioState,
    existing_auto_orders: Sequence[AutoWatchOrder],
    rules: Optional[ChampionRules] = None,
    *,
    open_reservations: Optional[Sequence[ReservationOrder]] = None,
    asof: Optional[str] = None,
    market_asof: Optional[Mapping[str, Any]] = None,
    available_cash_krw: Optional[float] = None,
    auto_rp_cash_krw: Optional[float] = None,
    ignored_holdings: Optional[Sequence[Mapping[str, Any]]] = None,
    fx_rate: Optional[float] = None,
    snapshot: Any = None,
    holdings: Optional[Sequence[Any]] = None,
) -> ExecutionPlan:
    """Split intents into 4 blocks and diff trailing auto-orders vs 8570/9380.

    When ``open_reservations`` (0632/9453) is provided, intents already covered by a
    live reservation of the same side are omitted so overnight unfilled orders are
    not double-booked the next morning. Past ``target_date`` rows (before ``asof``)
    and rows whose market session has already closed (``market_asof``) do not
    suppress intents.

    Kept SELL orders that still have a live BUY reservation on the same ticker are
    listed on ``cancel_buy_reservations`` so the operator can cancel the buy first.
    The SELL instruction itself is unchanged.

    Market intents kept because a live same-side reservation has the wrong
    price type or qty also list every live same-side row, except legacy
    ``price_type == ""``, on ``cancel_buy_reservations`` or
    ``cancel_sell_reservations``.

    When ``available_cash_krw`` is provided, overnight auto foreign RP is sold
    first if pure 0655 cash cannot cover planned plus still-open buy reservations
    after a 10% market-order buffer. ``available_cash_krw`` already includes
    ``auto_rp_cash_krw`` (0655 D+2 + auto RP), so pure cash is the difference.
    """
    rules = rules or ChampionRules()
    plan = ExecutionPlan()
    kept, _suppressed = filter_intents_against_reservations(
        intents, open_reservations or [], asof=asof, market_asof=market_asof
    )
    for it in kept:
        if it.side == Side.SELL.value and it.urgency == OrderUrgency.EMERGENCY.value:
            if it.note == "trailing_stop" or "trailing" in (it.reason_code or "").lower():
                # Trailing stop sell is emergency but auto-order path also planned separately
                plan.emergency_sells.append(it)
            else:
                plan.emergency_sells.append(it)
        elif it.side == Side.SELL.value:
            plan.scheduled_sells.append(it)
        elif it.side == Side.BUY.value:
            plan.scheduled_buys.append(it)

    kept_sells = list(plan.emergency_sells) + list(plan.scheduled_sells)
    conflict_buys = find_conflicting_buy_reservations(
        kept_sells, open_reservations or [], asof=asof, market_asof=market_asof
    )
    wrong_buys, wrong_sells = find_wrong_same_side_reservations(
        kept, open_reservations or [], asof=asof, market_asof=market_asof
    )
    plan.cancel_buy_reservations = merge_cancel_reservation_rows(
        conflict_buys, wrong_buys
    )
    plan.cancel_sell_reservations = list(wrong_sells)

    # Trailing auto-orders: armed names only
    existing_by_ticker = {
        a.ticker: a
        for a in existing_auto_orders
        if a.status == "감시중" and a.side in {"SELL", "매도"}
    }
    armed_tickers = {
        t
        for t, p in state.positions.items()
        if p.trailing_armed and p.shares > 0
    }

    # DELETE: existing auto but no longer armed
    for ticker, existing in existing_by_ticker.items():
        if ticker not in armed_tickers:
            plan.trailing_auto_orders.append(
                TrailingAutoDiff(
                    ticker=ticker,
                    action=AutoOrderAction.DELETE.value,
                    market=existing.market,
                    target_trigger=float(existing.trigger_price or 0.0),
                    target_qty=int(existing.qty or 0) if not existing.qty_is_pct else 0,
                    existing_trigger=existing.trigger_price,
                    existing_qty=existing.qty,
                    existing_qty_is_pct=existing.qty_is_pct,
                    reg_no=existing.reg_no,
                )
            )

    drop = float(rules.trail_drop_pct)
    frac = float(rules.trail_sell_fraction)
    for ticker in sorted(armed_tickers):
        pos = state.positions[ticker]
        market = pos.market or ("KR" if ticker.endswith((".KS", ".KQ")) else "US")
        trigger = round_tick(float(pos.highest_3d_median) * (1.0 - drop), market)
        qty = _trailing_qty(int(pos.shares), frac)
        existing = existing_by_ticker.get(ticker)
        if existing is None:
            plan.trailing_auto_orders.append(
                TrailingAutoDiff(
                    ticker=ticker,
                    action=AutoOrderAction.REGISTER.value,
                    market=market,
                    target_trigger=trigger,
                    target_qty=qty,
                )
            )
            continue
        # Compare trigger + qty (pct existing always MODIFY if absolute target differs)
        same_trigger = (
            existing.trigger_price is not None
            and abs(float(existing.trigger_price) - trigger) < 1e-6
        )
        if existing.qty_is_pct:
            same_qty = False
        else:
            same_qty = existing.qty is not None and int(existing.qty) == qty
        if same_trigger and same_qty:
            continue  # omit UNCHANGED
        plan.trailing_auto_orders.append(
            TrailingAutoDiff(
                ticker=ticker,
                action=AutoOrderAction.MODIFY.value,
                market=market,
                target_trigger=trigger,
                target_qty=qty,
                existing_trigger=existing.trigger_price,
                existing_qty=existing.qty,
                existing_qty_is_pct=existing.qty_is_pct,
                reg_no=existing.reg_no,
            )
        )

    if available_cash_krw is not None:
        plan.rp_sells = build_rp_sells(
            plan,
            available_cash_krw=available_cash_krw,
            auto_rp_cash_krw=auto_rp_cash_krw,
            ignored_holdings=ignored_holdings,
            open_reservations=open_reservations,
            asof=asof,
            market_asof=market_asof,
            fx_rate=fx_rate,
            snapshot=snapshot,
            holdings=holdings,
        )

    return plan


def _finite_float(value: Any) -> Optional[float]:
    """Return a finite float, else None."""
    parsed = normalize_number(value)
    if parsed is None or parsed != parsed:
        return None
    return float(parsed)


def _positive_fx(value: Any) -> Optional[float]:
    """Return a strictly positive FX rate, else None."""
    parsed = _finite_float(value)
    if parsed is None or parsed <= 0:
        return None
    return parsed


def resolve_usdkrw(
    *,
    fx_rate: Optional[float] = None,
    holdings: Optional[Sequence[Any]] = None,
    snapshot: Any = None,
) -> Optional[float]:
    """USDKRW from an explicit rate, 0621 implied FX, then snapshot ``FX_to_KRW``."""
    explicit = _positive_fx(fx_rate)
    if explicit is not None:
        return explicit
    implied: List[float] = []
    for holding in holdings or []:
        market = str(getattr(holding, "market", "") or "").strip().upper()
        if market != "US":
            continue
        rate = _positive_fx(getattr(holding, "implied_fx", None))
        if rate is not None:
            implied.append(rate)
    if implied:
        implied.sort()
        return implied[len(implied) // 2]
    if snapshot is None:
        return None
    try:
        empty = bool(getattr(snapshot, "empty", False))
    except Exception:
        empty = False
    if empty:
        return None
    if hasattr(snapshot, "itertuples"):
        try:
            series = snapshot["FX_to_KRW"] if "FX_to_KRW" in snapshot.columns else None
        except Exception:
            series = None
        if series is not None:
            for raw in list(series):
                rate = _positive_fx(raw)
                if rate is not None:
                    return rate
        return None
    if isinstance(snapshot, Mapping):
        for row in snapshot.values():
            if isinstance(row, Mapping):
                rate = _positive_fx(row.get("FX_to_KRW"))
                if rate is not None:
                    return rate
    return None


def _snapshot_close_krw(snapshot: Any, ticker: str) -> Optional[float]:
    """``Close_KRW`` (or KR Close) from a snapshot frame or mapping."""
    if snapshot is None or not ticker:
        return None
    row = None
    try:
        if ticker in getattr(snapshot, "index", []):
            row = snapshot.loc[ticker]
        elif hasattr(snapshot, "columns") and "Symbol" in snapshot.columns:
            hit = snapshot[snapshot["Symbol"].astype(str) == ticker]
            if not hit.empty:
                row = hit.iloc[0]
    except Exception:
        row = None
    if row is None and isinstance(snapshot, Mapping):
        row = snapshot.get(ticker)
    if row is None:
        return None
    getter = row.get if hasattr(row, "get") else None
    close_krw = _finite_float(getter("Close_KRW") if getter else None)
    if close_krw is not None and close_krw > 0:
        return close_krw
    close = _finite_float(getter("Close") if getter else None)
    fx = _positive_fx(getter("FX_to_KRW") if getter else None)
    if close is not None and close > 0 and fx is not None:
        return close * fx
    if close is not None and close > 0 and str(ticker).endswith((".KS", ".KQ")):
        return close
    return None


def _auto_rp_code(ignored_holdings: Optional[Sequence[Mapping[str, Any]]]) -> str:
    """Parsed 0621 auto RP code, else the overnight default ``USDRP838``."""
    for item in ignored_holdings or []:
        if not item.get("is_auto_rp"):
            continue
        code = str(item.get("code") or "").strip()
        if code:
            return code
    return DEFAULT_AUTO_RP_CODE


def planned_buy_krw(
    buys: Sequence[Any],
    *,
    snapshot: Any = None,
    fx_rate: Optional[float] = None,
) -> float:
    """Sum KRW notionals of today's scheduled buys."""
    total = 0.0
    for item in buys or []:
        if isinstance(item, Mapping):
            tv = _finite_float(item.get("target_value_krw"))
            qty = _finite_float(item.get("qty")) or 0.0
            limit = _finite_float(item.get("limit_price"))
            ticker = str(item.get("ticker") or "")
        else:
            tv = _finite_float(getattr(item, "target_value_krw", None))
            qty = _finite_float(getattr(item, "qty", 0)) or 0.0
            limit = _finite_float(getattr(item, "limit_price", None))
            ticker = str(getattr(item, "ticker", "") or "")
        if tv is not None and tv > 0:
            total += tv
            continue
        if limit is not None and limit > 0 and qty > 0:
            total += limit * qty
            continue
        close = _snapshot_close_krw(snapshot, ticker)
        if close is not None and qty > 0:
            total += close * qty
    return float(total)


def _reservation_remaining_qty(row: Any) -> float:
    """Unfilled reservation quantity (0 when fully filled)."""
    qty = float(getattr(row, "qty", 0.0) or 0.0)
    filled = float(getattr(row, "filled_qty", 0.0) or 0.0)
    remain = qty - filled
    if remain > 1e-9:
        return remain
    if qty > 0:
        return 0.0
    return 0.0


def _raw_number(raw: Mapping[str, Any], *keys: str) -> Optional[float]:
    """First finite number among HTS raw columns."""
    for key in keys:
        if key in raw:
            parsed = _finite_float(raw.get(key))
            if parsed is not None:
                return parsed
    return None


def reservation_buy_krw(
    row: Any,
    *,
    snapshot: Any = None,
    fx_rate: Optional[float] = None,
) -> float:
    """KRW notional of one live BUY reservation."""
    remain = _reservation_remaining_qty(row)
    raw = getattr(row, "raw", None) or {}
    if not isinstance(raw, Mapping):
        raw = {}
    krw_amt = _raw_number(raw, "원화주문금액", "예약금액")
    qty = float(getattr(row, "qty", 0.0) or 0.0)
    if krw_amt is not None and krw_amt > 0:
        if qty > 0 and remain < qty:
            return float(krw_amt) * (remain / qty)
        return float(krw_amt)
    ticker = str(getattr(row, "ticker", "") or "")
    market = str(getattr(row, "market", "") or "").strip().upper()
    if market not in {"KR", "US"}:
        market = "KR" if ticker.endswith((".KS", ".KQ")) else "US"
    px = _raw_number(raw, "예약단가", "주문단가", "주문가격")
    fx = _positive_fx(fx_rate)
    if px is not None and px > 0 and remain > 0:
        if market == "US":
            if fx is not None:
                return remain * px * fx
        else:
            return remain * px
    close = _snapshot_close_krw(snapshot, ticker)
    if close is not None and remain > 0:
        return remain * close
    return 0.0


def _cancel_keys(cancel_rows: Sequence[Any]) -> Tuple[set, set]:
    """Ticker and (ticker, reservation_id) keys for cancelled buy reservations."""
    tickers = set()
    ids = set()
    for row in cancel_rows or []:
        if isinstance(row, Mapping):
            ticker = str(row.get("ticker") or "").strip()
            rid = str(row.get("reservation_id") or "").strip()
        else:
            ticker = str(getattr(row, "ticker", "") or "").strip()
            rid = str(getattr(row, "reservation_id", "") or "").strip()
        if ticker:
            tickers.add(ticker)
        if ticker and rid:
            ids.add((ticker, rid))
    return tickers, ids


def open_buy_krw(
    reservations: Optional[Sequence[Any]],
    cancel_rows: Optional[Sequence[Any]],
    *,
    asof: Optional[str] = None,
    market_asof: Optional[Mapping[str, Any]] = None,
    snapshot: Any = None,
    fx_rate: Optional[float] = None,
) -> float:
    """Live BUY reservation KRW, excluding rows listed on ``cancel_buy_reservations``."""
    cancel_tickers, cancel_ids = _cancel_keys(cancel_rows or [])
    total = 0.0
    for row in reservations or []:
        if not is_open_reservation(row, asof=asof, market_asof=market_asof):
            continue
        side = str(getattr(row, "side", "") or "").strip().upper()
        if side != "BUY" and "매수" not in str(getattr(row, "side", "") or ""):
            continue
        ticker = str(getattr(row, "ticker", "") or "").strip()
        rid = str(getattr(row, "reservation_id", "") or "").strip()
        if rid and (ticker, rid) in cancel_ids:
            continue
        if (not rid) and ticker in cancel_tickers:
            continue
        total += reservation_buy_krw(row, snapshot=snapshot, fx_rate=fx_rate)
    return float(total)


def rp_cash_formula(
    *,
    available_cash_krw: float,
    auto_rp_cash_krw: float,
    planned_buy_krw_value: float,
    open_buy_krw_value: float,
) -> dict:
    """Pure-cash shortfall math. ``available_cash_krw`` already includes auto RP."""
    auto_rp = float(auto_rp_cash_krw or 0.0)
    pure_cash = float(available_cash_krw) - auto_rp
    required = (float(planned_buy_krw_value) + float(open_buy_krw_value)) * (
        1.0 + RP_BUY_BUFFER_PCT
    )
    shortfall = required - pure_cash
    sell = 0.0
    if shortfall > 0 and auto_rp > 0:
        sell = min(shortfall, auto_rp)
    return {
        "pure_cash_krw": pure_cash,
        "required_cash_krw": required,
        "shortfall_krw": shortfall,
        "sell_krw": sell,
        "auto_rp_cash_krw": auto_rp,
    }


def build_rp_sells(
    plan: ExecutionPlan,
    *,
    available_cash_krw: float,
    auto_rp_cash_krw: Optional[float] = None,
    ignored_holdings: Optional[Sequence[Mapping[str, Any]]] = None,
    open_reservations: Optional[Sequence[Any]] = None,
    asof: Optional[str] = None,
    market_asof: Optional[Mapping[str, Any]] = None,
    fx_rate: Optional[float] = None,
    snapshot: Any = None,
    holdings: Optional[Sequence[Any]] = None,
) -> List[OrderIntent]:
    """RP liquidation intents when pure cash cannot fund buffered buys."""
    ignored = list(ignored_holdings or [])
    auto_rp = auto_rp_cash_krw
    if auto_rp is None:
        auto_rp = auto_rp_cash_krw_from_ignored(ignored)
    auto_rp = float(auto_rp or 0.0)
    fx = resolve_usdkrw(fx_rate=fx_rate, holdings=holdings, snapshot=snapshot)
    planned = planned_buy_krw(plan.scheduled_buys, snapshot=snapshot, fx_rate=fx)
    open_krw = open_buy_krw(
        open_reservations,
        plan.cancel_buy_reservations,
        asof=asof,
        market_asof=market_asof,
        snapshot=snapshot,
        fx_rate=fx,
    )
    math_out = rp_cash_formula(
        available_cash_krw=float(available_cash_krw),
        auto_rp_cash_krw=auto_rp,
        planned_buy_krw_value=planned,
        open_buy_krw_value=open_krw,
    )
    sell_krw = float(math_out["sell_krw"])
    if sell_krw <= 0:
        return []
    estimated_usd = None
    if fx is not None and fx > 0:
        estimated_usd = sell_krw / fx
    note = ""
    if estimated_usd is not None:
        note = f"estimated_usd={estimated_usd:.6f}"
    return [
        OrderIntent(
            ticker=_auto_rp_code(ignored),
            side=Side.SELL.value,
            qty=0,
            urgency=OrderUrgency.EMERGENCY.value,
            reason_code=ReasonCode.RP_LIQUIDATE.value,
            target_value_krw=float(sell_krw),
            note=note,
            market="US",
        )
    ]
