"""Build ExecutionPlan: emergency/scheduled sells & buys + trailing auto-order diffs."""

from __future__ import annotations

import math
from typing import Iterable, List, Mapping, Optional, Sequence

from strategy.models import (
    AutoOrderAction,
    AutoWatchOrder,
    ExecutionPlan,
    OrderIntent,
    OrderUrgency,
    PortfolioState,
    ReservationOrder,
    Side,
    TrailingAutoDiff,
)
from strategy.reservation_net import (
    filter_intents_against_reservations,
    find_conflicting_buy_reservations,
)
from strategy.rules import ChampionRules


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
    plan.cancel_buy_reservations = find_conflicting_buy_reservations(
        kept_sells, open_reservations or [], asof=asof, market_asof=market_asof
    )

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

    return plan
