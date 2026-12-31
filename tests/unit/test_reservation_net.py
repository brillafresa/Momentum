"""Open 0632/9453 reservations must suppress duplicate next-day intents."""

from __future__ import annotations

from strategy.models import OrderIntent, ReservationOrder
from strategy.order_planner import build_execution_plan
from strategy.reservation_net import (
    filter_intents_against_reservations,
    find_conflicting_buy_reservations,
    is_open_reservation,
)
from strategy.models import PortfolioState


def _res(ticker: str, side: str = "SELL", status: str = "정상", qty: float = 9.0):
    return ReservationOrder(
        ticker=ticker,
        name=ticker,
        market="KR",
        side=side,
        qty=qty,
        filled_qty=0.0,
        status=status,
        reservation_id="1",
        target_date="2026-12-14",
        is_error=False,
    )


def test_cancelled_reservation_not_open():
    assert is_open_reservation(_res("A", status="취소")) is False
    assert is_open_reservation(_res("A", status="정상", qty=9)) is True
    # qty unknown but live status → still open (Kairos edge)
    assert is_open_reservation(_res("A", status="정상", qty=0)) is True
    # 접수완료 must stay open (do not treat bare '완료' substring as closed)
    assert is_open_reservation(_res("VOO", status="접수완료", qty=1)) is True


def test_past_execution_date_not_open_vs_asof():
    row = ReservationOrder(
        ticker="A",
        name="A",
        market="KR",
        side="SELL",
        qty=2.0,
        filled_qty=0.0,
        status="접수완료",
        reservation_id="1",
        target_date="2026-12-10",
        is_error=False,
    )
    assert is_open_reservation(row, asof="2026-12-15") is False
    assert is_open_reservation(row, asof="2026-12-10") is True
    assert is_open_reservation(row, asof="2026-12-09") is True


def test_filter_ignores_past_and_cancelled():
    intents = [
        OrderIntent("A", "SELL", 2, "SCHEDULED", "SCHEDULED_LIQ"),
        OrderIntent("B", "BUY", 1, "SCHEDULED", "NEW_ENTRY"),
    ]
    kept, suppressed = filter_intents_against_reservations(
        intents,
        [
            _res("A", "SELL", status="취소"),
            ReservationOrder(
                ticker="B",
                name="B",
                market="US",
                side="BUY",
                qty=1,
                filled_qty=0,
                status="접수완료",
                reservation_id="9",
                target_date="2026-12-01",
                is_error=False,
            ),
        ],
        asof="2026-12-15",
    )
    assert suppressed == []
    assert [i.ticker for i in kept] == ["A", "B"]


def test_today_exec_reservation_suppresses_reinstruct():
    """Normal reservation whose exec target is asof → already reserved, drop intent."""
    intents = [
        OrderIntent("035760.KQ", "SELL", 4, "SCHEDULED", "SCHEDULED_LIQ"),
        OrderIntent("VOO", "SELL", 1, "SCHEDULED", "SCHEDULED_LIQ"),
        OrderIntent("NEW", "BUY", 2, "SCHEDULED", "NEW_ENTRY"),
    ]
    kept, suppressed = filter_intents_against_reservations(
        intents,
        [
            ReservationOrder(
                ticker="035760.KQ",
                name="CJ ENM",
                market="KR",
                side="SELL",
                qty=4,
                filled_qty=0,
                status="정상",
                reservation_id="218",
                target_date="2026-12-15",
                is_error=False,
            ),
            ReservationOrder(
                ticker="VOO",
                name="VOO",
                market="US",
                side="SELL",
                qty=1,
                filled_qty=0,
                status="주문완료",
                reservation_id="3935",
                target_date="2026-12-15",
                is_error=False,
            ),
        ],
        asof="2026-12-15",
    )
    assert {i.ticker for i in suppressed} == {"035760.KQ", "VOO"}
    assert [i.ticker for i in kept] == ["NEW"]


def test_filter_suppresses_matching_side_only():
    intents = [
        OrderIntent("003490.KS", "SELL", 0, "SCHEDULED", "SCHEDULED_LIQ", target_value_krw=200000),
        OrderIntent("AAPL", "BUY", 2, "SCHEDULED", "NEW_ENTRY"),
        OrderIntent("VOO", "SELL", 4, "EMERGENCY", "EXIT_HARD_STOP"),
    ]
    kept, suppressed = filter_intents_against_reservations(
        intents,
        [_res("003490.KS", "SELL"), _res("AAPL", "SELL")],  # BUY not covered
    )
    assert [i.ticker for i in suppressed] == ["003490.KS"]
    assert [i.ticker for i in kept] == ["AAPL", "VOO"]


def test_build_execution_plan_omits_reserved_sells():
    intents = [
        OrderIntent("035900.KQ", "SELL", 2, "SCHEDULED", "EXIT_FMS_LT_1.5"),
        OrderIntent("JEPI", "SELL", 10, "EMERGENCY", "EXIT_MISSED_TRAILING", note="trailing_stop"),
    ]
    plan = build_execution_plan(
        intents,
        PortfolioState(positions={}),
        existing_auto_orders=[],
        open_reservations=[_res("035900.KQ", "SELL", qty=2)],
    )
    assert plan.scheduled_sells == []
    assert len(plan.emergency_sells) == 1
    assert plan.emergency_sells[0].ticker == "JEPI"
    assert plan.cancel_buy_reservations == []


def _buy_res(
    ticker: str,
    *,
    status: str = "정상",
    qty: float = 5.0,
    filled: float = 0.0,
    target_date: str = "2026-12-15",
    market: str = "US",
    name: str = "",
    reservation_id: str = "b1",
) -> ReservationOrder:
    return ReservationOrder(
        ticker=ticker,
        name=name or ticker,
        market=market,
        side="BUY",
        qty=qty,
        filled_qty=filled,
        status=status,
        reservation_id=reservation_id,
        target_date=target_date,
        is_error=False,
    )


def test_live_buy_reservation_conflicts_with_sell_intent():
    intents = [OrderIntent("RCEL", "SELL", 10, "EMERGENCY", "EXIT_HARD_STOP", market="US")]
    rows = find_conflicting_buy_reservations(
        intents,
        [_buy_res("RCEL", name="아비타 메디컬", qty=5)],
        asof="2026-12-15",
    )
    assert len(rows) == 1
    assert rows[0]["ticker"] == "RCEL"
    assert rows[0]["market"] == "US"
    assert rows[0]["qty"] == 5.0
    assert rows[0]["target_date"] == "2026-12-15"
    assert rows[0]["reservation_id"] == "b1"
    assert rows[0]["status"] == "정상"
    assert rows[0]["name"] == "아비타 메디컬"


def test_cancelled_filled_or_past_buy_reservations_are_not_conflicts():
    intents = [OrderIntent("RCEL", "SELL", 10, "SCHEDULED", "EXIT_FMS_LT_1.5", market="US")]
    cancelled = find_conflicting_buy_reservations(
        intents, [_buy_res("RCEL", status="취소")], asof="2026-12-15"
    )
    filled = find_conflicting_buy_reservations(
        intents, [_buy_res("RCEL", qty=5, filled=5)], asof="2026-12-15"
    )
    past = find_conflicting_buy_reservations(
        intents,
        [_buy_res("RCEL", target_date="2026-12-10")],
        asof="2026-12-15",
    )
    assert cancelled == []
    assert filled == []
    assert past == []


def test_same_side_sell_reservation_still_nets_without_buy_conflict():
    intents = [
        OrderIntent("035900.KQ", "SELL", 2, "SCHEDULED", "SCHEDULED_LIQ", market="KR"),
        OrderIntent("RCEL", "SELL", 4, "EMERGENCY", "FORCE_LIQ_G2", market="US"),
    ]
    reservations = [
        ReservationOrder(
            ticker="035900.KQ",
            name="035900.KQ",
            market="KR",
            side="SELL",
            qty=2.0,
            filled_qty=0.0,
            status="정상",
            reservation_id="1",
            target_date="2026-12-15",
            is_error=False,
        ),
        _buy_res("RCEL", qty=3, name="아비타 메디컬"),
    ]
    kept, suppressed = filter_intents_against_reservations(
        intents, reservations, asof="2026-12-15"
    )
    assert [i.ticker for i in suppressed] == ["035900.KQ"]
    assert [i.ticker for i in kept] == ["RCEL"]
    conflicts = find_conflicting_buy_reservations(kept, reservations, asof="2026-12-15")
    assert [row["ticker"] for row in conflicts] == ["RCEL"]
    plan = build_execution_plan(
        intents,
        PortfolioState(positions={}),
        existing_auto_orders=[],
        open_reservations=reservations,
        asof="2026-12-15",
    )
    assert [i.ticker for i in plan.emergency_sells] == ["RCEL"]
    assert [i.ticker for i in plan.scheduled_sells] == []
    assert [row["ticker"] for row in plan.cancel_buy_reservations] == ["RCEL"]


def test_full_share_sell_conflicts_with_live_buy_reservation():
    """A displayed full-share SELL still creates a cancel checklist id."""
    intents = [
        OrderIntent(
            "RCEL",
            "SELL",
            37,
            "SCHEDULED",
            "FORCE_LIQ_G2",
            market="US",
        )
    ]
    reservations = [_buy_res("RCEL", qty=34, name="아비타 메디컬", reservation_id="850")]
    conflicts = find_conflicting_buy_reservations(
        intents, reservations, asof="2026-12-15"
    )
    assert [row["ticker"] for row in conflicts] == ["RCEL"]
    assert conflicts[0]["sell_qty"] == 37
    assert conflicts[0]["qty"] == 34.0
    plan = build_execution_plan(
        intents,
        PortfolioState(positions={}),
        existing_auto_orders=[],
        open_reservations=reservations,
        asof="2026-12-15",
    )
    assert [i.ticker for i in plan.scheduled_sells] == ["RCEL"]
    assert plan.scheduled_sells[0].qty == 37
    assert [row["ticker"] for row in plan.cancel_buy_reservations] == ["RCEL"]
    from ui.session_store import checklist_ids_for_plan

    ids = checklist_ids_for_plan(plan)
    assert any(item_id.startswith("cancel_buy:") and ":RCEL:" in item_id for item_id in ids)


_AFTER_KR_CLOSE_ASOF = {"KR": "2026-12-28", "US": "2026-12-25"}
_NEXT_MORNING_ASOF = {"KR": "2026-12-28", "US": "2026-12-28"}


def _window_res(
    ticker: str,
    *,
    market: str,
    side: str = "SELL",
    target_date: str,
    status: str = "정상",
) -> ReservationOrder:
    return ReservationOrder(
        ticker=ticker,
        name=ticker,
        market=market,
        side=side,
        qty=8.0,
        filled_qty=0.0,
        status=status,
        reservation_id="w1",
        target_date=target_date,
        is_error=False,
    )


def test_market_asof_none_keeps_same_day_window_open():
    row = _window_res("293490.KQ", market="KR", target_date="2026-12-28")
    assert is_open_reservation(row, asof="2026-12-28") is True
    assert is_open_reservation(row, asof="2026-12-28", market_asof=None) is True


def test_kr_close_expires_same_day_0632_and_keeps_next_day_sell():
    """16:00 KST on 2026-12-28: KR closed day is 2026-12-28."""
    expired = _window_res("293490.KQ", market="KR", target_date="2026-12-28")
    assert (
        is_open_reservation(
            expired, asof="2026-12-28", market_asof=_AFTER_KR_CLOSE_ASOF
        )
        is False
    )
    intents = [
        OrderIntent("293490.KQ", "SELL", 8, "SCHEDULED", "SCHEDULED_LIQ", market="KR")
    ]
    kept, suppressed = filter_intents_against_reservations(
        intents,
        [expired],
        asof="2026-12-28",
        market_asof=_AFTER_KR_CLOSE_ASOF,
    )
    assert suppressed == []
    assert [i.ticker for i in kept] == ["293490.KQ"]


def test_new_kr_0632_next_day_stays_open_after_kr_close():
    live = _window_res("293490.KQ", market="KR", target_date="2026-12-29")
    assert (
        is_open_reservation(live, asof="2026-12-28", market_asof=_AFTER_KR_CLOSE_ASOF)
        is True
    )
    intents = [
        OrderIntent("293490.KQ", "SELL", 8, "SCHEDULED", "SCHEDULED_LIQ", market="KR")
    ]
    kept, suppressed = filter_intents_against_reservations(
        intents,
        [live],
        asof="2026-12-28",
        market_asof=_AFTER_KR_CLOSE_ASOF,
    )
    assert [i.ticker for i in suppressed] == ["293490.KQ"]
    assert kept == []


def test_us_9453_dated_kr_close_day_stays_open_while_us_closed_earlier():
    us = _window_res("VOO", market="US", target_date="2026-12-28")
    assert (
        is_open_reservation(us, asof="2026-12-28", market_asof=_AFTER_KR_CLOSE_ASOF)
        is True
    )


def test_next_morning_expires_us_prior_day_and_keeps_kr_today():
    us = _window_res("VOO", market="US", target_date="2026-12-28")
    kr = _window_res("293490.KQ", market="KR", target_date="2026-12-29")
    assert (
        is_open_reservation(us, asof="2026-12-29", market_asof=_NEXT_MORNING_ASOF)
        is False
    )
    assert (
        is_open_reservation(kr, asof="2026-12-29", market_asof=_NEXT_MORNING_ASOF)
        is True
    )


def test_empty_market_infers_kr_from_ticker_suffix():
    row = _window_res("293490.KQ", market="", target_date="2026-12-28")
    assert (
        is_open_reservation(
            row, asof="2026-12-28", market_asof=_AFTER_KR_CLOSE_ASOF
        )
        is False
    )


def _priced_res(
    ticker: str,
    *,
    side: str = "SELL",
    qty: float = 4.0,
    price_type: str = "",
    market: str = "KR",
) -> ReservationOrder:
    return ReservationOrder(
        ticker=ticker,
        name=ticker,
        market=market,
        side=side,
        qty=qty,
        filled_qty=0.0,
        status="정상",
        reservation_id="p1",
        target_date="2026-12-15",
        is_error=False,
        price_type=price_type,
    )


def test_limit_price_type_reservation_does_not_suppress_market_intent():
    intents = [OrderIntent("035760.KQ", "SELL", 4, "SCHEDULED", "SCHEDULED_LIQ", market="KR")]
    kept, suppressed = filter_intents_against_reservations(
        intents,
        [_priced_res("035760.KQ", qty=4, price_type="보통가")],
        asof="2026-12-15",
    )
    assert suppressed == []
    assert [i.ticker for i in kept] == ["035760.KQ"]


def test_qty_mismatch_reservation_does_not_suppress_intent():
    intents = [OrderIntent("VOO", "BUY", 5, "SCHEDULED", "NEW_ENTRY", market="US")]
    kept, suppressed = filter_intents_against_reservations(
        intents,
        [_priced_res("VOO", side="BUY", qty=3, price_type="시장가", market="US")],
        asof="2026-12-15",
    )
    assert suppressed == []
    assert [i.ticker for i in kept] == ["VOO"]


def test_legacy_empty_price_type_and_matching_qty_still_suppresses():
    intents = [OrderIntent("035760.KQ", "SELL", 4, "SCHEDULED", "SCHEDULED_LIQ", market="KR")]
    kept, suppressed = filter_intents_against_reservations(
        intents,
        [_priced_res("035760.KQ", qty=4, price_type="")],
        asof="2026-12-15",
    )
    assert [i.ticker for i in suppressed] == ["035760.KQ"]
    assert kept == []


def _plan_with_res(intents, reservations):
    return build_execution_plan(
        intents,
        PortfolioState(positions={}),
        existing_auto_orders=[],
        open_reservations=reservations,
        asof="2026-12-15",
    )


def test_buy_limit_price_type_cancels_all_and_reissues():
    intents = [OrderIntent("VOO", "BUY", 3, "SCHEDULED", "NEW_ENTRY", market="US")]
    single = _plan_with_res(
        intents,
        [_priced_res("VOO", side="BUY", qty=3, price_type="보통가", market="US")],
    )
    assert [i.ticker for i in single.scheduled_buys] == ["VOO"]
    assert [row["ticker"] for row in single.cancel_buy_reservations] == ["VOO"]
    assert single.cancel_buy_reservations[0]["reason"] == "WRONG_PRICE_TYPE"

    split = [
        ReservationOrder(
            ticker="VOO",
            name="VOO",
            market="US",
            side="BUY",
            qty=1.0,
            filled_qty=0.0,
            status="정상",
            reservation_id="b1",
            target_date="2026-12-15",
            is_error=False,
            price_type="보통가",
        ),
        ReservationOrder(
            ticker="VOO",
            name="VOO",
            market="US",
            side="BUY",
            qty=2.0,
            filled_qty=0.0,
            status="정상",
            reservation_id="b2",
            target_date="2026-12-15",
            is_error=False,
            price_type="보통가",
        ),
    ]
    plan = _plan_with_res(intents, split)
    assert [i.ticker for i in plan.scheduled_buys] == ["VOO"]
    assert sorted(row["reservation_id"] for row in plan.cancel_buy_reservations) == [
        "b1",
        "b2",
    ]


def test_buy_qty_mismatch_cancels_all_and_reissues():
    intents = [OrderIntent("VOO", "BUY", 5, "SCHEDULED", "NEW_ENTRY", market="US")]
    plan = _plan_with_res(
        intents,
        [_priced_res("VOO", side="BUY", qty=3, price_type="시장가", market="US")],
    )
    assert [i.ticker for i in plan.scheduled_buys] == ["VOO"]
    assert [row["reason"] for row in plan.cancel_buy_reservations] == ["QTY_MISMATCH"]


def test_sell_limit_price_type_cancels_all_and_reissues():
    intents = [
        OrderIntent("035760.KQ", "SELL", 4, "SCHEDULED", "SCHEDULED_LIQ", market="KR")
    ]
    single = _plan_with_res(
        intents,
        [_priced_res("035760.KQ", qty=4, price_type="보통가")],
    )
    assert [i.ticker for i in single.scheduled_sells] == ["035760.KQ"]
    assert [row["ticker"] for row in single.cancel_sell_reservations] == ["035760.KQ"]
    assert single.cancel_sell_reservations[0]["reason"] == "WRONG_PRICE_TYPE"

    split = [
        ReservationOrder(
            ticker="035760.KQ",
            name="035760.KQ",
            market="KR",
            side="SELL",
            qty=1.0,
            filled_qty=0.0,
            status="정상",
            reservation_id="s1",
            target_date="2026-12-15",
            is_error=False,
            price_type="지정가",
        ),
        ReservationOrder(
            ticker="035760.KQ",
            name="035760.KQ",
            market="KR",
            side="SELL",
            qty=3.0,
            filled_qty=0.0,
            status="정상",
            reservation_id="s2",
            target_date="2026-12-15",
            is_error=False,
            price_type="보통가",
        ),
    ]
    plan = _plan_with_res(intents, split)
    assert [i.ticker for i in plan.scheduled_sells] == ["035760.KQ"]
    assert sorted(row["reservation_id"] for row in plan.cancel_sell_reservations) == [
        "s1",
        "s2",
    ]


def test_sell_qty_mismatch_cancels_all_and_reissues():
    intents = [
        OrderIntent("035760.KQ", "SELL", 4, "SCHEDULED", "SCHEDULED_LIQ", market="KR")
    ]
    plan = _plan_with_res(
        intents,
        [_priced_res("035760.KQ", qty=2, price_type="시장가")],
    )
    assert [i.ticker for i in plan.scheduled_sells] == ["035760.KQ"]
    assert [row["reason"] for row in plan.cancel_sell_reservations] == ["QTY_MISMATCH"]


def test_legacy_empty_price_type_is_excluded_from_wrong_cancel():
    buy = _plan_with_res(
        [OrderIntent("VOO", "BUY", 5, "SCHEDULED", "NEW_ENTRY", market="US")],
        [
            _priced_res("VOO", side="BUY", qty=2, price_type="", market="US"),
            ReservationOrder(
                ticker="VOO",
                name="VOO",
                market="US",
                side="BUY",
                qty=3.0,
                filled_qty=0.0,
                status="정상",
                reservation_id="b2",
                target_date="2026-12-15",
                is_error=False,
                price_type="보통가",
            ),
        ],
    )
    assert [i.ticker for i in buy.scheduled_buys] == ["VOO"]
    assert [row["reservation_id"] for row in buy.cancel_buy_reservations] == ["b2"]
    assert all(row.get("price_type") != "" for row in buy.cancel_buy_reservations)

    sell = _plan_with_res(
        [OrderIntent("035760.KQ", "SELL", 4, "SCHEDULED", "SCHEDULED_LIQ", market="KR")],
        [
            _priced_res("035760.KQ", qty=1, price_type=""),
            ReservationOrder(
                ticker="035760.KQ",
                name="035760.KQ",
                market="KR",
                side="SELL",
                qty=3.0,
                filled_qty=0.0,
                status="정상",
                reservation_id="s2",
                target_date="2026-12-15",
                is_error=False,
                price_type="보통가",
            ),
        ],
    )
    assert [i.ticker for i in sell.scheduled_sells] == ["035760.KQ"]
    assert [row["reservation_id"] for row in sell.cancel_sell_reservations] == ["s2"]
