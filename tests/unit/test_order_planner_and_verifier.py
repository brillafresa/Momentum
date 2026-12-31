"""Tests for order_planner + verifier."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from strategy.decision_engine import run_daily_decision

from strategy.hts_parser import HtsPaths, load_name_symbol_map, parse_hts_bundle
from strategy.models import (
    AutoWatchOrder,
    ExecutionPlan,
    HtsHolding,
    HtsParseResult,
    OrderIntent,
    OutReason,
    PortfolioState,
    PositionState,
    ReasonCode,
    ReservationOrder,
    Side,
    SlotStatus,
    VerifyStatus,
)
from strategy.order_planner import build_execution_plan, round_krx_tick, round_us_tick
from strategy.rules import ChampionRules
from strategy.verifier import (
    resolve_verify_pre_parse,
    verify_execution,
)


def test_krx_tick_bands():
    assert round_krx_tick(999) == 999
    assert round_krx_tick(1001) == 1000
    assert round_krx_tick(1234) == 1230
    assert round_krx_tick(5500) == 5500
    assert round_krx_tick(5505) == 5500
    assert round_krx_tick(12345) == 12300
    assert round_krx_tick(55000) == 55000
    assert round_krx_tick(55150) == 55100
    assert round_krx_tick(250000) == 250000
    assert round_krx_tick(250499) == 250000
    assert round_krx_tick(1_250_000) == 1_250_000
    assert round_us_tick(12.345) == 12.34


def test_ceil_40pct_and_auto_diff():
    rules = ChampionRules()
    state = PortfolioState(
        positions={
            "282330.KS": PositionState(
                ticker="282330.KS",
                market="KR",
                shares=10,
                avg_price=100000.0,
                highest_3d_median=200000.0,
                trailing_armed=True,
                trailing_sold=False,
            ),
            "VOO": PositionState(
                ticker="VOO",
                market="US",
                shares=5,
                avg_price=400.0,
                highest_3d_median=500.0,
                trailing_armed=True,
                trailing_sold=False,
            ),
            "OLD": PositionState(
                ticker="OLD",
                market="US",
                shares=1,
                trailing_armed=False,
                trailing_sold=True,
            ),
        }
    )
    existing = [
        AutoWatchOrder(
            ticker="282330.KS",
            name="BGF",
            market="KR",
            side="SELL",
            status="감시중",
            qty=4,
            qty_is_pct=False,
            trigger_price=185000.0,  # will differ from round(200000*0.93)
            reg_no="R001",
        ),
        AutoWatchOrder(
            ticker="OLD",
            name="Old",
            market="US",
            side="SELL",
            status="감시중",
            qty=1,
            qty_is_pct=False,
            trigger_price=10.0,
            reg_no="U9",
        ),
    ]
    intents = [
        OrderIntent(
            ticker="AAA",
            side=Side.SELL.value,
            qty=10,
            urgency="EMERGENCY",
            reason_code="EXIT_HARD_STOP",
        ),
        OrderIntent(
            ticker="BBB",
            side=Side.SELL.value,
            qty=5,
            urgency="SCHEDULED",
            reason_code="SCHEDULED_LIQ",
        ),
        OrderIntent(
            ticker="CCC",
            side=Side.BUY.value,
            qty=2,
            urgency="SCHEDULED",
            reason_code="NEW_ENTRY",
        ),
    ]
    plan = build_execution_plan(intents, state, existing, rules=rules)
    assert len(plan.emergency_sells) == 1
    assert len(plan.scheduled_sells) == 1
    assert len(plan.scheduled_buys) == 1

    by_ticker = {d.ticker: d for d in plan.trailing_auto_orders}
    assert by_ticker["OLD"].action == "DELETE"
    # 200000*0.93=186000 → KR tick 100 → 186000
    assert by_ticker["282330.KS"].action == "MODIFY"
    assert by_ticker["282330.KS"].target_qty == 4  # ceil(10*0.4)
    assert by_ticker["282330.KS"].target_trigger == 186000
    assert by_ticker["VOO"].action == "REGISTER"
    assert by_ticker["VOO"].target_qty == 2  # ceil(5*0.4)=2
    assert by_ticker["VOO"].target_trigger == round_us_tick(500 * 0.93)


def test_verify_statuses():
    pre = HtsParseResult(
        holdings=[
            HtsHolding(
                ticker="AAA",
                name="A",
                market="US",
                shares=10,
                avg_price=1,
                last_price=1,
                cost_basis_krw=10,
                eval_amount_krw=10,
                pnl_krw=0,
                return_pct=0,
                row_type="stock_us",
            ),
            HtsHolding(
                ticker="BBB",
                name="B",
                market="US",
                shares=5,
                avg_price=1,
                last_price=1,
                cost_basis_krw=5,
                eval_amount_krw=5,
                pnl_krw=0,
                return_pct=0,
                row_type="stock_us",
            ),
        ]
    )
    post = HtsParseResult(
        holdings=[
            HtsHolding(
                ticker="AAA",
                name="A",
                market="US",
                shares=6,
                avg_price=1,
                last_price=1,
                cost_basis_krw=6,
                eval_amount_krw=6,
                pnl_krw=0,
                return_pct=0,
                row_type="stock_us",
            ),
            # BBB gone
            HtsHolding(
                ticker="CCC",
                name="C",
                market="US",
                shares=2,
                avg_price=1,
                last_price=1,
                cost_basis_krw=2,
                eval_amount_krw=2,
                pnl_krw=0,
                return_pct=0,
                row_type="stock_us",
            ),
        ],
        reservations=[
            ReservationOrder(
                ticker="DDD",
                name="D",
                market="US",
                side="BUY",
                qty=3,
                filled_qty=0,
                status="접수",
                reservation_id="R1",
                target_date="2026-12-13",
                is_error=False,
            )
        ],
        auto_orders=[
            AutoWatchOrder(
                ticker="VOO",
                name="VOO",
                market="US",
                side="SELL",
                status="감시중",
                qty=2,
                qty_is_pct=False,
                trigger_price=465.0,
                reg_no="U1",
            )
        ],
    )
    state = PortfolioState()
    plan = build_execution_plan(
        [
            OrderIntent("AAA", "SELL", 4, "EMERGENCY", "EXIT_MISSED_TRAILING"),
            OrderIntent("BBB", "SELL", 5, "EMERGENCY", "EXIT_HARD_STOP"),
            OrderIntent("CCC", "BUY", 2, "SCHEDULED", "NEW_ENTRY"),
            OrderIntent("DDD", "BUY", 3, "SCHEDULED", "NEW_ENTRY"),
            OrderIntent("EEE", "BUY", 1, "SCHEDULED", "NEW_ENTRY"),
        ],
        state,
        [],
    )
    # inject trailing auto REGISTER expected
    from strategy.models import TrailingAutoDiff

    plan.trailing_auto_orders.append(
        TrailingAutoDiff(
            ticker="VOO",
            action="REGISTER",
            market="US",
            target_trigger=465.0,
            target_qty=2,
        )
    )
    plan.trailing_auto_orders.append(
        TrailingAutoDiff(
            ticker="GONE",
            action="DELETE",
            market="US",
            target_trigger=1.0,
            target_qty=1,
        )
    )

    vr = verify_execution(plan, pre_parse=pre, post_parse=post)
    statuses = {(i.ticker, i.category): i.status for i in vr.items}
    assert statuses[("AAA", "sell")] == VerifyStatus.EXECUTED.value
    assert statuses[("BBB", "sell")] == VerifyStatus.EXECUTED.value
    assert statuses[("CCC", "buy")] == VerifyStatus.EXECUTED.value
    assert statuses[("DDD", "buy")] == VerifyStatus.RESERVED_OK.value
    assert statuses[("EEE", "buy")] == VerifyStatus.MISSING.value
    assert statuses[("VOO", "auto")] == VerifyStatus.AUTO_ORDER_OK.value
    assert statuses[("GONE", "auto")] == VerifyStatus.AUTO_ORDER_OK.value


def test_verify_sell_qty_zero_unchanged_is_missing_not_executed():
    """Regression: rehearsal with identical 1차/2차 잔고 must not report sold 0.0 EXECUTED."""
    from strategy.models import ExecutionPlan

    holding = HtsHolding(
        ticker="003490.KS",
        name="대한항공",
        market="KR",
        shares=12,
        avg_price=30000.0,
        last_price=32000.0,
        cost_basis_krw=360000.0,
        eval_amount_krw=384000.0,
        pnl_krw=24000.0,
        return_pct=6.0,
        row_type="stock_kr",
    )
    pre = HtsParseResult(
        holdings=[holding],
        available_cash_krw=1.0,
        momentum_eval_krw=384000.0,
        equity_krw=384001.0,
    )
    post = HtsParseResult(
        holdings=[holding],
        available_cash_krw=1.0,
        momentum_eval_krw=384000.0,
        equity_krw=384001.0,
        reservations=[],
    )
    plan = ExecutionPlan(
        scheduled_sells=[
            OrderIntent("003490.KS", "SELL", 0, "SCHEDULED", "EXIT_GATE", target_value_krw=None),
        ]
    )
    vr = verify_execution(plan, pre_parse=pre, post_parse=post)
    assert len(vr.items) == 1
    assert vr.items[0].status == VerifyStatus.MISSING.value
    assert "sold 0" not in (vr.items[0].detail or "")


def _kr_holding(ticker: str, shares: float) -> HtsHolding:
    return HtsHolding(
        ticker=ticker,
        name=ticker,
        market="KR",
        shares=shares,
        avg_price=1.0,
        last_price=1.0,
        cost_basis_krw=shares,
        eval_amount_krw=shares,
        pnl_krw=0.0,
        return_pct=0.0,
        row_type="stock_kr",
    )


def test_verify_intraday_partial_sell_without_reservation():
    """Slice fill is EXECUTED from share drop even if 0632 has no open sell."""
    from strategy.models import ExecutionPlan

    pre = HtsParseResult(holdings=[_kr_holding("035900.KQ", 25), _kr_holding("251970.KQ", 11)])
    post = HtsParseResult(
        holdings=[_kr_holding("035900.KQ", 23), _kr_holding("251970.KQ", 10)],
        reservations=[],
    )
    plan = ExecutionPlan(
        scheduled_sells=[
            OrderIntent("035900.KQ", "SELL", 2, "SCHEDULED", "SCHEDULED_LIQ", market="KR"),
            OrderIntent("251970.KQ", "SELL", 1, "SCHEDULED", "SCHEDULED_LIQ", market="KR"),
        ]
    )
    vr = verify_execution(plan, pre_parse=pre, post_parse=post)
    statuses = {i.ticker: (i.status, i.detail) for i in vr.items}
    assert statuses["035900.KQ"][0] == VerifyStatus.EXECUTED.value
    assert statuses["035900.KQ"][1] == "sold 2.0"
    assert statuses["251970.KQ"][0] == VerifyStatus.EXECUTED.value
    assert statuses["251970.KQ"][1] == "sold 1.0"


def test_verify_value_slice_and_full_exit_and_reservation():
    from strategy.models import ExecutionPlan, ReservationOrder

    pre = HtsParseResult(
        holdings=[
            _kr_holding("012750.KS", 6),
            _kr_holding("122870.KQ", 2),
            HtsHolding(
                ticker="RRC",
                name="RRC",
                market="US",
                shares=15,
                avg_price=1.0,
                last_price=1.0,
                cost_basis_krw=15,
                eval_amount_krw=15,
                pnl_krw=0,
                return_pct=0,
                row_type="stock_us",
            ),
        ]
    )
    post = HtsParseResult(
        holdings=[
            _kr_holding("012750.KS", 4),
            HtsHolding(
                ticker="RRC",
                name="RRC",
                market="US",
                shares=15,
                avg_price=1.0,
                last_price=1.0,
                cost_basis_krw=15,
                eval_amount_krw=15,
                pnl_krw=0,
                return_pct=0,
                row_type="stock_us",
            ),
        ],
        reservations=[
            ReservationOrder(
                ticker="RRC",
                name="RRC",
                market="US",
                side="SELL",
                qty=15,
                filled_qty=0,
                status="접수완료",
                reservation_id="U1",
                target_date="2026-12-18",
                is_error=False,
            )
        ],
    )
    plan = ExecutionPlan(
        emergency_sells=[
            OrderIntent("RRC", "SELL", 15, "EMERGENCY", "EXIT_HARD_STOP", market="US"),
        ],
        scheduled_sells=[
            OrderIntent(
                "012750.KS",
                "SELL",
                0,
                "SCHEDULED",
                "SCHEDULED_LIQ",
                target_value_krw=200_000.0,
                market="KR",
            ),
            OrderIntent("122870.KQ", "SELL", 2, "SCHEDULED", "SCHEDULED_LIQ", market="KR"),
        ],
    )
    vr = verify_execution(plan, pre_parse=pre, post_parse=post, asof="2026-12-17")
    by = {(i.ticker, i.category): i for i in vr.items}
    assert by[("RRC", "sell")].status == VerifyStatus.RESERVED_OK.value
    assert by[("012750.KS", "sell")].status == VerifyStatus.EXECUTED.value
    assert by[("012750.KS", "sell")].detail == "value sell progress"
    assert by[("122870.KQ", "sell")].status == VerifyStatus.EXECUTED.value
    assert by[("122870.KQ", "sell")].detail == "fully sold"


def test_verify_partial_drop_mismatch_and_slice_full_exit():
    from strategy.models import ExecutionPlan

    pre = HtsParseResult(holdings=[_kr_holding("035900.KQ", 25)])
    post_mismatch = HtsParseResult(holdings=[_kr_holding("035900.KQ", 24)])
    post_gone = HtsParseResult(holdings=[])
    plan = ExecutionPlan(
        scheduled_sells=[
            OrderIntent("035900.KQ", "SELL", 2, "SCHEDULED", "SCHEDULED_LIQ", market="KR"),
        ]
    )
    mismatch = verify_execution(plan, pre_parse=pre, post_parse=post_mismatch)
    assert mismatch.items[0].status == VerifyStatus.QTY_MISMATCH.value
    gone = verify_execution(plan, pre_parse=pre, post_parse=post_gone)
    assert gone.items[0].status == VerifyStatus.EXECUTED.value
    assert "fully sold" in (gone.items[0].detail or "")


def test_verify_same_book_without_fill_is_missing():
    from strategy.models import ExecutionPlan

    book = HtsParseResult(holdings=[_kr_holding("035900.KQ", 25)])
    plan = ExecutionPlan(
        scheduled_sells=[
            OrderIntent("035900.KQ", "SELL", 2, "SCHEDULED", "SCHEDULED_LIQ", market="KR"),
        ]
    )
    vr = verify_execution(plan, pre_parse=book, post_parse=book)
    assert vr.items[0].status == VerifyStatus.MISSING.value


def test_resolve_verify_pre_parse_never_uses_missing_as_empty_fill():
    preview = HtsParseResult(holdings=[_kr_holding("035900.KQ", 25)])
    assert resolve_verify_pre_parse(preview, {"035900.KQ": 1}) is preview
    restored = resolve_verify_pre_parse(None, {"035900.KQ": 25, "122870.KQ": 2})
    assert restored is not None
    qty = {h.ticker: h.shares for h in restored.holdings}
    assert qty["035900.KQ"] == 25
    assert qty["122870.KQ"] == 2
    assert resolve_verify_pre_parse(None, None) is None


def test_usd_이하조건_verify_ok_and_no_false_modify(tmp_path):
    """USD 9380 triggers must match plan targets; next reconcile must not MODIFY."""
    from strategy.hts_parser import parse_auto_orders
    from strategy.models import ExecutionPlan, TrailingAutoDiff
    from strategy.order_planner import round_tick

    path = tmp_path / "9380_usd.csv"
    path.write_text(
        "실행,삭제,거래소,종목코드,종목명,매매구분,주문구분,처리상태,주문수량,"
        "주문단가,주문유형,이하조건,등록번호\n"
        "1,,나스닥,AMPL,앰플리튜드,매도,현금,감시중,20 주,시장가,시장가,USD 17.8500,2220627\n",
        encoding="utf-8-sig",
    )
    autos = parse_auto_orders(path, market="US", name_map={})
    assert len(autos) == 1
    assert autos[0].trigger_price == 17.85
    assert autos[0].qty == 20.0

    plan = ExecutionPlan(
        trailing_auto_orders=[
            TrailingAutoDiff(
                ticker="AMPL",
                action="REGISTER",
                market="US",
                target_trigger=17.85,
                target_qty=20,
            )
        ]
    )
    post = HtsParseResult(holdings=[], auto_orders=autos)
    vr = verify_execution(plan, pre_parse=HtsParseResult(), post_parse=post)
    assert vr.items[0].status == VerifyStatus.AUTO_ORDER_OK.value

    rules = ChampionRules()
    # Pick a median whose US trail tick equals the parsed USD trigger.
    median = 17.85 / (1.0 - float(rules.trail_drop_pct))
    assert round_tick(median * (1.0 - float(rules.trail_drop_pct)), "US") == 17.85
    shares = 50  # ceil(50 * 0.4) == 20
    state = PortfolioState(
        positions={
            "AMPL": PositionState(
                ticker="AMPL",
                market="US",
                shares=shares,
                trailing_armed=True,
                trailing_sold=False,
                highest_3d_median=median,
            )
        }
    )
    next_plan = build_execution_plan([], state, autos, rules=rules)
    assert next_plan.trailing_auto_orders == []


def _rcel_pos(**kw) -> PositionState:
    defaults = dict(
        ticker="RCEL",
        name="아비타 메디컬",
        market="US",
        slot_status=SlotStatus.IN.value,
        shares=10,
        avg_price=100.0,
        cost_basis_krw=1000.0,
        highest_3d_median=100.0,
    )
    defaults.update(kw)
    return PositionState(**defaults)


def _rcel_buy_reservation(**kw) -> ReservationOrder:
    defaults = dict(
        ticker="RCEL",
        name="아비타 메디컬",
        market="US",
        side="BUY",
        qty=5.0,
        filled_qty=0.0,
        status="정상",
        reservation_id="9453-1",
        target_date="2026-12-26",
        is_error=False,
    )
    defaults.update(kw)
    return ReservationOrder(**defaults)


def _held_state() -> PortfolioState:
    return PortfolioState(positions={"RCEL": _rcel_pos()})


def test_held_rcel_force_liq_g2_conflicts_with_live_buy_reservation():
    rules = ChampionRules(max_positions=2)
    state = PortfolioState(
        positions={
            "RCEL": _rcel_pos(
                shares=10,
                avg_price=10.0,
                cost_basis_krw=100.0,
                highest_3d_median=12.0,
            ),
            "HOLD": PositionState(
                ticker="HOLD",
                market="US",
                shares=10,
                avg_price=100.0,
                cost_basis_krw=1000.0,
                highest_3d_median=100.0,
            ),
        }
    )
    snap = pd.DataFrame.from_dict(
        {
            "RCEL": {
                "FMS": 3.0,
                "Tradeable": True,
                "Close": 12.0,
                "Low": 11.5,
                "MED3": 12.0,
                "Close_KRW": 12.0,
                "EMA20": 10.0,
                "EMA50": 9.0,
                "R_1M": 0.05,
            },
            "HOLD": {
                "FMS": 8.0,
                "Tradeable": True,
                "Close": 110.0,
                "Low": 109.0,
                "MED3": 110.0,
                "Close_KRW": 110.0,
                "EMA20": 108.0,
                "EMA50": 105.0,
                "R_1M": 0.1,
            },
        },
        orient="index",
    )
    res = _buy_reservation_conflict_decision(state, snap, rules)
    sells = [i for i in res.intents if i.ticker == "RCEL" and i.side == "SELL"]
    assert sells
    assert sells[0].reason_code == ReasonCode.FORCE_LIQ_G2.value
    assert "RCEL" in res.diagnostics["conflicting_buy_reservations"]
    plan = build_execution_plan(
        res.intents,
        res.next_state,
        existing_auto_orders=[],
        open_reservations=[_rcel_buy_reservation()],
        asof="2026-12-26",
    )
    assert any(i.ticker == "RCEL" for i in plan.scheduled_sells + plan.emergency_sells)
    assert [row["ticker"] for row in plan.cancel_buy_reservations] == ["RCEL"]
    assert plan.cancel_buy_reservations[0]["qty"] == 5.0


def test_held_rcel_trend_exit_conflicts_with_live_buy_reservation():
    state = PortfolioState(
        positions={
            "RCEL": _rcel_pos(
                shares=20,
                avg_price=50.0,
                highest_3d_median=50.0,
            )
        }
    )
    snap = pd.DataFrame.from_dict(
        {
            "RCEL": {
                "FMS": 1.2,
                "Tradeable": True,
                "Close": 55.0,
                "Low": 54.0,
                "MED3": 54.5,
                "Close_KRW": 55.0,
                "EMA20": 56.0,
                "EMA50": 57.0,
                "R_1M": -0.05,
            }
        },
        orient="index",
    )
    res = _buy_reservation_conflict_decision(state, snap, ChampionRules())
    pos = res.next_state.positions["RCEL"]
    assert pos.slot_status == SlotStatus.OUT.value
    assert pos.out_reason == OutReason.SELL_TREND.value
    sells = [i for i in res.intents if i.ticker == "RCEL" and i.side == "SELL"]
    assert sells
    assert sells[0].reason_code == ReasonCode.EXIT_FMS_LT_1_5.value
    assert res.diagnostics["conflicting_buy_reservations"] == ["RCEL"]
    plan = build_execution_plan(
        res.intents,
        res.next_state,
        existing_auto_orders=[],
        open_reservations=[_rcel_buy_reservation()],
        asof="2026-12-26",
    )
    assert plan.scheduled_sells and plan.scheduled_sells[0].ticker == "RCEL"
    assert [row["ticker"] for row in plan.cancel_buy_reservations] == ["RCEL"]


def test_held_rcel_hard_stop_conflicts_with_live_buy_reservation():
    state = _held_state()
    snap = pd.DataFrame.from_dict(
        {
            "RCEL": {
                "FMS": 8.0,
                "Tradeable": True,
                "Close": 87.0,
                "Low": 86.0,
                "MED3": 90.0,
                "Close_KRW": 87.0,
                "EMA20": 95.0,
                "EMA50": 100.0,
                "R_1M": -0.1,
            }
        },
        orient="index",
    )
    res = _buy_reservation_conflict_decision(state, snap, ChampionRules())
    sells = [i for i in res.intents if i.ticker == "RCEL" and i.side == "SELL"]
    assert len(sells) == 1
    assert sells[0].reason_code == ReasonCode.EXIT_HARD_STOP.value
    assert "RCEL" not in res.next_state.positions
    assert res.diagnostics["conflicting_buy_reservations"] == ["RCEL"]
    plan = build_execution_plan(
        res.intents,
        res.next_state,
        existing_auto_orders=[],
        open_reservations=[_rcel_buy_reservation()],
        asof="2026-12-26",
    )
    assert plan.emergency_sells and plan.emergency_sells[0].ticker == "RCEL"
    assert [row["ticker"] for row in plan.cancel_buy_reservations] == ["RCEL"]


def test_cancelled_filled_or_past_buy_does_not_attach_conflict():
    intents = [
        OrderIntent("RCEL", "SELL", 10, "EMERGENCY", "EXIT_HARD_STOP", market="US"),
    ]
    for row in (
        _rcel_buy_reservation(status="취소"),
        _rcel_buy_reservation(qty=5.0, filled_qty=5.0),
        _rcel_buy_reservation(target_date="2026-12-10"),
    ):
        plan = build_execution_plan(
            intents,
            _held_state(),
            existing_auto_orders=[],
            open_reservations=[row],
            asof="2026-12-26",
        )
        assert plan.emergency_sells[0].ticker == "RCEL"
        assert plan.cancel_buy_reservations == []


def test_execution_plan_to_dict_and_old_session_json_compat():
    plan = build_execution_plan(
        [OrderIntent("RCEL", "SELL", 10, "EMERGENCY", "EXIT_HARD_STOP", market="US")],
        _held_state(),
        existing_auto_orders=[],
        open_reservations=[_rcel_buy_reservation()],
        asof="2026-12-26",
    )
    raw = plan.to_dict()
    assert "cancel_buy_reservations" in raw
    assert raw["cancel_buy_reservations"][0]["ticker"] == "RCEL"

    from app import _plan_from_dict

    old = {
        "emergency_sells": [
            {
                "ticker": "RCEL",
                "side": "SELL",
                "qty": 10,
                "urgency": "EMERGENCY",
                "reason_code": "EXIT_HARD_STOP",
                "limit_price": None,
                "target_value_krw": None,
                "note": "",
                "market": "US",
            }
        ],
        "scheduled_sells": [],
        "scheduled_buys": [],
        "trailing_auto_orders": [],
    }
    loaded = _plan_from_dict(old)
    assert loaded is not None
    assert loaded.cancel_buy_reservations == []
    assert loaded.emergency_sells[0].ticker == "RCEL"

    roundtrip = _plan_from_dict(raw)
    assert roundtrip is not None
    assert roundtrip.cancel_buy_reservations[0]["ticker"] == "RCEL"


def _buy_reservation_conflict_decision(state, snap, rules):
    return run_daily_decision(
        state,
        100_000_000,
        50_000_000,
        snap,
        {"US": "NORMAL", "KR": "NORMAL"},
        [],
        rules=rules,
        asof="2026-12-26",
        open_reservations=[_rcel_buy_reservation()],
    )


def _us_holding(ticker: str, shares: float) -> HtsHolding:
    return HtsHolding(
        ticker=ticker,
        name=ticker,
        market="US",
        shares=shares,
        avg_price=1.0,
        last_price=1.0,
        cost_basis_krw=shares,
        eval_amount_krw=shares,
        pnl_krw=0.0,
        return_pct=0.0,
        row_type="stock_us",
    )


def _cancel_buy_plan(ticker: str, *, market: str, reservation_id: str, qty: float = 5.0):
    return ExecutionPlan(
        cancel_buy_reservations=[
            {
                "ticker": ticker,
                "market": market,
                "qty": qty,
                "reservation_id": reservation_id,
                "sell_reason_code": "FORCE_LIQ_G2",
            }
        ]
    )


def _kr_buy_reservation(**kw) -> ReservationOrder:
    defaults = dict(
        ticker="001040.KS",
        name="CJ",
        market="KR",
        side="BUY",
        qty=5.0,
        filled_qty=0.0,
        status="접수",
        reservation_id="K002",
        target_date="2026-12-26",
        is_error=False,
    )
    defaults.update(kw)
    return ReservationOrder(**defaults)


def test_cancel_buy_us_removed_is_cancelled_ok():
    """9453 uploaded and RCEL BUY reservation gone → CANCELLED_OK."""
    pre = HtsParseResult(holdings=[_us_holding("RCEL", 37)])
    post = HtsParseResult(
        holdings=[_us_holding("RCEL", 37)],
        reservations=[],
        loaded_reservation_markets=["US"],
    )
    vr = verify_execution(
        _cancel_buy_plan("RCEL", market="US", reservation_id="9453-1"),
        pre_parse=pre,
        post_parse=post,
        asof="2026-12-26",
    )
    assert len(vr.items) == 1
    assert vr.items[0].category == "cancel_buy"
    assert vr.items[0].status == VerifyStatus.CANCELLED_OK.value
    assert vr.items[0].detail == "buy reservation cancelled"


def test_cancel_buy_us_cancelled_status_is_cancelled_ok():
    """9453 uploaded and RCEL BUY marked 취소 → CANCELLED_OK."""
    pre = HtsParseResult(holdings=[_us_holding("RCEL", 37)])
    post = HtsParseResult(
        holdings=[_us_holding("RCEL", 37)],
        reservations=[_rcel_buy_reservation(status="취소")],
        loaded_reservation_markets=["US"],
    )
    vr = verify_execution(
        _cancel_buy_plan("RCEL", market="US", reservation_id="9453-1"),
        pre_parse=pre,
        post_parse=post,
        asof="2026-12-26",
    )
    assert vr.items[0].status == VerifyStatus.CANCELLED_OK.value


def test_cancel_buy_us_still_open_is_mismatch():
    """9453 uploaded and RCEL BUY still 접수완료 → MISMATCH."""
    pre = HtsParseResult(holdings=[_us_holding("RCEL", 37)])
    post = HtsParseResult(
        holdings=[_us_holding("RCEL", 37)],
        reservations=[_rcel_buy_reservation(status="접수완료")],
        loaded_reservation_markets=["US"],
    )
    vr = verify_execution(
        _cancel_buy_plan("RCEL", market="US", reservation_id="9453-1"),
        pre_parse=pre,
        post_parse=post,
        asof="2026-12-26",
    )
    assert vr.items[0].status == VerifyStatus.MISMATCH.value
    assert vr.items[0].detail == "buy reservation still open"


def test_cancel_buy_us_filled_status_is_mismatch():
    """9453 uploaded and RCEL BUY 체결완료 → MISMATCH."""
    pre = HtsParseResult(holdings=[_us_holding("RCEL", 37)])
    post = HtsParseResult(
        holdings=[_us_holding("RCEL", 37)],
        reservations=[_rcel_buy_reservation(status="체결완료", filled_qty=5.0)],
        loaded_reservation_markets=["US"],
    )
    vr = verify_execution(
        _cancel_buy_plan("RCEL", market="US", reservation_id="9453-1"),
        pre_parse=pre,
        post_parse=post,
        asof="2026-12-26",
    )
    assert vr.items[0].status == VerifyStatus.MISMATCH.value
    assert vr.items[0].detail == "buy reservation filled"


def test_cancel_buy_us_share_increase_is_mismatch():
    """9453 uploaded and RCEL share count increased → MISMATCH."""
    pre = HtsParseResult(holdings=[_us_holding("RCEL", 37)])
    post = HtsParseResult(
        holdings=[_us_holding("RCEL", 42)],
        reservations=[],
        loaded_reservation_markets=["US"],
    )
    vr = verify_execution(
        _cancel_buy_plan("RCEL", market="US", reservation_id="9453-1"),
        pre_parse=pre,
        post_parse=post,
        asof="2026-12-26",
    )
    assert vr.items[0].status == VerifyStatus.MISMATCH.value
    assert vr.items[0].detail == "buy reservation filled"


def test_cancel_buy_us_missing_9453_via_parse_is_missing():
    """2nd upload without 9453 must not pass a US cancel-buy."""
    fixtures = Path(__file__).resolve().parents[1] / "fixtures" / "hts"
    name_map = load_name_symbol_map(fixtures / "name_map.csv")
    post = parse_hts_bundle(
        HtsPaths(
            balance_0621=fixtures / "0621_balance.csv",
            cash_0655=fixtures / "0655_cash.csv",
            reserve_kr_0632=fixtures / "0632_reserve_kr.csv",
            reserve_us_9453=None,
        ),
        name_map,
        ignored_tickers=("2563",),
    )
    assert post.loaded_reservation_markets == ["KR"]
    assert "US" not in post.loaded_reservation_markets
    pre = HtsParseResult(holdings=[_us_holding("RCEL", 37)])
    vr = verify_execution(
        _cancel_buy_plan("RCEL", market="US", reservation_id="9453-1"),
        pre_parse=pre,
        post_parse=post,
        asof="2026-12-26",
    )
    assert vr.items[0].status == VerifyStatus.MISSING.value
    assert vr.items[0].detail == "no 9453 upload"
    assert vr.items[0].status != VerifyStatus.CANCELLED_OK.value


def test_cancel_buy_kr_removed_is_cancelled_ok():
    """0632 uploaded and domestic BUY reservation gone → CANCELLED_OK."""
    pre = HtsParseResult(holdings=[_kr_holding("001040.KS", 10)])
    post = HtsParseResult(
        holdings=[_kr_holding("001040.KS", 10)],
        reservations=[],
        loaded_reservation_markets=["KR"],
    )
    vr = verify_execution(
        _cancel_buy_plan("001040.KS", market="KR", reservation_id="K002"),
        pre_parse=pre,
        post_parse=post,
        asof="2026-12-26",
    )
    assert vr.items[0].status == VerifyStatus.CANCELLED_OK.value
    assert vr.items[0].detail == "buy reservation cancelled"


def test_cancel_buy_kr_still_open_is_mismatch():
    """0632 uploaded and domestic BUY still open → MISMATCH."""
    pre = HtsParseResult(holdings=[_kr_holding("001040.KS", 10)])
    post = HtsParseResult(
        holdings=[_kr_holding("001040.KS", 10)],
        reservations=[_kr_buy_reservation(status="접수완료")],
        loaded_reservation_markets=["KR"],
    )
    vr = verify_execution(
        _cancel_buy_plan("001040.KS", market="KR", reservation_id="K002"),
        pre_parse=pre,
        post_parse=post,
        asof="2026-12-26",
    )
    assert vr.items[0].status == VerifyStatus.MISMATCH.value
    assert vr.items[0].detail == "buy reservation still open"


def test_cancel_buy_kr_missing_0632_is_missing():
    """2nd upload without 0632 must not pass a KR cancel-buy."""
    pre = HtsParseResult(holdings=[_kr_holding("001040.KS", 10)])
    post = HtsParseResult(
        holdings=[_kr_holding("001040.KS", 10)],
        reservations=[],
        loaded_reservation_markets=["US"],
    )
    vr = verify_execution(
        _cancel_buy_plan("001040.KS", market="KR", reservation_id="K002"),
        pre_parse=pre,
        post_parse=post,
        asof="2026-12-26",
    )
    assert vr.items[0].status == VerifyStatus.MISSING.value
    assert vr.items[0].detail == "no 0632 upload"


def test_cancel_buy_legacy_reservations_infer_loaded_market():
    """Hand-built parse with empty loaded list infers market from reservation rows."""
    pre = HtsParseResult(holdings=[_us_holding("RCEL", 37)])
    post = HtsParseResult(
        holdings=[_us_holding("RCEL", 37)],
        reservations=[_rcel_buy_reservation(status="취소")],
    )
    vr = verify_execution(
        _cancel_buy_plan("RCEL", market="US", reservation_id="9453-1"),
        pre_parse=pre,
        post_parse=post,
        asof="2026-12-26",
    )
    assert vr.items[0].status == VerifyStatus.CANCELLED_OK.value


def test_cancel_buy_empty_plan_keeps_sell_buy_items():
    """Empty cancel_buy_reservations must not change sell/buy verify items."""
    holding = _kr_holding("003490.KS", 12)
    pre = HtsParseResult(holdings=[holding])
    post = HtsParseResult(holdings=[holding], reservations=[])
    plan = ExecutionPlan(
        scheduled_sells=[
            OrderIntent("003490.KS", "SELL", 0, "SCHEDULED", "EXIT_GATE"),
        ]
    )
    vr = verify_execution(plan, pre_parse=pre, post_parse=post)
    assert len(vr.items) == 1
    assert vr.items[0].category == "sell"
    assert vr.items[0].status == VerifyStatus.MISSING.value


def _kr_sell_res(ticker: str, target_date: str) -> ReservationOrder:
    return ReservationOrder(
        ticker=ticker,
        name=ticker,
        market="KR",
        side="SELL",
        qty=2.0,
        filled_qty=0.0,
        status="정상",
        reservation_id="k1",
        target_date=target_date,
        is_error=False,
    )


def test_verify_expired_kr_0632_after_close_is_missing_not_reserved_ok():
    """After KR close, a leftover 2026-12-28 0632 row must not count as reserved."""
    ticker = "035900.KQ"
    pre = HtsParseResult(holdings=[_kr_holding(ticker, 25)])
    post = HtsParseResult(
        holdings=[_kr_holding(ticker, 25)],
        reservations=[_kr_sell_res(ticker, "2026-12-28")],
        loaded_reservation_markets=["KR"],
    )
    plan = ExecutionPlan(
        scheduled_sells=[
            OrderIntent(ticker, "SELL", 2, "SCHEDULED", "SCHEDULED_LIQ", market="KR"),
        ]
    )
    vr = verify_execution(
        plan,
        pre_parse=pre,
        post_parse=post,
        asof="2026-12-28",
        market_asof={"KR": "2026-12-28", "US": "2026-12-25"},
    )
    assert vr.items[0].status == VerifyStatus.MISSING.value
    assert vr.items[0].status != VerifyStatus.RESERVED_OK.value


def test_verify_new_kr_0632_after_close_is_reserved_ok():
    ticker = "035900.KQ"
    pre = HtsParseResult(holdings=[_kr_holding(ticker, 25)])
    post = HtsParseResult(
        holdings=[_kr_holding(ticker, 25)],
        reservations=[_kr_sell_res(ticker, "2026-12-29")],
        loaded_reservation_markets=["KR"],
    )
    plan = ExecutionPlan(
        scheduled_sells=[
            OrderIntent(ticker, "SELL", 2, "SCHEDULED", "SCHEDULED_LIQ", market="KR"),
        ]
    )
    vr = verify_execution(
        plan,
        pre_parse=pre,
        post_parse=post,
        asof="2026-12-28",
        market_asof={"KR": "2026-12-28", "US": "2026-12-25"},
    )
    assert vr.items[0].status == VerifyStatus.RESERVED_OK.value


def test_build_plan_after_kr_close_does_not_net_expired_sell():
    intents = [
        OrderIntent("035900.KQ", "SELL", 2, "SCHEDULED", "SCHEDULED_LIQ", market="KR")
    ]
    plan = build_execution_plan(
        intents,
        PortfolioState(positions={}),
        existing_auto_orders=[],
        open_reservations=[_kr_sell_res("035900.KQ", "2026-12-28")],
        asof="2026-12-28",
        market_asof={"KR": "2026-12-28", "US": "2026-12-25"},
    )
    assert [i.ticker for i in plan.scheduled_sells] == ["035900.KQ"]
    live_plan = build_execution_plan(
        intents,
        PortfolioState(positions={}),
        existing_auto_orders=[],
        open_reservations=[_kr_sell_res("035900.KQ", "2026-12-29")],
        asof="2026-12-28",
        market_asof={"KR": "2026-12-28", "US": "2026-12-25"},
    )
    assert live_plan.scheduled_sells == []


def _live_buy_res(**kw) -> ReservationOrder:
    defaults = dict(
        ticker="RCEL",
        name="아비타 메디컬",
        market="US",
        side="BUY",
        qty=5.0,
        filled_qty=0.0,
        status="접수",
        reservation_id="B1",
        target_date="2026-12-31",
        is_error=False,
    )
    defaults.update(kw)
    return ReservationOrder(**defaults)


def _live_sell_res(**kw) -> ReservationOrder:
    defaults = dict(
        ticker="RRC",
        name="RRC",
        market="US",
        side="SELL",
        qty=15.0,
        filled_qty=0.0,
        status="접수완료",
        reservation_id="S1",
        target_date="2026-12-31",
        is_error=False,
    )
    defaults.update(kw)
    return ReservationOrder(**defaults)


def test_verify_market_buy_limit_price_type_is_mismatch():
    """Market buy instruction with 보통가 reservation must not pass as reserved."""
    pre = HtsParseResult(holdings=[])
    post = HtsParseResult(
        holdings=[],
        reservations=[_live_buy_res(price_type="보통가")],
        loaded_reservation_markets=["US"],
    )
    plan = ExecutionPlan(
        scheduled_buys=[
            OrderIntent("RCEL", "BUY", 5, "SCHEDULED", "NEW_ENTRY", market="US"),
        ]
    )
    item = verify_execution(plan, pre_parse=pre, post_parse=post, asof="2026-12-31").items[0]
    assert item.status == VerifyStatus.MISMATCH.value
    assert item.detail == "want 시장가, got 보통가"


def test_verify_market_sell_지정가_reservation_is_mismatch():
    pre = HtsParseResult(holdings=[_us_holding("RRC", 15)])
    post = HtsParseResult(
        holdings=[_us_holding("RRC", 15)],
        reservations=[_live_sell_res(price_type="지정가")],
        loaded_reservation_markets=["US"],
    )
    plan = ExecutionPlan(
        emergency_sells=[
            OrderIntent("RRC", "SELL", 15, "EMERGENCY", "EXIT_HARD_STOP", market="US"),
        ]
    )
    item = verify_execution(plan, pre_parse=pre, post_parse=post, asof="2026-12-31").items[0]
    assert item.status == VerifyStatus.MISMATCH.value
    assert item.detail == "want 시장가, got 지정가"


def test_verify_reservation_qty_mismatch_buy_and_sell():
    pre = HtsParseResult(holdings=[_us_holding("RRC", 15)])
    post_buy = HtsParseResult(
        holdings=[_us_holding("RRC", 15)],
        reservations=[_live_buy_res(qty=3.0, price_type="시장가")],
        loaded_reservation_markets=["US"],
    )
    buy_plan = ExecutionPlan(
        scheduled_buys=[
            OrderIntent("RCEL", "BUY", 5, "SCHEDULED", "NEW_ENTRY", market="US"),
        ]
    )
    buy_item = verify_execution(
        buy_plan, pre_parse=HtsParseResult(holdings=[]), post_parse=post_buy, asof="2026-12-31"
    ).items[0]
    assert buy_item.status == VerifyStatus.QTY_MISMATCH.value
    assert buy_item.detail == "expected 5 got reserved 3.0"

    post_sell = HtsParseResult(
        holdings=[_us_holding("RRC", 15)],
        reservations=[_live_sell_res(qty=10.0, price_type="시장가")],
        loaded_reservation_markets=["US"],
    )
    sell_plan = ExecutionPlan(
        emergency_sells=[
            OrderIntent("RRC", "SELL", 15, "EMERGENCY", "EXIT_HARD_STOP", market="US"),
        ]
    )
    sell_item = verify_execution(
        sell_plan, pre_parse=pre, post_parse=post_sell, asof="2026-12-31"
    ).items[0]
    assert sell_item.status == VerifyStatus.QTY_MISMATCH.value
    assert sell_item.detail == "expected 15 got reserved 10.0"


def test_verify_market_reservation_matching_qty_is_reserved_ok():
    pre = HtsParseResult(holdings=[])
    post = HtsParseResult(
        holdings=[],
        reservations=[_live_buy_res(price_type="시장가")],
        loaded_reservation_markets=["US"],
    )
    plan = ExecutionPlan(
        scheduled_buys=[
            OrderIntent("RCEL", "BUY", 5, "SCHEDULED", "NEW_ENTRY", market="US"),
        ]
    )
    item = verify_execution(plan, pre_parse=pre, post_parse=post, asof="2026-12-31").items[0]
    assert item.status == VerifyStatus.RESERVED_OK.value


def test_verify_legacy_empty_price_type_keeps_reserved_ok():
    """Hand-built reservations without price_type stay RESERVED_OK."""
    pre = HtsParseResult(holdings=[])
    post = HtsParseResult(
        holdings=[],
        reservations=[_live_buy_res()],
        loaded_reservation_markets=["US"],
    )
    plan = ExecutionPlan(
        scheduled_buys=[
            OrderIntent("RCEL", "BUY", 5, "SCHEDULED", "NEW_ENTRY", market="US"),
        ]
    )
    item = verify_execution(plan, pre_parse=pre, post_parse=post, asof="2026-12-31").items[0]
    assert item.status == VerifyStatus.RESERVED_OK.value
    assert _live_buy_res().price_type == ""


def test_verify_kr_limit_intent_does_not_force_market_price_type():
    """A KR limit instruction keeps the previous reserved-OK path."""
    ticker = "035900.KQ"
    pre = HtsParseResult(holdings=[_kr_holding(ticker, 25)])
    post = HtsParseResult(
        holdings=[_kr_holding(ticker, 25)],
        reservations=[
            _kr_sell_res(ticker, "2026-12-31"),
        ],
        loaded_reservation_markets=["KR"],
    )
    # _kr_sell_res has qty=2 and empty price_type; set a limit price on the intent.
    plan = ExecutionPlan(
        scheduled_sells=[
            OrderIntent(
                ticker,
                "SELL",
                2,
                "SCHEDULED",
                "SCHEDULED_LIQ",
                limit_price=12300.0,
                market="KR",
            ),
        ]
    )
    post.reservations[0] = ReservationOrder(
        ticker=ticker,
        name=ticker,
        market="KR",
        side="SELL",
        qty=2.0,
        filled_qty=0.0,
        status="정상",
        reservation_id="k1",
        target_date="2026-12-31",
        is_error=False,
        price_type="보통가",
    )
    item = verify_execution(
        plan,
        pre_parse=pre,
        post_parse=post,
        asof="2026-12-31",
        market_asof={"KR": "2026-12-30", "US": "2026-12-30"},
    ).items[0]
    assert item.status == VerifyStatus.RESERVED_OK.value


def _trail_auto(**kw) -> AutoWatchOrder:
    defaults = dict(
        ticker="VOO",
        name="VOO",
        market="US",
        side="SELL",
        status="감시중",
        qty=2.0,
        qty_is_pct=False,
        trigger_price=465.0,
        reg_no="U1",
        order_type="시장가",
        above_condition="미설정",
        trailing_stop="미설정",
    )
    defaults.update(kw)
    return AutoWatchOrder(**defaults)


def _trail_plan() -> ExecutionPlan:
    from strategy.models import TrailingAutoDiff

    return ExecutionPlan(
        trailing_auto_orders=[
            TrailingAutoDiff(
                ticker="VOO",
                action="REGISTER",
                market="US",
                target_trigger=465.0,
                target_qty=2,
            )
        ]
    )


def test_verify_auto_order_type_limit_is_mismatch():
    post = HtsParseResult(holdings=[], auto_orders=[_trail_auto(order_type="지정가")])
    item = verify_execution(_trail_plan(), pre_parse=HtsParseResult(), post_parse=post).items[0]
    assert item.status == VerifyStatus.MISMATCH.value
    assert item.detail == "want 시장가, got 지정가"


def test_verify_auto_above_condition_set_is_mismatch():
    post = HtsParseResult(holdings=[], auto_orders=[_trail_auto(above_condition="400000")])
    item = verify_execution(_trail_plan(), pre_parse=HtsParseResult(), post_parse=post).items[0]
    assert item.status == VerifyStatus.MISMATCH.value
    assert item.detail == "unexpected 이상조건=400000"


def test_verify_auto_trailing_stop_set_is_mismatch():
    post = HtsParseResult(holdings=[], auto_orders=[_trail_auto(trailing_stop="3%")])
    item = verify_execution(_trail_plan(), pre_parse=HtsParseResult(), post_parse=post).items[0]
    assert item.status == VerifyStatus.MISMATCH.value
    assert item.detail == "unexpected 트레일링스탑=3%"


def test_verify_auto_market_unset_conditions_is_ok():
    post = HtsParseResult(holdings=[], auto_orders=[_trail_auto()])
    item = verify_execution(_trail_plan(), pre_parse=HtsParseResult(), post_parse=post).items[0]
    assert item.status == VerifyStatus.AUTO_ORDER_OK.value


def _empty_state() -> PortfolioState:
    return PortfolioState()


def _auto_rp_ignored(amount: float, code: str = "USDRP838") -> list:
    return [
        {
            "name": "외화예탁금 자동매수형(RP)(USD)",
            "code": code,
            "reason": "rp",
            "eval_amount_krw": float(amount),
            "is_auto_rp": True,
        }
    ]


def _rp_parse(auto_rp: float, *, cash_0655: float = 0.0) -> HtsParseResult:
    auto = float(auto_rp)
    return HtsParseResult(
        holdings=[],
        available_cash_krw=float(cash_0655) + auto,
        auto_rp_cash_krw=auto,
        ignored_holdings=_auto_rp_ignored(auto) if auto else [],
    )


def _buy_intent(ticker: str = "NEW", tv: float = 5_000_000.0, qty: int = 10) -> OrderIntent:
    return OrderIntent(
        ticker=ticker,
        side="BUY",
        qty=qty,
        urgency="SCHEDULED",
        reason_code="NEW_ENTRY",
        target_value_krw=tv,
        market="US",
    )


def test_rp_sell_omitted_when_pure_cash_covers_buffered_buys():
    auto_rp = 2_000_000.0
    cash_0655 = 10_000_000.0
    plan = build_execution_plan(
        [_buy_intent(tv=5_000_000.0)],
        _empty_state(),
        [],
        available_cash_krw=cash_0655 + auto_rp,
        auto_rp_cash_krw=auto_rp,
        ignored_holdings=_auto_rp_ignored(auto_rp),
        fx_rate=1400.0,
    )
    assert plan.scheduled_buys
    assert plan.rp_sells == []


def test_rp_sell_equals_shortfall_when_rp_covers_buffer():
    auto_rp = 5_000_000.0
    cash_0655 = 1_000_000.0
    planned = 5_000_000.0
    plan = build_execution_plan(
        [_buy_intent(tv=planned)],
        _empty_state(),
        [],
        available_cash_krw=cash_0655 + auto_rp,
        auto_rp_cash_krw=auto_rp,
        ignored_holdings=_auto_rp_ignored(auto_rp),
        fx_rate=1400.0,
    )
    required = planned * 1.10
    shortfall = required - cash_0655
    assert len(plan.rp_sells) == 1
    intent = plan.rp_sells[0]
    assert intent.ticker == "USDRP838"
    assert intent.side == "SELL"
    assert intent.urgency == "EMERGENCY"
    assert intent.reason_code == "RP_LIQUIDATE"
    assert intent.market == "US"
    assert intent.target_value_krw == pytest.approx(shortfall)
    assert "estimated_usd=" in (intent.note or "")


def test_rp_sell_capped_at_auto_rp_balance():
    auto_rp = 1_000_000.0
    cash_0655 = 1_000_000.0
    plan = build_execution_plan(
        [_buy_intent(tv=5_000_000.0)],
        _empty_state(),
        [],
        available_cash_krw=cash_0655 + auto_rp,
        auto_rp_cash_krw=auto_rp,
        ignored_holdings=_auto_rp_ignored(auto_rp),
    )
    assert len(plan.rp_sells) == 1
    assert plan.rp_sells[0].target_value_krw == pytest.approx(auto_rp)
    assert plan.rp_sells[0].note == ""


def test_rp_sell_omitted_when_auto_rp_is_zero_or_missing():
    plan_zero = build_execution_plan(
        [_buy_intent(tv=5_000_000.0)],
        _empty_state(),
        [],
        available_cash_krw=1_000_000.0,
        auto_rp_cash_krw=0.0,
        ignored_holdings=[],
    )
    assert plan_zero.rp_sells == []
    plan_missing = build_execution_plan(
        [_buy_intent(tv=5_000_000.0)],
        _empty_state(),
        [],
        available_cash_krw=1_000_000.0,
    )
    assert plan_missing.rp_sells == []


def test_rp_sell_from_open_buy_reservation_without_scheduled_buys():
    auto_rp = 3_000_000.0
    cash_0655 = 500_000.0
    reservation = ReservationOrder(
        ticker="PRCT",
        name="PRCT",
        market="US",
        side="BUY",
        qty=10.0,
        filled_qty=0.0,
        status="정상",
        reservation_id="9615",
        target_date="2026-12-31",
        is_error=False,
        raw={"예약단가": "100.0", "원화주문금액": "0"},
    )
    plan = build_execution_plan(
        [],
        _empty_state(),
        [],
        open_reservations=[reservation],
        asof="2026-12-31",
        available_cash_krw=cash_0655 + auto_rp,
        auto_rp_cash_krw=auto_rp,
        ignored_holdings=_auto_rp_ignored(auto_rp),
        fx_rate=1400.0,
    )
    open_krw = 10.0 * 100.0 * 1400.0
    required = open_krw * 1.10
    shortfall = required - cash_0655
    assert plan.scheduled_buys == []
    assert len(plan.rp_sells) == 1
    assert plan.rp_sells[0].target_value_krw == pytest.approx(min(shortfall, auto_rp))


def test_cancel_buy_reservations_excluded_from_open_buy_krw():
    auto_rp = 5_000_000.0
    cash_0655 = 100_000.0
    reservation = _rcel_buy_reservation(
        qty=10.0,
        raw={"원화주문금액": "4,000,000", "예약단가": "0"},
        target_date="2026-12-31",
    )
    plan = build_execution_plan(
        [OrderIntent("RCEL", "SELL", 10, "EMERGENCY", "EXIT_HARD_STOP", market="US")],
        _held_state(),
        [],
        open_reservations=[reservation],
        asof="2026-12-31",
        available_cash_krw=cash_0655 + auto_rp,
        auto_rp_cash_krw=auto_rp,
        ignored_holdings=_auto_rp_ignored(auto_rp),
    )
    assert [row["ticker"] for row in plan.cancel_buy_reservations] == ["RCEL"]
    # Cancelled live buy is not counted, and there is no remaining buy notional.
    assert plan.rp_sells == []


def test_rp_sell_recomputed_when_scheduled_buy_changes():
    auto_rp = 5_000_000.0
    cash_0655 = 1_000_000.0
    first = build_execution_plan(
        [_buy_intent("AAA", tv=5_000_000.0)],
        _empty_state(),
        [],
        available_cash_krw=cash_0655 + auto_rp,
        auto_rp_cash_krw=auto_rp,
        ignored_holdings=_auto_rp_ignored(auto_rp),
        fx_rate=1400.0,
    )
    second = build_execution_plan(
        [_buy_intent("BBB", tv=2_000_000.0)],
        _empty_state(),
        [],
        available_cash_krw=cash_0655 + auto_rp,
        auto_rp_cash_krw=auto_rp,
        ignored_holdings=_auto_rp_ignored(auto_rp),
        fx_rate=1400.0,
    )
    assert first.rp_sells[0].target_value_krw == pytest.approx(5_000_000.0 * 1.10 - cash_0655)
    # 2.2m required vs 1.0m pure cash → 1.2m shortfall
    assert second.rp_sells[0].target_value_krw == pytest.approx(2_000_000.0 * 1.10 - cash_0655)
    assert first.rp_sells[0].target_value_krw != second.rp_sells[0].target_value_krw


def test_verify_rp_sell_executed_partial_and_unchanged():
    sell_krw = 1_000_000.0
    plan = ExecutionPlan(
        rp_sells=[
            OrderIntent(
                "USDRP838",
                "SELL",
                0,
                "EMERGENCY",
                "RP_LIQUIDATE",
                target_value_krw=sell_krw,
                market="US",
            )
        ]
    )
    pre = _rp_parse(2_000_000.0, cash_0655=1_000_000.0)
    executed = verify_execution(
        plan, pre_parse=pre, post_parse=_rp_parse(1_000_000.0, cash_0655=2_000_000.0)
    )
    assert executed.items[0].category == "rp_sell"
    assert executed.items[0].status == VerifyStatus.EXECUTED.value

    full_gone = verify_execution(plan, pre_parse=pre, post_parse=_rp_parse(0.0, cash_0655=3_000_000.0))
    assert full_gone.items[0].status == VerifyStatus.EXECUTED.value

    partial = verify_execution(
        plan, pre_parse=pre, post_parse=_rp_parse(1_800_000.0, cash_0655=1_200_000.0)
    )
    assert partial.items[0].status == VerifyStatus.QTY_MISMATCH.value
    assert "expected ~1,000,000 KRW, dropped 200,000 KRW" in partial.items[0].detail

    unchanged = verify_execution(
        plan, pre_parse=pre, post_parse=_rp_parse(2_000_000.0, cash_0655=1_000_000.0)
    )
    assert unchanged.items[0].status == VerifyStatus.MISSING.value
    assert unchanged.items[0].detail == "RP balance unchanged"


def test_verify_rp_sell_uses_pre_auto_rp_fallback_after_refresh():
    sell_krw = 1_000_000.0
    plan = ExecutionPlan(
        rp_sells=[
            OrderIntent(
                "USDRP838",
                "SELL",
                0,
                "EMERGENCY",
                "RP_LIQUIDATE",
                target_value_krw=sell_krw,
                market="US",
            )
        ]
    )
    qty_only = HtsParseResult(holdings=[])
    post = _rp_parse(1_000_000.0)
    vr = verify_execution(
        plan,
        pre_parse=qty_only,
        post_parse=post,
        pre_auto_rp_cash_krw=2_000_000.0,
    )
    assert vr.items[0].status == VerifyStatus.EXECUTED.value


def test_execution_plan_rp_sells_roundtrip_and_old_session_json():
    plan = build_execution_plan(
        [_buy_intent(tv=5_000_000.0)],
        _empty_state(),
        [],
        available_cash_krw=1_000_000.0 + 5_000_000.0,
        auto_rp_cash_krw=5_000_000.0,
        ignored_holdings=_auto_rp_ignored(5_000_000.0),
        fx_rate=1400.0,
    )
    raw = plan.to_dict()
    assert "rp_sells" in raw
    assert raw["rp_sells"][0]["reason_code"] == "RP_LIQUIDATE"

    from app import _plan_from_dict

    old = {
        "emergency_sells": [],
        "scheduled_sells": [],
        "scheduled_buys": [],
        "trailing_auto_orders": [],
        "cancel_buy_reservations": [],
    }
    loaded = _plan_from_dict(old)
    assert loaded is not None
    assert loaded.rp_sells == []

    roundtrip = _plan_from_dict(raw)
    assert roundtrip is not None
    assert roundtrip.rp_sells[0].ticker == "USDRP838"
    assert roundtrip.rp_sells[0].target_value_krw == pytest.approx(
        plan.rp_sells[0].target_value_krw
    )


def test_execution_plan_old_session_without_cancel_sell_key():
    from app import _plan_from_dict

    loaded = _plan_from_dict(
        {
            "emergency_sells": [],
            "scheduled_sells": [],
            "scheduled_buys": [],
            "trailing_auto_orders": [],
            "cancel_buy_reservations": [],
        }
    )
    assert loaded is not None
    assert loaded.cancel_sell_reservations == []


def test_verify_buy_cancel_ok_when_only_new_market_reservation_remains():
    pre = HtsParseResult(holdings=[])
    post = HtsParseResult(
        holdings=[],
        reservations=[_live_buy_res(reservation_id="B2", price_type="시장가")],
        loaded_reservation_markets=["US"],
    )
    plan = ExecutionPlan(
        scheduled_buys=[
            OrderIntent("RCEL", "BUY", 5, "SCHEDULED", "NEW_ENTRY", market="US"),
        ],
        cancel_buy_reservations=[
            {
                "ticker": "RCEL",
                "market": "US",
                "side": "BUY",
                "qty": 5,
                "reservation_id": "B1",
                "reason": "WRONG_PRICE_TYPE",
                "reason_code": "WRONG_PRICE_TYPE",
            }
        ],
    )
    items = verify_execution(plan, pre_parse=pre, post_parse=post, asof="2026-12-31").items
    cancel = next(i for i in items if i.category == "cancel_buy")
    buy = next(i for i in items if i.category == "buy")
    assert cancel.status == VerifyStatus.CANCELLED_OK.value
    assert buy.status == VerifyStatus.RESERVED_OK.value


def test_verify_sell_cancel_ok_when_only_new_market_reservation_remains():
    pre = HtsParseResult(holdings=[_us_holding("RRC", 15)])
    post = HtsParseResult(
        holdings=[_us_holding("RRC", 15)],
        reservations=[_live_sell_res(reservation_id="S2", price_type="시장가")],
        loaded_reservation_markets=["US"],
    )
    plan = ExecutionPlan(
        emergency_sells=[
            OrderIntent("RRC", "SELL", 15, "EMERGENCY", "EXIT_HARD_STOP", market="US"),
        ],
        cancel_sell_reservations=[
            {
                "ticker": "RRC",
                "market": "US",
                "side": "SELL",
                "qty": 15,
                "reservation_id": "S1",
                "reason": "WRONG_PRICE_TYPE",
                "reason_code": "WRONG_PRICE_TYPE",
            }
        ],
    )
    items = verify_execution(plan, pre_parse=pre, post_parse=post, asof="2026-12-31").items
    cancel = next(i for i in items if i.category == "cancel_sell")
    sell = next(i for i in items if i.category == "sell")
    assert cancel.status == VerifyStatus.CANCELLED_OK.value
    assert sell.status == VerifyStatus.RESERVED_OK.value
