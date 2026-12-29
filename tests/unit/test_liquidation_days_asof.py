"""Liquidation day counting: same-day recall, market as-of, live SELL reservation."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from strategy.decision_engine import run_daily_decision
from strategy.models import (
    OutReason,
    PortfolioState,
    PositionState,
    ReasonCode,
    ReservationOrder,
    SlotStatus,
)
from strategy.rules import ChampionRules
from strategy.state_reconciler import load_portfolio_state


def _snap(rows: dict) -> pd.DataFrame:
    return pd.DataFrame.from_dict(rows, orient="index")


def _hold_row(**kw) -> dict:
    row = {
        "FMS": 1.0,
        "Tradeable": True,
        "Close": 100.0,
        "Low": 99.0,
        "MED3": 100.0,
        "Close_KRW": 100.0,
        "EMA20": 100.0,
        "EMA50": 100.0,
        "R_1M": -0.2,
    }
    row.update(kw)
    return row


def _out_pos(ticker: str, *, market: str = "US", **kw) -> PositionState:
    defaults = dict(
        ticker=ticker,
        name=ticker,
        market=market,
        slot_status=SlotStatus.OUT.value,
        out_reason=OutReason.SELL_TREND.value,
        shares=100,
        avg_price=100.0,
        cost_basis_krw=2_000_000.0,
        highest_3d_median=100.0,
        liquidation_start_date="2026-12-15",
        liquidation_start_shares=100,
        liquidation_start_val_krw=2_000_000.0,
        liquidation_days_passed=0,
        last_liq_asof=None,
    )
    defaults.update(kw)
    return PositionState(**defaults)


def _sell_qty(res, ticker: str) -> int:
    sells = [i for i in res.intents if i.ticker == ticker and i.side == "SELL"]
    return int(sells[0].qty) if sells else 0


def test_same_market_asof_three_confirms_increment_once():
    rules = ChampionRules(liquidation_days=20)
    state = PortfolioState(positions={"AAA": _out_pos("AAA")})
    snap = _snap({"AAA": _hold_row()})
    kwargs = dict(
        equity_krw=100_000_000,
        available_cash_krw=50_000_000,
        snapshot_df=snap,
        gates={"US": "NORMAL"},
        rejected_tickers=[],
        rules=rules,
        asof="2026-12-25",
        market_asof={"US": "2026-12-24", "KR": "2026-12-24"},
    )
    res1 = run_daily_decision(state, **kwargs)
    assert res1.next_state.positions["AAA"].liquidation_days_passed == 1
    assert res1.next_state.positions["AAA"].last_liq_asof == "2026-12-24"
    res2 = run_daily_decision(res1.next_state, **kwargs)
    res3 = run_daily_decision(res2.next_state, **kwargs)
    assert res3.next_state.positions["AAA"].liquidation_days_passed == 1
    assert res3.next_state.positions["AAA"].last_liq_asof == "2026-12-24"
    assert _sell_qty(res3, "AAA") == 5


def test_kr_asof_advances_us_asof_does_not():
    rules = ChampionRules(liquidation_days=20)
    state = PortfolioState(
        positions={
            "005930.KS": _out_pos(
                "005930.KS",
                market="KR",
                liquidation_days_passed=3,
                last_liq_asof="2026-12-23",
            ),
            "AAA": _out_pos(
                "AAA",
                market="US",
                liquidation_days_passed=3,
                last_liq_asof="2026-12-24",
            ),
        }
    )
    snap = _snap(
        {
            "005930.KS": _hold_row(Close_KRW=100.0),
            "AAA": _hold_row(),
        }
    )
    res = run_daily_decision(
        state,
        100_000_000,
        50_000_000,
        snap,
        {"US": "NORMAL", "KR": "NORMAL"},
        [],
        rules=rules,
        asof="2026-12-25",
        market_asof={"KR": "2026-12-24", "US": "2026-12-24"},
    )
    assert res.next_state.positions["005930.KS"].liquidation_days_passed == 4
    assert res.next_state.positions["005930.KS"].last_liq_asof == "2026-12-24"
    assert res.next_state.positions["AAA"].liquidation_days_passed == 3
    assert res.next_state.positions["AAA"].last_liq_asof == "2026-12-24"


def test_live_sell_reservation_does_not_increment():
    rules = ChampionRules(liquidation_days=20)
    state = PortfolioState(
        positions={
            "293490.KQ": _out_pos(
                "293490.KQ",
                market="KR",
                shares=108,
                liquidation_start_shares=156,
                liquidation_start_val_krw=1_689_480.0,
                liquidation_days_passed=15,
                last_liq_asof="2026-12-23",
            )
        }
    )
    snap = _snap({"293490.KQ": _hold_row(Close_KRW=10_000.0, Close=10_000.0)})
    reserved = ReservationOrder(
        ticker="293490.KQ",
        name="카카오게임즈",
        market="KR",
        side="SELL",
        qty=8.0,
        filled_qty=0.0,
        status="정상",
        reservation_id="r1",
        target_date="2026-12-28",
        is_error=False,
    )
    res = run_daily_decision(
        state,
        100_000_000,
        50_000_000,
        snap,
        {"KR": "NORMAL", "US": "NORMAL"},
        [],
        rules=rules,
        asof="2026-12-25",
        market_asof={"KR": "2026-12-24", "US": "2026-12-24"},
        open_reservations=[reserved],
    )
    pos = res.next_state.positions["293490.KQ"]
    assert pos.liquidation_days_passed == 15
    assert pos.last_liq_asof == "2026-12-23"


def test_expired_kr_sell_reservation_after_close_advances_days():
    """After KR close, a same-day 0632 window must not freeze liquidation days."""
    rules = ChampionRules(liquidation_days=20)
    state = PortfolioState(
        positions={
            "293490.KQ": _out_pos(
                "293490.KQ",
                market="KR",
                shares=108,
                liquidation_start_shares=156,
                liquidation_start_val_krw=1_689_480.0,
                liquidation_days_passed=15,
                last_liq_asof="2026-12-24",
            )
        }
    )
    snap = _snap({"293490.KQ": _hold_row(Close_KRW=10_000.0, Close=10_000.0)})
    expired = ReservationOrder(
        ticker="293490.KQ",
        name="카카오게임즈",
        market="KR",
        side="SELL",
        qty=8.0,
        filled_qty=0.0,
        status="정상",
        reservation_id="r1",
        target_date="2026-12-28",
        is_error=False,
    )
    res = run_daily_decision(
        state,
        100_000_000,
        50_000_000,
        snap,
        {"KR": "NORMAL", "US": "NORMAL"},
        [],
        rules=rules,
        asof="2026-12-28",
        market_asof={"KR": "2026-12-28", "US": "2026-12-25"},
        reservation_market_asof={"KR": "2026-12-28", "US": "2026-12-25"},
        open_reservations=[expired],
    )
    pos = res.next_state.positions["293490.KQ"]
    assert pos.liquidation_days_passed == 16
    assert pos.last_liq_asof == "2026-12-28"
    assert _sell_qty(res, "293490.KQ") > 0


def test_next_day_kr_sell_reservation_still_freezes_days_after_close():
    rules = ChampionRules(liquidation_days=20)
    state = PortfolioState(
        positions={
            "293490.KQ": _out_pos(
                "293490.KQ",
                market="KR",
                shares=108,
                liquidation_start_shares=156,
                liquidation_start_val_krw=1_689_480.0,
                liquidation_days_passed=15,
                last_liq_asof="2026-12-24",
            )
        }
    )
    snap = _snap({"293490.KQ": _hold_row(Close_KRW=10_000.0, Close=10_000.0)})
    live = ReservationOrder(
        ticker="293490.KQ",
        name="카카오게임즈",
        market="KR",
        side="SELL",
        qty=8.0,
        filled_qty=0.0,
        status="정상",
        reservation_id="r2",
        target_date="2026-12-29",
        is_error=False,
    )
    res = run_daily_decision(
        state,
        100_000_000,
        50_000_000,
        snap,
        {"KR": "NORMAL", "US": "NORMAL"},
        [],
        rules=rules,
        asof="2026-12-28",
        market_asof={"KR": "2026-12-28", "US": "2026-12-25"},
        reservation_market_asof={"KR": "2026-12-28", "US": "2026-12-25"},
        open_reservations=[live],
    )
    pos = res.next_state.positions["293490.KQ"]
    assert pos.liquidation_days_passed == 15
    assert pos.last_liq_asof == "2026-12-24"


def test_day18_confirm_then_same_asof_recall_stays_slice():
    rules = ChampionRules(liquidation_days=20)
    state = PortfolioState(
        positions={
            "AAA": _out_pos(
                "AAA",
                shares=100,
                liquidation_start_shares=100,
                liquidation_days_passed=18,
                last_liq_asof="2026-12-23",
            )
        }
    )
    snap = _snap({"AAA": _hold_row()})
    kwargs = dict(
        equity_krw=100_000_000,
        available_cash_krw=50_000_000,
        snapshot_df=snap,
        gates={"US": "NORMAL"},
        rejected_tickers=[],
        rules=rules,
        asof="2026-12-25",
        market_asof={"US": "2026-12-24", "KR": "2026-12-24"},
    )
    first = run_daily_decision(state, **kwargs)
    assert first.next_state.positions["AAA"].liquidation_days_passed == 19
    assert _sell_qty(first, "AAA") == 5
    recall = run_daily_decision(first.next_state, **kwargs)
    assert recall.next_state.positions["AAA"].liquidation_days_passed == 19
    assert _sell_qty(recall, "AAA") == 5
    assert _sell_qty(recall, "AAA") != 100


def test_readmit_resets_last_liq_asof():
    rules = ChampionRules(liquidation_days=20)
    state = PortfolioState(
        positions={
            "AAA": _out_pos(
                "AAA",
                shares=10,
                liquidation_start_shares=10,
                liquidation_start_val_krw=2_000_000.0,
                liquidation_days_passed=4,
                last_liq_asof="2026-12-23",
                cost_basis_krw=1_000.0,
            )
        }
    )
    snap = _snap(
        {
            "AAA": _hold_row(
                FMS=9.0,
                Close=100.0,
                Low=99.0,
                MED3=100.0,
                EMA20=90.0,
                EMA50=80.0,
                R_1M=0.2,
            )
        }
    )
    res = run_daily_decision(
        state,
        100_000_000,
        50_000_000,
        snap,
        {"US": "NORMAL"},
        [],
        rules=rules,
        asof="2026-12-25",
        market_asof={"US": "2026-12-24"},
    )
    pos = res.next_state.positions["AAA"]
    assert res.reason_by_ticker.get("AAA") == ReasonCode.READMIT.value
    assert pos.slot_status == SlotStatus.IN.value
    assert pos.liquidation_days_passed == 0
    assert pos.last_liq_asof is None


def test_old_json_without_last_liq_asof_loads_as_none(tmp_path: Path):
    raw = {
        "asof": "2026-12-25",
        "positions": {
            "JEPI": {
                "ticker": "JEPI",
                "name": "JEPI",
                "market": "US",
                "slot_status": "OUT",
                "out_reason": "SELL_TREND",
                "shares": 105,
                "liquidation_start_shares": 185,
                "liquidation_days_passed": 22,
            }
        },
        "meta": {},
    }
    path = tmp_path / "portfolio_state.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    loaded = load_portfolio_state(path)
    assert loaded.positions["JEPI"].last_liq_asof is None
    assert loaded.positions["JEPI"].liquidation_days_passed == 22


def test_new_out_resets_last_liq_asof():
    state = PortfolioState(
        positions={
            "AAA": PositionState(
                ticker="AAA",
                market="US",
                slot_status=SlotStatus.IN.value,
                shares=20,
                avg_price=50.0,
                cost_basis_krw=1000.0,
                highest_3d_median=50.0,
                last_liq_asof="2026-12-01",
            )
        }
    )
    snap = _snap(
        {
            "AAA": _hold_row(
                FMS=1.2,
                Close=55.0,
                Low=54.0,
                MED3=54.5,
                Close_KRW=55.0,
                EMA20=56.0,
                EMA50=57.0,
                R_1M=-0.05,
            )
        }
    )
    res = run_daily_decision(
        state,
        100_000_000,
        50_000_000,
        snap,
        {"US": "NORMAL"},
        [],
        asof="2026-12-25",
        market_asof={"US": "2026-12-24"},
    )
    pos = res.next_state.positions["AAA"]
    assert pos.out_reason == OutReason.SELL_TREND.value
    # Step 5 counts the first slice on the new OUT day.
    assert pos.liquidation_days_passed == 1
    assert pos.last_liq_asof == "2026-12-24"
