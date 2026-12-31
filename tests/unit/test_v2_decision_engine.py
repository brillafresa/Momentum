"""BTM Steps 1–5 parity tests for strategy.decision_engine."""

from __future__ import annotations

import math

import pandas as pd
import pytest

from strategy.decision_engine import run_daily_decision
from strategy.models import (
    BUY_PRICE_CAP_SLACK_KRW,
    OutReason,
    PortfolioState,
    PositionState,
    ReasonCode,
    SlotStatus,
)
from strategy.rules import ChampionRules


def _snap(rows: dict) -> pd.DataFrame:
    return pd.DataFrame.from_dict(rows, orient="index")


def _pos(ticker: str, **kw) -> PositionState:
    defaults = dict(
        ticker=ticker,
        market="US",
        slot_status=SlotStatus.IN.value,
        shares=10,
        avg_price=100.0,
        cost_basis_krw=1000.0,
        highest_3d_median=100.0,
    )
    defaults.update(kw)
    return PositionState(**defaults)


def test_hard_stop_full_sell_frees_slot():
    state = PortfolioState(positions={"AAA": _pos("AAA", avg_price=100.0, shares=10)})
    snap = _snap(
        {
            "AAA": {
                "FMS": 8.0,
                "Tradeable": True,
                "Close": 87.0,  # <= 88
                "Low": 86.0,
                "MED3": 90.0,
                "Close_KRW": 87.0,
                "EMA20": 95.0,
                "EMA50": 100.0,
                "R_1M": -0.1,
            }
        }
    )
    res = run_daily_decision(
        state, 100_000_000, 50_000_000, snap, {"US": "NORMAL", "KR": "NORMAL"}, [], asof="2026-12-12"
    )
    sells = [i for i in res.intents if i.side == "SELL" and i.ticker == "AAA"]
    assert len(sells) == 1
    assert sells[0].qty == 10
    assert sells[0].urgency == "EMERGENCY"
    assert "AAA" not in res.next_state.positions
    assert res.reason_by_ticker["AAA"] == ReasonCode.EXIT_HARD_STOP.value


def test_trailing_fire_sets_lock_and_qty_ceil_40pct():
    state = PortfolioState(
        positions={
            "AAA": _pos(
                "AAA",
                shares=10,
                avg_price=100.0,
                highest_3d_median=120.0,  # armed
                trailing_armed=True,
                trailing_sold=False,
            )
        }
    )
    # Low <= 120*0.93=111.6
    snap = _snap(
        {
            "AAA": {
                "FMS": 8.0,
                "Tradeable": True,
                "Close": 112.0,
                "Low": 110.0,
                "MED3": 115.0,
                "Close_KRW": 112.0,
                "EMA20": 110.0,
                "EMA50": 105.0,
                "R_1M": 0.05,
            }
        }
    )
    res = run_daily_decision(
        state, 100_000_000, 50_000_000, snap, {"US": "NORMAL"}, [], asof="2026-12-12"
    )
    sells = [i for i in res.intents if i.ticker == "AAA" and i.side == "SELL"]
    assert sells and sells[0].qty == 4  # ceil(10*0.40)=4
    assert res.next_state.positions["AAA"].trailing_sold is True
    # subsequent day: trailing lock blocks buys
    state2 = res.next_state
    snap2 = _snap(
        {
            "AAA": {
                "FMS": 8.0,
                "Tradeable": True,
                "Close": 115.0,
                "Low": 114.0,
                "MED3": 116.0,
                "Close_KRW": 115.0,
                "EMA20": 110.0,
                "EMA50": 105.0,
                "R_1M": 0.05,
            }
        }
    )
    res2 = run_daily_decision(
        state2, 100_000_000, 50_000_000, snap2, {"US": "NORMAL"}, [], asof="2026-12-13"
    )
    buys = [i for i in res2.intents if i.ticker == "AAA" and i.side == "BUY"]
    assert buys == []
    assert res2.reason_by_ticker.get("AAA") == ReasonCode.BLOCK_TRAILING_LOCK.value


def test_trend_exit_fms_lt_1_5():
    # HWM below activation so trailing does not fire before trend exit
    state = PortfolioState(
        positions={
            "AAA": _pos(
                "AAA",
                shares=20,
                avg_price=50.0,
                highest_3d_median=50.0,
            )
        }
    )
    snap = _snap(
        {
            "AAA": {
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
        }
    )
    res = run_daily_decision(
        state, 100_000_000, 50_000_000, snap, {"US": "NORMAL"}, [], asof="2026-12-12"
    )
    pos = res.next_state.positions["AAA"]
    assert pos.slot_status == SlotStatus.OUT.value
    assert pos.out_reason == OutReason.SELL_TREND.value
    assert pos.liquidation_start_shares == 20
    sells = [i for i in res.intents if i.ticker == "AAA" and i.side == "SELL"]
    assert sells


def test_plus_90k_one_share_exception():
    # Close_KRW = unclamped + 90k → qty 1 allowed; above that blocked
    equity = 100_000_000.0
    rules = ChampionRules()
    # high tier floor 900k
    unclamped = 900_000.0
    close_ok = unclamped + BUY_PRICE_CAP_SLACK_KRW  # exactly at cap
    state = PortfolioState(
        positions={"AAA": _pos("AAA", shares=1, avg_price=10.0, cost_basis_krw=10.0)}
    )
    snap = _snap(
        {
            "AAA": {
                "FMS": 8.0,
                "Tradeable": True,
                "Close": close_ok,
                "Low": close_ok - 1,
                "MED3": close_ok,
                "Close_KRW": close_ok,
                "EMA20": close_ok,
                "EMA50": close_ok,
                "R_1M": 0.1,
            }
        }
    )
    res = run_daily_decision(
        state, equity, 50_000_000, snap, {"US": "NORMAL"}, [], rules=rules, asof="2026-12-12"
    )
    buys = [i for i in res.intents if i.ticker == "AAA" and i.side == "BUY"]
    assert len(buys) == 1 and buys[0].qty == 1

    snap_bad = snap.copy()
    snap_bad.loc["AAA", "Close_KRW"] = close_ok + 1
    snap_bad.loc["AAA", "Close"] = close_ok + 1
    res_bad = run_daily_decision(
        state, equity, 50_000_000, snap_bad, {"US": "NORMAL"}, [], rules=rules, asof="2026-12-12"
    )
    buys_bad = [i for i in res_bad.intents if i.ticker == "AAA" and i.side == "BUY"]
    assert buys_bad == []
    assert res_bad.reason_by_ticker["AAA"] == ReasonCode.BLOCK_PRICE_CAP.value


def test_reject_cascade_skips_and_fills_next():
    # Empty portfolio, two candidates; reject top → take second
    state = PortfolioState()
    snap = _snap(
        {
            "TOP": {
                "FMS": 9.0,
                "Tradeable": True,
                "Close": 50.0,
                "Low": 49.0,
                "MED3": 50.0,
                "Close_KRW": 50.0,
                "EMA20": 48.0,
                "EMA50": 47.0,
                "R_1M": 0.2,
            },
            "NXT": {
                "FMS": 8.0,
                "Tradeable": True,
                "Close": 40.0,
                "Low": 39.0,
                "MED3": 40.0,
                "Close_KRW": 40.0,
                "EMA20": 38.0,
                "EMA50": 37.0,
                "R_1M": 0.15,
            },
        }
    )
    res = run_daily_decision(
        state,
        100_000_000,
        50_000_000,
        snap,
        {"US": "NORMAL"},
        rejected_tickers=["TOP"],
        asof="2026-12-12",
    )
    assert res.reason_by_ticker.get("TOP") == ReasonCode.HUMAN_REJECTED.value
    buys = [i.ticker for i in res.intents if i.side == "BUY"]
    assert "NXT" in buys
    assert "TOP" not in buys


def test_force_liq_then_entry2():
    # Full slots (max_positions=2 for test) + cash short forces G1 then entry2
    rules = ChampionRules(max_positions=2)
    state = PortfolioState(
        positions={
            "WEAK": _pos(
                "WEAK",
                shares=100,
                avg_price=10.0,
                cost_basis_krw=1000.0,
                market="US",
                highest_3d_median=10.0,  # not trail-armed
            ),
            "HOLD": _pos(
                "HOLD",
                shares=10,
                avg_price=100.0,
                cost_basis_krw=1000.0,
                market="US",
                highest_3d_median=100.0,
            ),
        }
    )
    snap = _snap(
        {
            "WEAK": {
                "FMS": 5.0,
                "Tradeable": True,
                "Close": 9.0,  # below midpoint of ema20/50
                "Low": 8.5,
                "MED3": 9.0,
                "Close_KRW": 9.0,
                "EMA20": 12.0,
                "EMA50": 14.0,
                "R_1M": -0.3,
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
            "NEW": {
                "FMS": 9.0,
                "Tradeable": True,
                "Close": 30.0,
                "Low": 29.0,
                "MED3": 30.0,
                "Close_KRW": 30.0,
                "EMA20": 28.0,
                "EMA50": 27.0,
                "R_1M": 0.25,
            },
        }
    )
    # tiny cash → force
    res = run_daily_decision(
        state,
        equity_krw=100_000_000,
        available_cash_krw=0.0,
        snapshot_df=snap,
        gates={"US": "NORMAL"},
        rejected_tickers=[],
        rules=rules,
        asof="2026-12-12",
    )
    assert res.next_state.positions["WEAK"].out_reason == OutReason.SELL_FORCE.value
    buys = [i.ticker for i in res.intents if i.side == "BUY"]
    assert "NEW" in buys


def test_20d_liquidation_pacing():
    rules = ChampionRules(liquidation_days=20)
    state = PortfolioState(
        positions={
            "AAA": _pos(
                "AAA",
                shares=100,
                avg_price=100.0,
                cost_basis_krw=2_000_000.0,
                slot_status=SlotStatus.OUT.value,
                out_reason=OutReason.SELL_TREND.value,
                liquidation_start_shares=100,
                liquidation_start_val_krw=2_000_000.0,
                liquidation_days_passed=0,
            )
        }
    )
    snap = _snap(
        {
            "AAA": {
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
        }
    )
    res = run_daily_decision(
        state, 100_000_000, 50_000_000, snap, {"US": "NORMAL"}, [], rules=rules, asof="d1"
    )
    sells = [i for i in res.intents if i.ticker == "AAA" and i.side == "SELL"]
    assert sells and sells[0].qty == 5  # ceil(100/20)=5
    assert res.next_state.positions["AAA"].liquidation_days_passed == 1

    # day 20 → all remaining
    state20 = res.next_state
    state20.positions["AAA"].liquidation_days_passed = 19
    state20.positions["AAA"].shares = 10
    res20 = run_daily_decision(
        state20, 100_000_000, 50_000_000, snap, {"US": "NORMAL"}, [], rules=rules, asof="d20"
    )
    sells20 = [i for i in res20.intents if i.ticker == "AAA" and i.side == "SELL"]
    assert sells20 and sells20[0].qty == 10


def test_hk_excluded_from_entry():
    state = PortfolioState()
    snap = _snap(
        {
            "0700.HK": {
                "FMS": 9.5,
                "Tradeable": True,
                "Close": 10.0,
                "Low": 9.5,
                "MED3": 10.0,
                "Close_KRW": 18000.0,
                "EMA20": 9.0,
                "EMA50": 8.0,
                "R_1M": 0.3,
            }
        }
    )
    res = run_daily_decision(
        state, 100_000_000, 50_000_000, snap, {"US": "NORMAL", "KR": "NORMAL"}, [], asof="d"
    )
    assert not any(i.ticker == "0700.HK" for i in res.intents if i.side == "BUY")


def test_buy_gate_resumes_after_prolonged_brake_zero():
    """BRAKE_ZERO blocks buys; lifting to NORMAL must emit buys again (no sticky off)."""
    state = PortfolioState(
        positions={
            "AAA": _pos(
                "AAA",
                shares=10,
                avg_price=100.0,
                cost_basis_krw=1000.0,
                highest_3d_median=100.0,
            )
        }
    )
    snap = _snap(
        {
            "AAA": {
                "FMS": 9.0,
                "Tradeable": True,
                "Close": 100.0,
                "Low": 99.0,
                "MED3": 100.0,
                "Close_KRW": 100.0,
                "EMA20": 98.0,
                "EMA50": 97.0,
                "R_1M": 0.1,
            },
            "NEW": {
                "FMS": 8.5,
                "Tradeable": True,
                "Close": 50.0,
                "Low": 49.0,
                "MED3": 50.0,
                "Close_KRW": 50.0,
                "EMA20": 48.0,
                "EMA50": 47.0,
                "R_1M": 0.2,
            },
        }
    )
    braked = run_daily_decision(
        state,
        100_000_000,
        50_000_000,
        snap,
        {"US": "BRAKE_ZERO", "KR": "BRAKE_ZERO"},
        [],
        asof="2026-12-01",
    )
    assert [i for i in braked.intents if i.side == "BUY"] == []
    assert braked.reason_by_ticker.get("AAA") == ReasonCode.BLOCK_REGIME.value
    assert braked.reason_by_ticker.get("NEW") == ReasonCode.BLOCK_REGIME.value

    # Same portfolio object after prolonged brake — gate lift must restore buy path
    resumed = run_daily_decision(
        braked.next_state,
        100_000_000,
        50_000_000,
        snap,
        {"US": "NORMAL", "KR": "NORMAL"},
        [],
        asof="2026-12-15",
    )
    buy_tickers = {i.ticker for i in resumed.intents if i.side == "BUY"}
    assert "AAA" in buy_tickers
    assert resumed.reason_by_ticker["AAA"] in {
        ReasonCode.BUY_TIER1.value,
        ReasonCode.BUY_TIER2.value,
    }
    assert "NEW" in buy_tickers
    assert resumed.reason_by_ticker["NEW"] == ReasonCode.NEW_ENTRY.value
