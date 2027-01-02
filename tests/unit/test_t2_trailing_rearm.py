"""v6.1.0 T2 trailing rearm harness. Synthetic snapshots only."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pandas as pd

from strategy.decision_engine import run_daily_decision
from strategy.models import (
    AutoWatchOrder,
    PortfolioState,
    PositionState,
    ReasonCode,
    ReservationOrder,
    SlotStatus,
)
from strategy.order_planner import build_execution_plan
from strategy.ops_performance import append_ops_record
from strategy.state_reconciler import load_portfolio_state, reconcile_state, save_portfolio_state
from strategy.trailing import (
    apply_confirmed_trail_fill,
    effective_post_entry_med3,
    record_post_entry_close,
    refresh_trail_after_hold,
    t2_rearm_ready,
    trail_can_fire,
)
from ui.commit_cancel import portfolio_state_pre_path, resolve_same_day_reconcile_prior


def _snap(rows: dict) -> pd.DataFrame:
    return pd.DataFrame.from_dict(rows, orient="index")


def _pos(ticker: str = "AAA", **kw) -> PositionState:
    defaults = dict(
        ticker=ticker,
        market="US",
        slot_status=SlotStatus.IN.value,
        shares=10,
        avg_price=100.0,
        cost_basis_krw=1000.0,
        highest_3d_median=120.0,
        trailing_armed=True,
        trailing_sold=False,
    )
    defaults.update(kw)
    return PositionState(**defaults)


def _row(**kw) -> dict:
    base = {
        "FMS": 8.0,
        "Tradeable": True,
        "Close": 118.0,
        "Low": 117.0,
        "MED3": 118.0,
        "Close_KRW": 118.0,
        "EMA20": 110.0,
        "EMA50": 105.0,
        "R_1M": 0.05,
    }
    base.update(kw)
    return base


def test_first_fire_stores_prev_hwm_and_resets_to_med3():
    state = PortfolioState(positions={"AAA": _pos()})
    snap = _snap({"AAA": _row(Close=112.0, Low=110.0, MED3=115.0, Close_KRW=112.0)})
    res = run_daily_decision(
        state, 100_000_000, 50_000_000, snap, {"US": "NORMAL"}, [], asof="2026-12-12"
    )
    pos = res.next_state.positions["AAA"]
    sells = [i for i in res.intents if i.ticker == "AAA" and i.side == "SELL"]
    assert sells and sells[0].qty == 4
    assert pos.trailing_sold is True
    assert pos.trailing_armed is False
    assert pos.prev_hwm == 120.0
    assert pos.highest_3d_median == 115.0
    assert pos.shares == 6


def test_equal_med3_does_not_rearm():
    assert t2_rearm_ready(120.0, 120.0, 100.0, 0.10) is False
    state = PortfolioState(
        positions={
            "AAA": _pos(
                shares=6,
                highest_3d_median=115.0,
                trailing_armed=False,
                trailing_sold=True,
                prev_hwm=120.0,
            )
        }
    )
    snap = _snap({"AAA": _row(Close=120.0, Low=119.0, MED3=120.0, Close_KRW=120.0)})
    res = run_daily_decision(
        state, 100_000_000, 50_000_000, snap, {"US": "NORMAL"}, [], asof="2026-12-13"
    )
    pos = res.next_state.positions["AAA"]
    assert pos.trailing_armed is False
    assert pos.trailing_sold is True
    assert pos.prev_hwm == 120.0
    assert [i for i in res.intents if i.side == "SELL" and i.note == "trailing_stop"] == []


def test_breakout_without_plus10_does_not_rearm():
    state = PortfolioState(
        positions={
            "AAA": _pos(
                shares=6,
                avg_price=130.0,
                highest_3d_median=115.0,
                trailing_armed=False,
                trailing_sold=True,
                prev_hwm=120.0,
            )
        }
    )
    snap = _snap({"AAA": _row(Close=122.0, Low=121.0, MED3=121.0, Close_KRW=122.0)})
    res = run_daily_decision(
        state, 100_000_000, 50_000_000, snap, {"US": "NORMAL"}, [], asof="2026-12-13"
    )
    pos = res.next_state.positions["AAA"]
    assert pos.highest_3d_median == 121.0
    assert pos.trailing_armed is False
    assert pos.prev_hwm == 120.0


def test_breakout_and_plus10_rearms_and_can_refire():
    state = PortfolioState(
        positions={
            "AAA": _pos(
                shares=6,
                highest_3d_median=115.0,
                trailing_armed=False,
                trailing_sold=True,
                prev_hwm=120.0,
            )
        }
    )
    snap = _snap({"AAA": _row(Close=126.0, Low=125.0, MED3=125.0, Close_KRW=126.0)})
    res = run_daily_decision(
        state, 100_000_000, 50_000_000, snap, {"US": "NORMAL"}, [], asof="2026-12-13"
    )
    pos = res.next_state.positions["AAA"]
    assert pos.trailing_armed is True
    assert pos.trailing_sold is True
    assert pos.highest_3d_median == 125.0
    assert [i for i in res.intents if i.ticker == "AAA" and i.side == "BUY"] == []
    assert res.reason_by_ticker.get("AAA") == ReasonCode.BLOCK_TRAILING_LOCK.value

    fire = _snap({"AAA": _row(Close=116.0, Low=110.0, MED3=120.0, Close_KRW=116.0)})
    res2 = run_daily_decision(
        res.next_state, 100_000_000, 50_000_000, fire, {"US": "NORMAL"}, [], asof="2026-12-14"
    )
    held = res2.next_state.positions["AAA"]
    sells = [i for i in res2.intents if i.ticker == "AAA" and i.note == "trailing_stop"]
    assert sells and sells[0].qty == 3  # ceil(6*0.40)=3
    assert held.prev_hwm == 125.0
    assert held.highest_3d_median == 120.0
    assert held.trailing_sold is True
    assert held.trailing_armed is False


def test_hwm_tracks_med3_while_disarmed():
    state = PortfolioState(
        positions={
            "AAA": _pos(
                shares=6,
                highest_3d_median=115.0,
                trailing_armed=False,
                trailing_sold=True,
                prev_hwm=120.0,
            )
        }
    )
    snap = _snap({"AAA": _row(Close=118.0, Low=117.0, MED3=118.0, Close_KRW=118.0)})
    res = run_daily_decision(
        state, 100_000_000, 50_000_000, snap, {"US": "NORMAL"}, [], asof="2026-12-13"
    )
    pos = res.next_state.positions["AAA"]
    assert pos.highest_3d_median == 118.0
    assert pos.trailing_armed is False
    assert pos.prev_hwm == 120.0


def test_adds_stay_blocked_after_rearm():
    state = PortfolioState(
        positions={
            "AAA": _pos(
                shares=6,
                highest_3d_median=125.0,
                trailing_armed=True,
                trailing_sold=True,
                prev_hwm=120.0,
            )
        }
    )
    snap = _snap({"AAA": _row(Close=126.0, Low=125.0, MED3=126.0, Close_KRW=126.0)})
    res = run_daily_decision(
        state, 100_000_000, 50_000_000, snap, {"US": "NORMAL"}, [], asof="2026-12-13"
    )
    assert [i for i in res.intents if i.side == "BUY"] == []
    assert res.reason_by_ticker.get("AAA") == ReasonCode.BLOCK_TRAILING_LOCK.value
    assert res.next_state.positions["AAA"].trailing_sold is True


def test_rearmed_watch_order_registers_despite_trailing_sold():
    state = PortfolioState(
        positions={
            "AAA": _pos(
                shares=6,
                highest_3d_median=125.0,
                trailing_armed=True,
                trailing_sold=True,
                prev_hwm=120.0,
            )
        }
    )
    plan = build_execution_plan([], state, [])
    diffs = [d for d in plan.trailing_auto_orders if d.ticker == "AAA"]
    assert len(diffs) == 1
    assert diffs[0].action == "REGISTER"
    assert diffs[0].target_qty == 3


def test_sold_without_prev_hwm_stays_locked():
    state = PortfolioState(
        positions={
            "AAA": _pos(
                shares=2,
                avg_price=148621.0,
                highest_3d_median=266500.0,
                trailing_armed=False,
                trailing_sold=True,
                prev_hwm=None,
            )
        }
    )
    snap = _snap(
        {
            "AAA": _row(
                Close=280000.0,
                Low=279000.0,
                MED3=280000.0,
                Close_KRW=280000.0,
            )
        }
    )
    res = run_daily_decision(
        state, 100_000_000, 50_000_000, snap, {"US": "NORMAL"}, [], asof="2026-12-21"
    )
    pos = res.next_state.positions["AAA"]
    assert pos.prev_hwm is None
    assert pos.trailing_sold is True
    assert pos.trailing_armed is False
    assert pos.highest_3d_median == 266500.0
    assert [i for i in res.intents if i.note == "trailing_stop"] == []
    plan = build_execution_plan([], res.next_state, [])
    assert plan.trailing_auto_orders == []


def test_full_exit_clears_trailing_state():
    state = PortfolioState(positions={"AAA": _pos(shares=1, highest_3d_median=120.0)})
    snap = _snap({"AAA": _row(Close=112.0, Low=110.0, MED3=115.0, Close_KRW=112.0)})
    res = run_daily_decision(
        state, 100_000_000, 50_000_000, snap, {"US": "NORMAL"}, [], asof="2026-12-12"
    )
    assert "AAA" not in res.next_state.positions


def test_old_json_without_prev_hwm_loads_as_none(tmp_path: Path):
    raw = {
        "asof": "2026-12-20",
        "positions": {
            "053800.KQ": {
                "ticker": "053800.KQ",
                "name": "안랩",
                "market": "KR",
                "slot_status": "IN",
                "shares": 2,
                "avg_price": 148621.0,
                "cost_basis_krw": 297242.0,
                "highest_3d_median": 266500.0,
                "trailing_armed": False,
                "trailing_sold": True,
                "missed_trailing": False,
                "entry_date": "2026-12-13",
            }
        },
        "meta": {},
    }
    path = tmp_path / "portfolio_state.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    loaded = load_portfolio_state(path)
    pos = loaded.positions["053800.KQ"]
    assert pos.prev_hwm is None
    assert pos.trailing_sold is True
    assert pos.highest_3d_median == 266500.0


def test_reconciler_confirmed_fill_stores_prev_hwm_not_current():
    prior = PortfolioState(
        positions={
            "AAA": _pos(
                shares=10,
                highest_3d_median=120.0,
                trailing_sold=False,
                trailing_armed=True,
            )
        }
    )
    holdings = {"AAA": {"shares": 6, "avg_price": 100.0, "cost_basis_krw": 600.0}}
    prior_snap = _snap({"AAA": {"Low": 110.0, "MED3": 118.0}})
    snap = _snap({"AAA": {"MED3": 115.0, "Close": 114.0, "Low": 112.0}})
    state = reconcile_state(
        on_share_holdings=holdings,
        prior_state=prior,
        snapshot=snap,
        prior_snapshot=prior_snap,
    )
    pos = state.positions["AAA"]
    assert pos.trailing_sold is True
    assert pos.prev_hwm == 120.0
    assert pos.highest_3d_median == 115.0
    assert pos.trailing_armed is False


def test_reconciler_does_not_backfill_legacy_sold_hwm():
    prior = PortfolioState(
        positions={
            "053800.KQ": PositionState(
                ticker="053800.KQ",
                market="KR",
                shares=2,
                avg_price=148621.0,
                cost_basis_krw=297242.0,
                highest_3d_median=266500.0,
                trailing_armed=False,
                trailing_sold=True,
            )
        }
    )
    holdings = {
        "053800.KQ": {
            "shares": 2,
            "avg_price": 148621.0,
            "cost_basis_krw": 297242.0,
            "market": "KR",
        }
    }
    snap = _snap({"053800.KQ": {"MED3": 280000.0, "Close": 279000.0, "Low": 278000.0}})
    state = reconcile_state(
        on_share_holdings=holdings,
        prior_state=prior,
        snapshot=snap,
        prior_snapshot=None,
    )
    pos = state.positions["053800.KQ"]
    assert pos.prev_hwm is None
    assert pos.trailing_sold is True
    assert pos.trailing_armed is False
    assert pos.highest_3d_median == 266500.0


def _decide(state: PortfolioState, snap: pd.DataFrame, asof: str, **kw):
    return run_daily_decision(
        state, 100_000_000, 50_000_000, snap, {"US": "NORMAL", "KR": "NORMAL"}, [],
        asof=asof, **kw,
    )


def _watch(ticker: str = "AAA", trigger: float = 106.95) -> AutoWatchOrder:
    return AutoWatchOrder(
        ticker=ticker,
        name=ticker,
        market="US",
        side="SELL",
        status="감시중",
        qty=4,
        qty_is_pct=False,
        trigger_price=trigger,
        reg_no="R1",
    )


def _actions(state: PortfolioState, existing=()) -> list:
    plan = build_execution_plan([], state, list(existing))
    return [d.action for d in plan.trailing_auto_orders if d.ticker == "AAA"]


def test_med3_dip_disarms_and_recovery_rearms_with_same_hwm():
    state = PortfolioState(positions={"AAA": _pos(highest_3d_median=115.0)})
    dip = _snap({"AAA": _row(Close=108.0, Low=108.0, MED3=108.0, Close_KRW=108.0)})
    res = _decide(state, dip, "2026-12-29")
    pos = res.next_state.positions["AAA"]
    assert pos.trailing_armed is False
    assert pos.trailing_disarmed is False
    assert pos.trailing_sold is False
    assert pos.highest_3d_median == 115.0
    assert [i for i in res.intents if i.note == "trailing_stop"] == []
    assert _actions(res.next_state, [_watch()]) == ["DELETE"]

    up = _snap({"AAA": _row(Close=111.0, Low=110.0, MED3=111.0, Close_KRW=111.0)})
    res2 = _decide(res.next_state, up, "2026-12-30")
    held = res2.next_state.positions["AAA"]
    assert held.trailing_armed is True
    assert held.highest_3d_median == 115.0
    assert _actions(res2.next_state) == ["REGISTER"]


def test_missing_med3_does_not_arm():
    pos = _pos()
    assert trail_can_fire(pos, med3=None, avg=100.0, act_pct=0.10) is False
    assert pos.trailing_armed is False
    pos.trailing_armed = True
    refresh_trail_after_hold(pos, med3=None, avg=100.0, act_pct=0.10)
    assert pos.trailing_armed is False
    assert pos.highest_3d_median == 120.0


def test_t2_rearmed_dip_recovers_without_second_breakout():
    state = PortfolioState(
        positions={
            "AAA": _pos(
                shares=6,
                highest_3d_median=115.0,
                trailing_armed=False,
                trailing_sold=True,
                trailing_disarmed=True,
                prev_hwm=120.0,
            )
        }
    )
    # Low stays above HWM*0.93 so a MED3 dip disarms without a missed-trail sell.
    steps = [(125.0, 125.0, True), (108.0, 117.0, False), (112.0, 117.0, True)]
    for i, (med3, low, armed) in enumerate(steps):
        snap = _snap({"AAA": _row(Close=med3, Low=low, MED3=med3, Close_KRW=med3)})
        res = _decide(state, snap, f"2026-12-{28 + i}")
        pos = res.next_state.positions["AAA"]
        assert pos.trailing_armed is armed
        assert pos.trailing_disarmed is False
        assert pos.trailing_sold is True
        assert pos.prev_hwm == 120.0
        assert pos.highest_3d_median == 125.0
        state = res.next_state


def test_confirmed_fill_sets_disarmed_and_blocks_same_day_rearm():
    pos = _pos()
    apply_confirmed_trail_fill(pos, 120.0, 115.0)
    assert pos.trailing_disarmed is True
    refresh_trail_after_hold(pos, med3=130.0, avg=100.0, act_pct=0.10)
    assert pos.trailing_armed is False
    assert pos.trailing_disarmed is True
    # Decision engine skips this helper on the fill day. A later hold day
    # still tracks HWM while T2 waits for a breakout.
    assert pos.highest_3d_median == 130.0


def test_post_entry_med3_helper_windows_and_guards():
    legacy = _pos()
    assert effective_post_entry_med3(legacy, 118.0, close=90.0, row_asof="2026-12-30") == 118.0
    assert legacy.post_entry_closes is None

    pos = _pos(entry_market_asof="2026-12-29", post_entry_closes=[])
    assert effective_post_entry_med3(pos, 120.0, close=120.0, row_asof="2026-12-29") is None
    assert record_post_entry_close(pos, float("nan"), "2026-12-30") is False
    assert record_post_entry_close(pos, 100.0, None) is False
    assert effective_post_entry_med3(pos, 120.0, close=102.0, row_asof=date(2026, 12, 30)) == 102.0
    assert effective_post_entry_med3(pos, 120.0, close=106.0, row_asof="2026-12-31") == 104.0
    assert effective_post_entry_med3(pos, 120.0, close=112.0, row_asof="2027-01-04") == 106.0
    assert effective_post_entry_med3(pos, 120.0, close=120.0, row_asof="2027-01-05") == 112.0
    assert [c["asof"] for c in pos.post_entry_closes] == ["2026-12-31", "2027-01-04", "2027-01-05"]

    placeholder = _pos(shares=0, entry_market_asof="2026-12-29", post_entry_closes=[])
    assert record_post_entry_close(placeholder, 100.0, "2026-12-30") is False
    assert placeholder.post_entry_closes == []


def test_decision_uses_post_entry_med3():
    state = PortfolioState(
        positions={
            "AAA": _pos(
                highest_3d_median=0.0,
                trailing_armed=False,
                entry_market_asof="2026-12-29",
                post_entry_closes=[],
            )
        }
    )
    pre = _snap({"AAA": _row(Close=120.0, Low=119.0, MED3=120.0, AsOf_Date="2026-12-29")})
    res = _decide(state, pre, "2026-12-30")
    pos = res.next_state.positions["AAA"]
    assert pos.highest_3d_median == 0.0
    assert pos.trailing_armed is False
    assert pos.post_entry_closes == []

    post = _snap({"AAA": _row(Close=102.0, Low=101.0, MED3=115.0, AsOf_Date="2026-12-30")})
    res2 = _decide(res.next_state, post, "2026-12-31")
    held = res2.next_state.positions["AAA"]
    assert held.highest_3d_median == 102.0
    assert held.trailing_armed is False
    assert held.post_entry_closes == [{"asof": "2026-12-30", "close": 102.0}]
    assert state.positions["AAA"].post_entry_closes == []


def test_entry_placeholders_store_market_asof():
    snap = _snap({"005930.KS": _row(FMS=12.0), "NEW": _row(FMS=11.0)})
    reservation = ReservationOrder(
        ticker="PEND",
        name="PEND",
        market="US",
        side="BUY",
        qty=5.0,
        filled_qty=0.0,
        status="정상",
        reservation_id="b1",
        target_date="2026-12-30",
        is_error=False,
    )
    res = _decide(
        PortfolioState(),
        snap,
        "2026-12-30",
        market_asof={"KR": "2026-12-29", "US": "2026-12-28"},
        open_reservations=[reservation],
    )
    positions = res.next_state.positions
    assert positions["005930.KS"].entry_market_asof == "2026-12-29"
    assert positions["NEW"].entry_market_asof == "2026-12-28"
    assert positions["PEND"].entry_market_asof == "2026-12-28"
    for pos in positions.values():
        assert pos.shares == 0
        assert pos.post_entry_closes == []
        assert pos.trailing_disarmed is False

    bare = _decide(PortfolioState(), snap, "2026-12-30").next_state.positions["NEW"]
    assert bare.entry_market_asof is None
    assert bare.post_entry_closes == []


def test_old_ledger_without_new_fields_migrates(tmp_path: Path):
    base = {
        "market": "US",
        "slot_status": "IN",
        "shares": 10,
        "avg_price": 100.0,
        "cost_basis_krw": 1000.0,
        "entry_date": "2026-12-13",
    }
    raw = {
        "asof": "2026-12-28",
        "positions": {
            "AAA": {**base, "ticker": "AAA", "highest_3d_median": 115.0,
                    "trailing_armed": True, "trailing_sold": False},
            "T2": {**base, "ticker": "T2", "highest_3d_median": 115.0,
                   "trailing_armed": False, "trailing_sold": True, "prev_hwm": 120.0},
            "RE": {**base, "ticker": "RE", "highest_3d_median": 125.0,
                   "trailing_armed": True, "trailing_sold": True, "prev_hwm": 120.0},
            "OLD": {**base, "ticker": "OLD", "highest_3d_median": 120.0,
                    "trailing_armed": False, "trailing_sold": True},
        },
    }
    path = tmp_path / "portfolio_state.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    loaded = load_portfolio_state(path)
    for pos in loaded.positions.values():
        assert pos.entry_market_asof is None
        assert pos.post_entry_closes is None
        assert pos.last_trail_asof is None
    assert loaded.positions["AAA"].trailing_disarmed is False
    assert loaded.positions["T2"].trailing_disarmed is True
    assert loaded.positions["RE"].trailing_disarmed is False
    assert loaded.positions["OLD"].trailing_disarmed is True

    row = _row(Close=112.0, Low=118.0, MED3=118.0, Close_KRW=112.0, AsOf_Date="2026-12-28")
    snap = _snap({t: dict(row) for t in loaded.positions})
    out = _decide(loaded, snap, "2026-12-29").next_state.positions
    assert out["AAA"].highest_3d_median == 118.0
    assert out["AAA"].trailing_armed is True
    assert out["AAA"].post_entry_closes is None
    assert out["T2"].trailing_armed is False
    assert out["T2"].trailing_disarmed is True
    assert out["RE"].trailing_armed is True
    assert out["OLD"].trailing_armed is False
    assert out["OLD"].highest_3d_median == 120.0


def test_old_ledger_placeholder_starts_empty_post_entry_closes(tmp_path: Path):
    raw = {
        "asof": "2026-12-28",
        "positions": {
            "HELD": {"ticker": "HELD", "shares": 5, "avg_price": 100.0, "entry_date": "2026-12-24"},
            "PEND": {"ticker": "PEND", "shares": 0, "avg_price": 0.0, "entry_date": "2026-12-28"},
        },
    }
    path = tmp_path / "portfolio_state.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    loaded = load_portfolio_state(path)
    assert loaded.positions["HELD"].post_entry_closes is None
    assert loaded.positions["HELD"].entry_market_asof is None
    assert loaded.positions["PEND"].post_entry_closes == []
    assert loaded.positions["PEND"].entry_market_asof is None


def test_carried_placeholder_advances_entry_market_asof():
    t = "005930.KS"
    seed = _snap({t: _row(FMS=12.0, Close=120.0, Low=119.0, MED3=120.0, Close_KRW=120.0,
                          AsOf_Date="2026-12-28")})
    first = _decide(PortfolioState(), seed, "2026-12-29",
                    market_asof={"KR": "2026-12-28", "US": "2026-12-28"})
    assert first.next_state.positions[t].entry_market_asof == "2026-12-28"

    reservation = ReservationOrder(
        ticker=t, name=t, market="KR", side="BUY", qty=5.0, filled_qty=0.0,
        status="정상", reservation_id="k1", target_date="2026-12-30", is_error=False,
    )
    nxt = _snap({t: _row(FMS=12.0, Close=121.0, Low=120.0, MED3=120.0, Close_KRW=121.0,
                         AsOf_Date="2026-12-29")})
    mkt = {"KR": "2026-12-29", "US": "2026-12-29"}
    second = _decide(first.next_state, nxt, "2026-12-30", market_asof=mkt,
                     open_reservations=[reservation])
    placeholder = second.next_state.positions[t]
    assert placeholder.shares == 0
    assert placeholder.entry_market_asof == "2026-12-29"
    assert placeholder.post_entry_closes == []

    stale = _decide(second.next_state, nxt, "2026-12-30",
                    market_asof={"KR": "2026-12-28", "US": "2026-12-28"})
    assert stale.next_state.positions[t].entry_market_asof == "2026-12-29"

    filled = reconcile_state(
        on_share_holdings={t: {"shares": 5, "avg_price": 100.0, "cost_basis_krw": 500.0, "market": "KR"}},
        prior_state=second.next_state, snapshot=nxt, asof="2026-12-30", market_asof=mkt,
    ).positions[t]
    assert filled.post_entry_closes == []
    assert filled.highest_3d_median == 0.0
    assert filled.trailing_armed is False

    legacy = PortfolioState(positions={t: PositionState(ticker=t, market="KR", shares=0)})
    fixed = _decide(legacy, nxt, "2026-12-30", market_asof=mkt).next_state.positions[t]
    assert fixed.entry_market_asof == "2026-12-29"
    assert fixed.post_entry_closes == []


def test_post_entry_trail_fill_resets_hwm_to_eff_med3():
    state = PortfolioState(
        positions={
            "AAA": _pos(
                highest_3d_median=125.0,
                entry_market_asof="2026-12-28",
                post_entry_closes=[{"asof": "2026-12-29", "close": 116.0}],
            )
        }
    )
    snap = _snap({"AAA": _row(Close=114.0, Low=110.0, MED3=130.0, Close_KRW=114.0,
                              AsOf_Date="2026-12-30")})
    res = _decide(state, snap, "2026-12-31")
    pos = res.next_state.positions["AAA"]
    assert [i for i in res.intents if i.note == "trailing_stop"]
    assert pos.prev_hwm == 125.0
    assert pos.highest_3d_median == 115.0
    assert pos.trailing_disarmed is True


def _ahnlab_prior() -> PortfolioState:
    return PortfolioState(
        positions={
            "053800.KQ": PositionState(
                ticker="053800.KQ",
                name="안랩",
                market="KR",
                slot_status=SlotStatus.IN.value,
                shares=2,
                avg_price=148621.0,
                cost_basis_krw=297242.0,
                highest_3d_median=379500.0,
                trailing_armed=True,
                trailing_sold=True,
                trailing_disarmed=False,
                prev_hwm=370000.0,
            )
        }
    )


def _ahnlab_holdings() -> dict:
    return {
        "053800.KQ": {
            "shares": 2,
            "avg_price": 148621.0,
            "cost_basis_krw": 297242.0,
            "name": "안랩",
            "market": "KR",
        }
    }


def _ahnlab_snap(*, low: float) -> pd.DataFrame:
    return _snap(
        {
            "053800.KQ": _row(
                FMS=8.0,
                Close=383000.0,
                Low=low,
                MED3=383000.0,
                Close_KRW=383000.0,
                EMA20=360000.0,
                EMA50=340000.0,
                AsOf_Date="2026-12-30",
            )
        }
    )


def test_ahnlab_same_day_hwm_raise_does_not_false_fire_missed_trail():
    """12-30 Low 354500 stayed above prior stop 352935 even after MED3 383000."""
    prior = _ahnlab_prior()
    snap = _ahnlab_snap(low=354500.0)
    recon = reconcile_state(
        on_share_holdings=_ahnlab_holdings(),
        prior_state=prior,
        snapshot=snap,
        asof="2026-12-31",
        market_asof={"KR": "2026-12-30", "US": "2026-12-30"},
        defer_hwm_raise=True,
    )
    assert recon.positions["053800.KQ"].highest_3d_median == 379500.0
    res = _decide(recon, snap, "2026-12-31", market_asof={"KR": "2026-12-30", "US": "2026-12-30"})
    sells = [i for i in res.intents if i.ticker == "053800.KQ" and i.note == "trailing_stop"]
    assert sells == []
    assert res.reason_by_ticker.get("053800.KQ") != ReasonCode.EXIT_MISSED_TRAILING.value
    held = res.next_state.positions["053800.KQ"]
    assert held.highest_3d_median == 383000.0
    assert held.trailing_armed is True
    assert held.trailing_sold is True
    assert held.trailing_disarmed is False


def test_ahnlab_low_at_prior_stop_still_emits_missed_trail():
    prior = _ahnlab_prior()
    snap = _ahnlab_snap(low=352500.0)
    recon = reconcile_state(
        on_share_holdings=_ahnlab_holdings(),
        prior_state=prior,
        snapshot=snap,
        asof="2026-12-31",
        market_asof={"KR": "2026-12-30", "US": "2026-12-30"},
        defer_hwm_raise=True,
    )
    res = _decide(recon, snap, "2026-12-31", market_asof={"KR": "2026-12-30", "US": "2026-12-30"})
    sells = [i for i in res.intents if i.ticker == "053800.KQ" and i.note == "trailing_stop"]
    assert sells
    assert res.reason_by_ticker.get("053800.KQ") == ReasonCode.EXIT_MISSED_TRAILING.value


def test_t2_rearm_checks_prior_hwm_before_raising():
    """Rearm day does not fire: yesterday had no watch order. Next day uses new HWM."""
    pos = _pos(
        shares=6,
        highest_3d_median=115.0,
        trailing_armed=False,
        trailing_sold=True,
        trailing_disarmed=True,
        prev_hwm=120.0,
    )
    assert trail_can_fire(pos, med3=125.0, avg=100.0, act_pct=0.10) is True
    assert pos.highest_3d_median == 115.0
    assert pos.trailing_disarmed is False

    state = PortfolioState(positions={"AAA": _pos(
        shares=6,
        highest_3d_median=115.0,
        trailing_armed=False,
        trailing_sold=True,
        trailing_disarmed=True,
        prev_hwm=120.0,
    )})
    snap = _snap({"AAA": _row(Close=125.0, Low=110.0, MED3=125.0, Close_KRW=125.0)})
    res = _decide(state, snap, "2026-12-13")
    held = res.next_state.positions["AAA"]
    assert [i for i in res.intents if i.note == "trailing_stop"] == []
    assert held.trailing_armed is True
    assert held.highest_3d_median == 125.0

    # T2 rearm day: Low 106 would have hit the prior stop, but the session
    # started disarmed, so today's Low is not a missed trail.
    fire = _snap({"AAA": _row(Close=125.0, Low=106.0, MED3=125.0, Close_KRW=125.0)})
    res2 = _decide(state, fire, "2026-12-13")
    assert [i for i in res2.intents if i.note == "trailing_stop"] == []
    rearmed = res2.next_state.positions["AAA"]
    assert rearmed.trailing_armed is True
    assert rearmed.trailing_disarmed is False
    assert rearmed.highest_3d_median == 125.0

    nxt = _snap({"AAA": _row(Close=116.0, Low=116.0, MED3=120.0, Close_KRW=116.0)})
    res3 = _decide(res2.next_state, nxt, "2026-12-14")
    sells = [i for i in res3.intents if i.ticker == "AAA" and i.note == "trailing_stop"]
    assert sells
    assert res3.reason_by_ticker.get("AAA") == ReasonCode.EXIT_MISSED_TRAILING.value
    assert res3.next_state.positions["AAA"].prev_hwm == 125.0


def test_prior_unarmed_today_med3_arms_without_firing():
    """Yesterday unarmed: today's MED3 can arm, today's Low is not a miss."""
    state = PortfolioState(
        positions={
            "AAA": _pos(
                highest_3d_median=100.0,
                trailing_armed=False,
                trailing_disarmed=False,
            )
        }
    )
    snap = _snap(
        {"AAA": _row(Close=115.0, Low=102.0, MED3=115.0, Close_KRW=115.0, AsOf_Date="2026-12-30")}
    )
    res = _decide(state, snap, "2026-12-31")
    assert [i for i in res.intents if i.note == "trailing_stop"] == []
    held = res.next_state.positions["AAA"]
    assert held.highest_3d_median == 115.0
    assert held.trailing_armed is True
    assert held.last_trail_asof == "2026-12-30"


def test_prior_armed_med3_dip_still_fires_when_low_touches():
    """Yesterday armed: a MED3 dip today does not hide a Low that hit the prior stop."""
    state = PortfolioState(
        positions={
            "AAA": _pos(
                highest_3d_median=115.0,
                trailing_armed=True,
                trailing_disarmed=False,
            )
        }
    )
    snap = _snap(
        {"AAA": _row(Close=108.0, Low=105.0, MED3=108.0, Close_KRW=108.0, AsOf_Date="2026-12-30")}
    )
    res = _decide(state, snap, "2026-12-31")
    sells = [i for i in res.intents if i.ticker == "AAA" and i.note == "trailing_stop"]
    assert sells
    assert res.reason_by_ticker.get("AAA") == ReasonCode.EXIT_MISSED_TRAILING.value


def test_t2_rearm_day_does_not_fire_on_todays_low():
    state = PortfolioState(
        positions={
            "AAA": _pos(
                shares=6,
                highest_3d_median=115.0,
                trailing_armed=False,
                trailing_sold=True,
                trailing_disarmed=True,
                prev_hwm=120.0,
            )
        }
    )
    snap = _snap(
        {"AAA": _row(Close=125.0, Low=115.0, MED3=125.0, Close_KRW=125.0, AsOf_Date="2026-12-30")}
    )
    res = _decide(state, snap, "2026-12-31")
    assert [i for i in res.intents if i.note == "trailing_stop"] == []
    held = res.next_state.positions["AAA"]
    assert held.trailing_disarmed is False
    assert held.trailing_armed is True
    assert held.highest_3d_median == 125.0


def test_same_day_redecide_skips_committed_trail_session():
    prior = _ahnlab_prior()
    prior.positions["053800.KQ"].last_trail_asof = "2026-12-30"
    prior.positions["053800.KQ"].highest_3d_median = 383000.0
    snap = _ahnlab_snap(low=354500.0)
    res = _decide(
        prior, snap, "2026-12-31", market_asof={"KR": "2026-12-30", "US": "2026-12-30"}
    )
    sells = [i for i in res.intents if i.ticker == "053800.KQ" and i.note == "trailing_stop"]
    assert sells == []
    assert res.reason_by_ticker.get("053800.KQ") != ReasonCode.EXIT_MISSED_TRAILING.value
    held = res.next_state.positions["053800.KQ"]
    assert held.highest_3d_median == 383000.0
    assert held.trailing_armed is True
    assert held.last_trail_asof == "2026-12-30"


def test_holiday_asof_advance_does_not_refire_same_completed_bar():
    """Holiday AsOf can move while Bar_Date stays on the already judged bar."""
    prior = PortfolioState(
        positions={
            "053800.KQ": PositionState(
                ticker="053800.KQ",
                name="안랩",
                market="KR",
                slot_status=SlotStatus.IN.value,
                shares=2,
                avg_price=148621.0,
                cost_basis_krw=297242.0,
                highest_3d_median=383000.0,
                trailing_armed=True,
                trailing_sold=True,
                trailing_disarmed=False,
                prev_hwm=383000.0,
                last_trail_asof="2026-12-31",
            )
        }
    )
    snap = _snap(
        {
            "053800.KQ": _row(
                Close=383000.0,
                Low=354500.0,
                MED3=383000.0,
                Close_KRW=383000.0,
                AsOf_Date="2027-01-01",
                Bar_Date="2026-12-30",
            )
        }
    )
    res = _decide(
        prior, snap, "2027-01-02", market_asof={"KR": "2027-01-01", "US": "2027-01-01"}
    )
    sells = [i for i in res.intents if i.ticker == "053800.KQ" and i.note == "trailing_stop"]
    assert sells == []
    assert res.reason_by_ticker.get("053800.KQ") != ReasonCode.EXIT_MISSED_TRAILING.value
    held = res.next_state.positions["053800.KQ"]
    assert held.shares == 2
    assert held.trailing_armed is True
    assert held.highest_3d_median == 383000.0
    assert held.last_trail_asof == "2026-12-31"


def test_new_completed_bar_still_fires_when_low_breaks_prior_stop():
    """A later real bar that breaks the prior stop must still fire."""
    prior = PortfolioState(
        positions={
            "053800.KQ": PositionState(
                ticker="053800.KQ",
                name="안랩",
                market="KR",
                slot_status=SlotStatus.IN.value,
                shares=2,
                avg_price=148621.0,
                cost_basis_krw=297242.0,
                highest_3d_median=383000.0,
                trailing_armed=True,
                trailing_sold=True,
                trailing_disarmed=False,
                prev_hwm=383000.0,
                last_trail_asof="2026-12-30",
            )
        }
    )
    snap = _snap(
        {
            "053800.KQ": _row(
                Close=370000.0,
                Low=354500.0,
                MED3=378000.0,
                Close_KRW=370000.0,
                AsOf_Date="2027-01-04",
                Bar_Date="2027-01-04",
            )
        }
    )
    res = _decide(
        prior, snap, "2027-01-05", market_asof={"KR": "2027-01-04", "US": "2027-01-04"}
    )
    sells = [i for i in res.intents if i.ticker == "053800.KQ" and i.note == "trailing_stop"]
    assert sells and sells[0].qty == 1
    assert res.reason_by_ticker.get("053800.KQ") == ReasonCode.EXIT_MISSED_TRAILING.value


def test_missing_row_asof_does_not_skip_first_trail_evaluation():
    """A blank session date must still run the Low/HWM check."""
    state = PortfolioState(
        positions={
            "AAA": _pos(
                highest_3d_median=115.0,
                trailing_armed=True,
                last_trail_asof="2026-12-30",
            )
        }
    )
    snap = _snap({"AAA": _row(Close=118.0, Low=117.0, MED3=118.0, Close_KRW=118.0)})
    res = _decide(state, snap, "2026-12-31")
    held = res.next_state.positions["AAA"]
    assert held.highest_3d_median == 118.0
    assert held.last_trail_asof == "2026-12-30"


def test_old_ledger_without_last_trail_asof_loads_as_none(tmp_path: Path):
    raw = {
        "asof": "2026-12-30",
        "positions": {
            "AAA": {
                "ticker": "AAA",
                "market": "US",
                "slot_status": "IN",
                "shares": 10,
                "avg_price": 100.0,
                "cost_basis_krw": 1000.0,
                "highest_3d_median": 115.0,
                "trailing_armed": True,
                "trailing_sold": False,
            }
        },
        "meta": {},
    }
    path = tmp_path / "portfolio_state.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    loaded = load_portfolio_state(path)
    assert loaded.positions["AAA"].last_trail_asof is None


def _copy_state(state: PortfolioState) -> PortfolioState:
    return state.copy()


def _plan_sig(plan) -> tuple:
    sells = [
        (i.ticker, int(i.qty), i.reason_code, i.note)
        for i in plan.emergency_sells
    ]
    autos = [(a.ticker, a.action, int(a.target_qty or 0)) for a in plan.trailing_auto_orders]
    return sells, autos


def _ahnlab_watch() -> AutoWatchOrder:
    return AutoWatchOrder(
        ticker="053800.KQ",
        name="안랩",
        market="KR",
        side="SELL",
        status="감시중",
        qty=1,
        qty_is_pct=False,
        trigger_price=352935.0,
        reg_no="1",
    )


def test_same_day_redecide_from_pre_keeps_commit_plan():
    """No HTS change: re-reconcile from pre ledger reproduces the commit plan."""
    prior = _ahnlab_prior()
    snap = _ahnlab_snap(low=352500.0)
    recon = reconcile_state(
        on_share_holdings=_ahnlab_holdings(),
        prior_state=prior,
        snapshot=snap,
        asof="2026-12-31",
        market_asof={"KR": "2026-12-30", "US": "2026-12-30"},
        defer_hwm_raise=True,
    )
    commit = _decide(
        recon, snap, "2026-12-31", market_asof={"KR": "2026-12-30", "US": "2026-12-30"}
    )
    watch = [_ahnlab_watch()]
    commit_plan = build_execution_plan(
        commit.intents, commit.next_state, existing_auto_orders=watch
    )
    assert commit.reason_by_ticker.get("053800.KQ") == ReasonCode.EXIT_MISSED_TRAILING.value
    actions = {a.action for a in commit_plan.trailing_auto_orders}
    assert "DELETE" in actions or "REGISTER" in actions or "MODIFY" in actions

    recon2 = reconcile_state(
        on_share_holdings=_ahnlab_holdings(),
        prior_state=_copy_state(recon),
        snapshot=snap,
        asof="2026-12-31",
        market_asof={"KR": "2026-12-30", "US": "2026-12-30"},
        defer_hwm_raise=True,
        share_drop_confirms_trail=True,
    )
    again = _decide(
        recon2, snap, "2026-12-31", market_asof={"KR": "2026-12-30", "US": "2026-12-30"}
    )
    again_plan = build_execution_plan(
        again.intents, again.next_state, existing_auto_orders=watch
    )
    assert _plan_sig(again_plan) == _plan_sig(commit_plan)
    assert again.reason_by_ticker.get("053800.KQ") == ReasonCode.EXIT_MISSED_TRAILING.value


def test_same_day_redecide_after_trail_fill_drops_sell_once():
    prior = _ahnlab_prior()
    snap = _ahnlab_snap(low=352500.0)
    recon = reconcile_state(
        on_share_holdings=_ahnlab_holdings(),
        prior_state=prior,
        snapshot=snap,
        asof="2026-12-31",
        market_asof={"KR": "2026-12-30", "US": "2026-12-30"},
        defer_hwm_raise=True,
    )
    commit = _decide(
        recon, snap, "2026-12-31", market_asof={"KR": "2026-12-30", "US": "2026-12-30"}
    )
    filled = commit.next_state.positions["053800.KQ"]
    remain = int(filled.shares)
    assert remain < 2
    holdings = dict(_ahnlab_holdings())
    holdings["053800.KQ"] = dict(holdings["053800.KQ"])
    holdings["053800.KQ"]["shares"] = remain
    recon_fill = reconcile_state(
        on_share_holdings=holdings,
        prior_state=_copy_state(recon),
        snapshot=snap,
        asof="2026-12-31",
        market_asof={"KR": "2026-12-30", "US": "2026-12-30"},
        defer_hwm_raise=True,
        share_drop_confirms_trail=True,
        committed_plan={"reason_by_ticker": dict(commit.reason_by_ticker or {})},
    )
    pos = recon_fill.positions["053800.KQ"]
    assert pos.prev_hwm == 379500.0
    assert pos.trailing_sold is True
    again = _decide(
        recon_fill, snap, "2026-12-31", market_asof={"KR": "2026-12-30", "US": "2026-12-30"}
    )
    sells = [i for i in again.intents if i.ticker == "053800.KQ" and i.note == "trailing_stop"]
    assert sells == []
    held = again.next_state.positions["053800.KQ"]
    assert held.prev_hwm == 379500.0
    assert held.trailing_sold is True


def test_armed_holding_missing_med3_low_touch_fires_and_keeps_hwm():
    state = PortfolioState(
        positions={
            "AAA": _pos(
                highest_3d_median=100.0,
                trailing_armed=True,
                trailing_disarmed=False,
            )
        }
    )
    snap = _snap(
        {"AAA": _row(Close=96.0, Low=92.0, MED3=None, Close_KRW=96.0, AsOf_Date="2026-12-30")}
    )
    res = _decide(state, snap, "2026-12-31")
    sells = [i for i in res.intents if i.ticker == "AAA" and i.note == "trailing_stop"]
    assert sells
    assert res.reason_by_ticker.get("AAA") == ReasonCode.EXIT_MISSED_TRAILING.value
    held = res.next_state.positions["AAA"]
    assert held.highest_3d_median == 100.0
    assert held.prev_hwm == 100.0
    assert held.trailing_armed is False
    assert held.trailing_sold is True
    assert held.trailing_disarmed is True


def test_armed_holding_missing_med3_low_above_stop_keeps_arm_and_hwm():
    state = PortfolioState(
        positions={
            "AAA": _pos(
                highest_3d_median=100.0,
                trailing_armed=True,
                trailing_disarmed=False,
            )
        }
    )
    snap = _snap(
        {"AAA": _row(Close=96.0, Low=95.0, MED3=None, Close_KRW=96.0, AsOf_Date="2026-12-30")}
    )
    res = _decide(state, snap, "2026-12-31")
    sells = [i for i in res.intents if i.ticker == "AAA" and i.note == "trailing_stop"]
    assert sells == []
    held = res.next_state.positions["AAA"]
    assert held.trailing_armed is True
    assert held.highest_3d_median == 100.0


def test_same_day_two_re_reconciles_keep_commit_plan(tmp_path: Path):
    """Unchanged 0621: first and second same-day re-reconcile both match the commit plan."""
    day = "2026-12-31"
    prior = _ahnlab_prior()
    snap = _ahnlab_snap(low=352500.0)
    recon = reconcile_state(
        on_share_holdings=_ahnlab_holdings(),
        prior_state=prior,
        snapshot=snap,
        asof=day,
        market_asof={"KR": "2026-12-30", "US": "2026-12-30"},
        defer_hwm_raise=True,
    )
    commit = _decide(
        recon, snap, day, market_asof={"KR": "2026-12-30", "US": "2026-12-30"}
    )
    watch = [_ahnlab_watch()]
    commit_plan = build_execution_plan(
        commit.intents, commit.next_state, existing_auto_orders=watch
    )

    state_dir = tmp_path / "state"
    audit_dir = tmp_path / "audit"
    state_dir.mkdir()
    pre_path = portfolio_state_pre_path(audit_dir, day, 1)
    pre_path.parent.mkdir(parents=True, exist_ok=True)
    save_portfolio_state(recon, pre_path)
    append_ops_record(state_dir, {"event": "commit", "date": day, "run_id": 1})
    live = _copy_state(commit.next_state)

    plans = []
    for _ in range(2):
        start, from_pre = resolve_same_day_reconcile_prior(
            committed=False,
            run_id=1,
            date=day,
            audit_dir=audit_dir,
            live_state=live,
            state_dir=state_dir,
        )
        assert from_pre is True
        again_recon = reconcile_state(
            on_share_holdings=_ahnlab_holdings(),
            prior_state=start,
            snapshot=snap,
            asof=day,
            market_asof={"KR": "2026-12-30", "US": "2026-12-30"},
            defer_hwm_raise=True,
            share_drop_confirms_trail=from_pre,
            committed_plan={"reason_by_ticker": dict(commit.reason_by_ticker or {})},
            prior_auto_orders=watch,
            current_auto_orders=watch,
            current_watch_markets=("KR",),
        )
        again = _decide(
            again_recon, snap, day, market_asof={"KR": "2026-12-30", "US": "2026-12-30"}
        )
        plans.append(
            build_execution_plan(
                again.intents, again.next_state, existing_auto_orders=watch
            )
        )
        assert again.reason_by_ticker.get("053800.KQ") == ReasonCode.EXIT_MISSED_TRAILING.value
    assert _plan_sig(plans[0]) == _plan_sig(commit_plan)
    assert _plan_sig(plans[1]) == _plan_sig(commit_plan)


def test_same_day_recommit_re_reconcile_starts_from_last_pre(tmp_path: Path):
    day = "2026-12-31"
    state_dir = tmp_path / "state"
    audit_dir = tmp_path / "audit"
    state_dir.mkdir()
    pre1 = _ahnlab_prior()
    pre2 = _copy_state(pre1)
    pre2.positions["053800.KQ"].shares = 1
    live = _copy_state(pre1)
    live.positions["053800.KQ"].shares = 2
    p1 = portfolio_state_pre_path(audit_dir, day, 1)
    p2 = portfolio_state_pre_path(audit_dir, day, 2)
    p1.parent.mkdir(parents=True, exist_ok=True)
    p2.parent.mkdir(parents=True, exist_ok=True)
    save_portfolio_state(pre1, p1)
    save_portfolio_state(pre2, p2)
    append_ops_record(state_dir, {"event": "commit", "date": day, "run_id": 1})
    append_ops_record(
        state_dir,
        {"event": "commit_cancel", "date": day, "run_id": 1, "cancelled_run_id": 1},
    )
    append_ops_record(state_dir, {"event": "commit", "date": day, "run_id": 2})
    start, from_pre = resolve_same_day_reconcile_prior(
        committed=False,
        run_id=2,
        date=day,
        audit_dir=audit_dir,
        live_state=live,
        state_dir=state_dir,
    )
    assert from_pre is True
    assert start.positions["053800.KQ"].shares == 1


def test_unfilled_trail_lock_restores_arm_and_registers_missing_watch():
    """Cancelled missed-trail sell with unchanged shares must re-arm and REGISTER."""
    prior = _ahnlab_prior()
    snap = _ahnlab_snap(low=352500.0)
    recon = reconcile_state(
        on_share_holdings=_ahnlab_holdings(),
        prior_state=prior,
        snapshot=snap,
        asof="2026-12-31",
        market_asof={"KR": "2026-12-30", "US": "2026-12-30"},
        defer_hwm_raise=True,
    )
    fired = _decide(
        recon, snap, "2026-12-31", market_asof={"KR": "2026-12-30", "US": "2026-12-30"}
    )
    locked = fired.next_state.positions["053800.KQ"]
    assert fired.reason_by_ticker.get("053800.KQ") == ReasonCode.EXIT_MISSED_TRAILING.value
    assert locked.trailing_disarmed is True
    assert locked.shares < 2

    restored = reconcile_state(
        on_share_holdings=_ahnlab_holdings(),
        prior_state=fired.next_state,
        snapshot=snap,
        asof="2027-01-01",
        market_asof={"KR": "2026-12-31", "US": "2026-12-31"},
        defer_hwm_raise=True,
    )
    pos = restored.positions["053800.KQ"]
    assert pos.shares == 2
    assert pos.highest_3d_median == 379500.0
    assert pos.trailing_armed is True
    assert pos.trailing_disarmed is False
    assert pos.trailing_sold is True
    assert pos.prev_hwm == 370000.0
    plan = build_execution_plan([], restored, existing_auto_orders=[])
    diffs = [d for d in plan.trailing_auto_orders if d.ticker == "053800.KQ"]
    assert len(diffs) == 1
    assert diffs[0].action == "REGISTER"
    assert diffs[0].target_qty == 1
    assert diffs[0].target_trigger == 352500.0


def test_confirmed_trail_share_drop_stays_disarmed_without_watch():
    """A real partial trail fill stays in T2 wait even if the watch is gone."""
    prior = _ahnlab_prior()
    snap = _ahnlab_snap(low=352500.0)
    recon = reconcile_state(
        on_share_holdings=_ahnlab_holdings(),
        prior_state=prior,
        snapshot=snap,
        asof="2026-12-31",
        market_asof={"KR": "2026-12-30", "US": "2026-12-30"},
        defer_hwm_raise=True,
    )
    fired = _decide(
        recon, snap, "2026-12-31", market_asof={"KR": "2026-12-30", "US": "2026-12-30"}
    )
    remain = int(fired.next_state.positions["053800.KQ"].shares)
    holdings = dict(_ahnlab_holdings())
    holdings["053800.KQ"] = dict(holdings["053800.KQ"])
    holdings["053800.KQ"]["shares"] = remain
    filled = reconcile_state(
        on_share_holdings=holdings,
        prior_state=fired.next_state,
        snapshot=snap,
        asof="2027-01-01",
        market_asof={"KR": "2026-12-31", "US": "2026-12-31"},
        defer_hwm_raise=True,
    )
    pos = filled.positions["053800.KQ"]
    assert pos.shares == remain
    assert pos.trailing_sold is True
    assert pos.trailing_disarmed is True
    assert pos.trailing_armed is False
    plan = build_execution_plan([], filled, existing_auto_orders=[])
    assert [d for d in plan.trailing_auto_orders if d.ticker == "053800.KQ"] == []
