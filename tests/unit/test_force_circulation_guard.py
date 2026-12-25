"""Force-circulation as-of guard and pending BUY slot occupancy."""

from __future__ import annotations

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
from strategy.state_reconciler import reconcile_state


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


def _hold_row(**kw) -> dict:
    row = {
        "FMS": 8.0,
        "Tradeable": True,
        "Close": 110.0,
        "Low": 109.0,
        "MED3": 110.0,
        "Close_KRW": 110.0,
        "EMA20": 108.0,
        "EMA50": 105.0,
        "R_1M": 0.1,
    }
    row.update(kw)
    return row


def _weak_row(**kw) -> dict:
    row = {
        "FMS": 5.0,
        "Tradeable": True,
        "Close": 9.0,
        "Low": 8.5,
        "MED3": 9.0,
        "Close_KRW": 9.0,
        "EMA20": 12.0,
        "EMA50": 14.0,
        "R_1M": -0.3,
    }
    row.update(kw)
    return row


def _new_row(**kw) -> dict:
    row = {
        "FMS": 9.0,
        "Tradeable": True,
        "Close": 30.0,
        "Low": 29.0,
        "MED3": 30.0,
        "Close_KRW": 30.0,
        "EMA20": 28.0,
        "EMA50": 27.0,
        "R_1M": 0.25,
    }
    row.update(kw)
    return row


def _force_book() -> tuple[PortfolioState, pd.DataFrame, ChampionRules]:
    rules = ChampionRules(max_positions=2)
    state = PortfolioState(
        positions={
            "WEAK": _pos(
                "WEAK",
                shares=100,
                avg_price=10.0,
                cost_basis_krw=1000.0,
                highest_3d_median=10.0,
            ),
            "HOLD": _pos("HOLD"),
        }
    )
    snap = _snap({"WEAK": _weak_row(), "HOLD": _hold_row(), "NEW": _new_row()})
    return state, snap, rules


def _run(state, snap, rules, **kw):
    payload = dict(
        equity_krw=100_000_000,
        available_cash_krw=0.0,
        snapshot_df=snap,
        gates={"US": "NORMAL", "KR": "NORMAL"},
        rejected_tickers=[],
        rules=rules,
        asof="2026-12-25",
        market_asof={"KR": "2026-12-24", "US": "2026-12-24"},
    )
    payload.update(kw)
    return run_daily_decision(state, **payload)


def _buy_reservation(ticker: str) -> ReservationOrder:
    return ReservationOrder(
        ticker=ticker,
        name=ticker,
        market="US",
        side="BUY",
        qty=5.0,
        filled_qty=0.0,
        status="정상",
        reservation_id="b1",
        target_date="2026-12-26",
        is_error=False,
    )


def test_same_day_second_run_skips_force_circulation():
    state, snap, rules = _force_book()
    first = _run(state, snap, rules, dry_run=False)
    assert first.next_state.positions["WEAK"].out_reason == OutReason.SELL_FORCE.value
    assert first.next_state.meta["force_circulation_last_asof"] == "2026-12-25"
    assert "WEAK" in first.next_state.meta["force_displaced_tickers"]
    assert first.diagnostics["force_circulation_skipped_reason"] is None

    second = _run(first.next_state, snap, rules, dry_run=False)
    assert second.diagnostics["force_circulation_skipped_reason"] == "same_asof"
    assert second.next_state.positions["HOLD"].is_in
    assert second.next_state.positions["HOLD"].out_reason is None
    assert "HOLD" not in (second.diagnostics.get("displaced_today") or [])


def test_afternoon_kr_asof_refresh_same_calendar_asof_still_skips():
    state, snap, rules = _force_book()
    first = _run(state, snap, rules, dry_run=False)
    second = _run(
        first.next_state,
        snap,
        rules,
        dry_run=False,
        asof="2026-12-25",
        market_asof={"KR": "2026-12-25", "US": "2026-12-24"},
    )
    assert second.diagnostics["force_circulation_skipped_reason"] == "same_asof"
    assert second.next_state.positions["HOLD"].is_in


def test_weekend_stale_market_asof_skips_force_circulation():
    state, snap, rules = _force_book()
    first = _run(
        state,
        snap,
        rules,
        dry_run=False,
        asof="2026-12-25",
        market_asof={"KR": "2026-12-25", "US": "2026-12-25"},
    )
    weekend = _run(
        first.next_state,
        snap,
        rules,
        dry_run=False,
        asof="2026-12-26",
        market_asof={"KR": "2026-12-25", "US": "2026-12-25"},
    )
    assert weekend.diagnostics["force_circulation_skipped_reason"] == "stale_market_asof"
    assert weekend.next_state.positions["HOLD"].is_in


def test_next_session_unlocks_force_circulation():
    state, snap, rules = _force_book()
    first = _run(
        state,
        snap,
        rules,
        dry_run=False,
        asof="2026-12-25",
        market_asof={"KR": "2026-12-25", "US": "2026-12-24"},
    )
    nxt = _run(
        first.next_state,
        snap,
        rules,
        dry_run=False,
        asof="2026-12-28",
        market_asof={"KR": "2026-12-28", "US": "2026-12-26"},
    )
    assert nxt.diagnostics["force_circulation_skipped_reason"] is None
    assert nxt.next_state.positions["HOLD"].out_reason == OutReason.SELL_FORCE.value


def test_same_day_readmit_blocked_for_displaced_ticker():
    state, snap, rules = _force_book()
    first = _run(state, snap, rules, dry_run=False)
    recovered = snap.copy()
    recovered.loc["WEAK"] = pd.Series(_new_row(FMS=9.5, Close=12.0, Close_KRW=12.0, MED3=12.0))
    second = _run(first.next_state, recovered, rules, dry_run=False)
    assert second.diagnostics["force_circulation_skipped_reason"] == "same_asof"
    assert second.next_state.positions["WEAK"].is_selling
    assert second.reason_by_ticker.get("WEAK") != ReasonCode.READMIT.value
    assert "WEAK" in (second.diagnostics.get("displaced_today") or [])


def test_commit_cancel_restore_allows_step4_again():
    pre, snap, rules = _force_book()
    committed = _run(pre, snap, rules, dry_run=False)
    assert committed.next_state.meta.get("force_circulation_last_asof") == "2026-12-25"

    restored = pre.copy()
    assert restored.meta == {}
    again = _run(restored, snap, rules, dry_run=True)
    assert again.diagnostics["force_circulation_skipped_reason"] is None
    assert again.next_state.positions["WEAK"].out_reason == OutReason.SELL_FORCE.value
    buys = [i.ticker for i in again.intents if i.side == "BUY"]
    assert "NEW" in buys


def test_empty_meta_and_market_asof_none_parity():
    state, snap, rules = _force_book()
    baseline = run_daily_decision(
        state,
        100_000_000,
        0.0,
        snap,
        {"US": "NORMAL"},
        [],
        rules=rules,
        asof="2026-12-12",
    )
    guarded = run_daily_decision(
        state.copy(),
        100_000_000,
        0.0,
        snap,
        {"US": "NORMAL"},
        [],
        rules=rules,
        asof="2026-12-12",
        market_asof=None,
    )
    assert baseline.next_state.positions["WEAK"].out_reason == OutReason.SELL_FORCE.value
    assert guarded.next_state.positions["WEAK"].out_reason == OutReason.SELL_FORCE.value
    assert [i.ticker for i in baseline.intents if i.side == "BUY"] == [
        i.ticker for i in guarded.intents if i.side == "BUY"
    ]
    assert guarded.diagnostics["force_circulation_skipped_reason"] is None

    committed_like = guarded.next_state.copy()
    empty_asof = run_daily_decision(
        committed_like,
        100_000_000,
        0.0,
        snap,
        {"US": "NORMAL"},
        [],
        rules=rules,
        asof="",
        market_asof=None,
    )
    assert committed_like.meta.get("force_circulation_last_asof") == "2026-12-12"
    assert empty_asof.diagnostics["force_circulation_skipped_reason"] is None


def test_dry_run_skip_still_recomputes_step4_before_commit():
    state, snap, rules = _force_book()
    preview = _run(state, snap, rules, dry_run=True)
    assert preview.diagnostics["force_circulation_skipped_reason"] is None
    assert preview.next_state.positions["WEAK"].out_reason == OutReason.SELL_FORCE.value
    skip_again = _run(state.copy(), snap, rules, dry_run=True)
    assert skip_again.next_state.positions["WEAK"].out_reason == OutReason.SELL_FORCE.value
    assert skip_again.diagnostics["force_circulation_skipped_reason"] is None


def test_pending_buy_occupies_in_slot_and_is_not_reselected():
    rules = ChampionRules(max_positions=2)
    state = PortfolioState(positions={"HOLD": _pos("HOLD")})
    snap = _snap(
        {
            "HOLD": _hold_row(),
            "PEND": _new_row(FMS=9.5),
            "NEW": _new_row(FMS=9.0),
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
        open_reservations=[_buy_reservation("PEND")],
    )
    assert res.diagnostics["pending_entry_buys"] == ["PEND"]
    buys = [i.ticker for i in res.intents if i.side == "BUY"]
    assert "PEND" not in buys
    assert "NEW" not in buys
    pending_pos = res.next_state.positions["PEND"]
    assert pending_pos.is_in
    assert pending_pos.shares == 0
    in_slots = sum(1 for p in res.next_state.positions.values() if p.is_in)
    assert in_slots <= 2


def test_reconcile_keeps_prior_force_circulation_meta():
    prior = PortfolioState(
        asof="2026-12-25",
        positions={"HOLD": _pos("HOLD", shares=10)},
        meta={
            "force_circulation_last_asof": "2026-12-25",
            "force_circulation_last_market_asof": {"KR": "2026-12-24", "US": "2026-12-24"},
            "force_displaced_asof": "2026-12-25",
            "force_displaced_tickers": ["WEAK"],
        },
    )
    recon = reconcile_state(
        on_share_holdings={
            "HOLD": {
                "shares": 10,
                "avg_price": 100.0,
                "cost_basis_krw": 1000.0,
                "name": "Hold",
                "market": "US",
            }
        },
        prior_state=prior,
        snapshot=_snap({"HOLD": _hold_row()}),
        asof="2026-12-25",
    )
    assert recon.meta["force_circulation_last_asof"] == "2026-12-25"
    assert recon.meta["force_displaced_tickers"] == ["WEAK"]
