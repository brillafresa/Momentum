"""Offline tests for strategy.state_reconciler."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from strategy.models import PortfolioState, PositionState, SlotStatus
from strategy.state_reconciler import (
    load_portfolio_state,
    reconcile_state,
    save_portfolio_state,
)


def _snap(**rows) -> pd.DataFrame:
    return pd.DataFrame.from_dict(rows, orient="index")


def test_auto_init_missing_on_shares():
    holdings = {
        "AAA": {"shares": 10, "avg_price": 100.0, "cost_basis_krw": 1000.0, "name": "Aaa"},
    }
    snap = _snap(AAA={"MED3": 110.0, "Close": 108.0, "Low": 105.0})
    state = reconcile_state(
        on_share_holdings=holdings,
        prior_state=PortfolioState(),
        snapshot=snap,
        asof="2026-12-12",
    )
    pos = state.positions["AAA"]
    assert pos.slot_status == SlotStatus.IN.value
    assert pos.shares == 10
    assert pos.highest_3d_median == 110.0
    assert pos.trailing_sold is False
    assert pos.trailing_armed is True  # 110 >= 100*1.10


def test_drop_vanished_clears_trailing_lock():
    prior = PortfolioState(
        positions={
            "AAA": PositionState(
                ticker="AAA",
                shares=5,
                avg_price=100.0,
                highest_3d_median=120.0,
                trailing_sold=True,
            ),
            "BBB": PositionState(ticker="BBB", shares=3, avg_price=50.0),
        }
    )
    holdings = {"BBB": {"shares": 3, "avg_price": 50.0, "cost_basis_krw": 150.0}}
    state = reconcile_state(
        on_share_holdings=holdings,
        prior_state=prior,
        snapshot=_snap(BBB={"MED3": 55.0, "Close": 54.0}),
    )
    assert "AAA" not in state.positions
    assert "BBB" in state.positions


def test_defer_hwm_raise_keeps_prior_hwm_for_decision():
    prior = PortfolioState(
        positions={
            "AAA": PositionState(
                ticker="AAA",
                shares=10,
                avg_price=100.0,
                cost_basis_krw=1000.0,
                highest_3d_median=105.0,
                trailing_armed=True,
                trailing_sold=False,
            )
        }
    )
    holdings = {"AAA": {"shares": 10, "avg_price": 100.0, "cost_basis_krw": 1000.0}}
    snap = _snap(AAA={"MED3": 112.0, "Close": 111.0, "Low": 110.0})
    state = reconcile_state(
        on_share_holdings=holdings,
        prior_state=prior,
        snapshot=snap,
        defer_hwm_raise=True,
    )
    pos = state.positions["AAA"]
    assert pos.highest_3d_median == 105.0
    assert pos.trailing_armed is True
    assert pos.shares == 10


def test_hwm_raises_when_not_fired():
    prior = PortfolioState(
        positions={
            "AAA": PositionState(
                ticker="AAA",
                shares=10,
                avg_price=100.0,
                cost_basis_krw=1000.0,
                highest_3d_median=105.0,
                trailing_sold=False,
            )
        }
    )
    holdings = {"AAA": {"shares": 10, "avg_price": 100.0, "cost_basis_krw": 1000.0}}
    snap = _snap(AAA={"MED3": 112.0, "Close": 111.0, "Low": 110.0})
    state = reconcile_state(
        on_share_holdings=holdings, prior_state=prior, snapshot=snap
    )
    assert state.positions["AAA"].highest_3d_median == 112.0


def test_missed_trailing_fill_when_shares_down():
    prior = PortfolioState(
        positions={
            "AAA": PositionState(
                ticker="AAA",
                shares=10,
                avg_price=100.0,
                cost_basis_krw=1000.0,
                highest_3d_median=120.0,  # armed: 120 >= 110
                trailing_sold=False,
            )
        }
    )
    holdings = {"AAA": {"shares": 6, "avg_price": 100.0, "cost_basis_krw": 600.0}}
    prior_snap = _snap(AAA={"Low": 110.0, "MED3": 118.0})  # 110 <= 120*0.93=111.6
    snap = _snap(AAA={"MED3": 115.0, "Close": 114.0, "Low": 112.0})
    state = reconcile_state(
        on_share_holdings=holdings,
        prior_state=prior,
        snapshot=snap,
        prior_snapshot=prior_snap,
    )
    pos = state.positions["AAA"]
    assert pos.trailing_sold is True
    assert pos.shares == 6
    assert pos.highest_3d_median == 115.0
    assert pos.prev_hwm == 120.0


def test_missed_trailing_flag_when_shares_unchanged():
    prior = PortfolioState(
        positions={
            "AAA": PositionState(
                ticker="AAA",
                shares=10,
                avg_price=100.0,
                cost_basis_krw=1000.0,
                highest_3d_median=120.0,
                trailing_sold=False,
            )
        }
    )
    holdings = {"AAA": {"shares": 10, "avg_price": 100.0, "cost_basis_krw": 1000.0}}
    prior_snap = _snap(AAA={"Low": 110.0, "MED3": 118.0})
    snap = _snap(AAA={"MED3": 119.0, "Close": 118.0})
    state = reconcile_state(
        on_share_holdings=holdings,
        prior_state=prior,
        snapshot=snap,
        prior_snapshot=prior_snap,
    )
    assert state.positions["AAA"].missed_trailing is True
    assert state.positions["AAA"].trailing_sold is False


def test_load_save_roundtrip(tmp_path: Path):
    state = PortfolioState(
        asof="2026-12-12",
        positions={"AAA": PositionState(ticker="AAA", shares=1, avg_price=10.0)},
    )
    path = tmp_path / "portfolio_state.json"
    save_portfolio_state(state, path)
    loaded = load_portfolio_state(path)
    assert loaded.asof == "2026-12-12"
    assert loaded.positions["AAA"].shares == 1
    assert json.loads(path.read_text(encoding="utf-8"))["asof"] == "2026-12-12"


def _placeholder(ticker: str, market: str, entry_asof: str) -> PositionState:
    return PositionState(
        ticker=ticker,
        market=market,
        shares=0,
        entry_date=entry_asof,
        entry_market_asof=entry_asof,
        post_entry_closes=[],
    )


def _fill(ticker: str, market: str) -> dict:
    return {ticker: {"shares": 10, "avg_price": 100.0, "cost_basis_krw": 1000.0, "market": market}}


def _bar(ticker: str, asof: str, close: float, med3: float) -> pd.DataFrame:
    return pd.DataFrame.from_dict(
        {ticker: {"AsOf_Date": asof, "Close": close, "Low": close, "MED3": med3}},
        orient="index",
    )


def test_kr_placeholder_fill_uses_only_post_entry_closes():
    t = "005930.KS"
    state = PortfolioState(positions={t: _placeholder(t, "KR", "2026-12-29")})
    holdings = _fill(t, "KR")

    state = reconcile_state(
        on_share_holdings=holdings, prior_state=state,
        snapshot=_bar(t, "2026-12-29", 120.0, 120.0), asof="2026-12-30",
    )
    pos = state.positions[t]
    assert pos.shares == 10
    assert pos.post_entry_closes == []
    assert pos.highest_3d_median == 0.0
    assert pos.trailing_armed is False

    for asof, close, expected, n in (
        ("2026-12-30", 102.0, 102.0, 1),
        ("2026-12-31", 106.0, 104.0, 2),
        ("2027-01-04", 112.0, 106.0, 3),
    ):
        snap = _bar(t, asof, close, 115.0)
        state = reconcile_state(on_share_holdings=holdings, prior_state=state, snapshot=snap)
        again = reconcile_state(on_share_holdings=holdings, prior_state=state, snapshot=snap)
        pos = again.positions[t]
        assert len(pos.post_entry_closes) == n
        assert pos.post_entry_closes == state.positions[t].post_entry_closes
        assert pos.highest_3d_median == expected
        assert pos.trailing_armed is False
        state = again


def test_us_overnight_fill_uses_only_fill_day_close():
    state = PortfolioState(positions={"AAA": _placeholder("AAA", "US", "2026-12-28")})
    out = reconcile_state(
        on_share_holdings=_fill("AAA", "US"),
        prior_state=state,
        snapshot=_bar("AAA", "2026-12-29", 101.0, 118.0),
        asof="2026-12-30",
        market_asof={"KR": "2026-12-29", "US": "2026-12-29"},
    )
    pos = out.positions["AAA"]
    assert pos.post_entry_closes == [{"asof": "2026-12-29", "close": 101.0}]
    assert pos.highest_3d_median == 101.0
    assert pos.trailing_armed is False


def test_market_asof_dates_rows_without_asof_date():
    state = PortfolioState(positions={"AAA": _placeholder("AAA", "US", "2026-12-28")})
    snap = _snap(AAA={"MED3": 118.0, "Close": 103.0, "Low": 102.0})
    stale = reconcile_state(
        on_share_holdings=_fill("AAA", "US"), prior_state=state, snapshot=snap,
        market_asof={"KR": "2026-12-29", "US": "2026-12-28"},
    )
    assert stale.positions["AAA"].post_entry_closes == []
    fresh = reconcile_state(
        on_share_holdings=_fill("AAA", "US"), prior_state=state, snapshot=snap,
        market_asof={"KR": "2026-12-29", "US": "2026-12-29"},
    )
    assert fresh.positions["AAA"].post_entry_closes == [{"asof": "2026-12-29", "close": 103.0}]


def test_unfilled_placeholder_does_not_collect_closes():
    state = PortfolioState(positions={"AAA": _placeholder("AAA", "US", "2026-12-28")})
    out = reconcile_state(
        on_share_holdings={"AAA": {"shares": 0, "avg_price": 0.0}},
        prior_state=state,
        snapshot=_bar("AAA", "2026-12-29", 120.0, 120.0),
    )
    assert out.positions["AAA"].post_entry_closes == []
    assert out.positions["AAA"].highest_3d_median == 0.0


def test_new_ticker_in_live_ledger_starts_post_entry_closes():
    prior = PortfolioState(positions={"BBB": PositionState(ticker="BBB", shares=3, avg_price=50.0)})
    holdings = {**_fill("AAA", "US"), "BBB": {"shares": 3, "avg_price": 50.0}}
    snap = pd.concat([_bar("AAA", "2026-12-29", 101.0, 120.0), _bar("BBB", "2026-12-29", 50.0, 50.0)])
    out = reconcile_state(on_share_holdings=holdings, prior_state=prior, snapshot=snap)
    pos = out.positions["AAA"]
    assert pos.post_entry_closes == [{"asof": "2026-12-29", "close": 101.0}]
    assert pos.highest_3d_median == 101.0
    assert pos.trailing_armed is False
    assert out.positions["BBB"].post_entry_closes is None

    missing = reconcile_state(on_share_holdings=_fill("AAA", "US"), prior_state=prior)
    assert missing.positions["AAA"].post_entry_closes == []
    assert missing.positions["AAA"].highest_3d_median == 0.0
    assert missing.positions["AAA"].trailing_armed is False

    boot = reconcile_state(
        on_share_holdings=_fill("AAA", "US"), prior_state=PortfolioState(), snapshot=snap
    )
    assert boot.positions["AAA"].post_entry_closes is None
    assert boot.positions["AAA"].highest_3d_median == 120.0


def test_reconciler_arms_on_current_med3_and_keeps_hwm():
    prior = PortfolioState(
        positions={"AAA": PositionState(
            ticker="AAA", shares=10, avg_price=100.0, highest_3d_median=115.0, trailing_armed=True,
        )}
    )
    out = reconcile_state(
        on_share_holdings=_fill("AAA", "US"), prior_state=prior,
        snapshot=_bar("AAA", "2026-12-29", 108.0, 108.0),
    )
    pos = out.positions["AAA"]
    assert pos.highest_3d_median == 115.0
    assert pos.trailing_armed is False
    assert pos.trailing_disarmed is False


def test_missed_trailing_uses_prior_med3_with_hwm_fallback():
    prior = PortfolioState(
        positions={"AAA": PositionState(
            ticker="AAA", shares=10, avg_price=100.0, highest_3d_median=115.0,
        )}
    )
    snap = _snap(AAA={"MED3": 108.0, "Close": 108.0, "Low": 107.0})
    holdings = _fill("AAA", "US")
    out = reconcile_state(
        on_share_holdings=holdings, prior_state=prior, snapshot=snap,
        prior_snapshot=_snap(AAA={"Low": 106.0, "MED3": 108.0}),
    )
    assert out.positions["AAA"].missed_trailing is False
    fallback = reconcile_state(
        on_share_holdings=holdings, prior_state=prior, snapshot=snap,
        prior_snapshot=_snap(AAA={"Low": 106.0}),
    )
    assert fallback.positions["AAA"].missed_trailing is True


def test_reconciler_t2_dip_and_recovery_keeps_rearmed_state():
    prior = PortfolioState(
        positions={"AAA": PositionState(
            ticker="AAA", shares=10, avg_price=100.0, highest_3d_median=115.0,
            trailing_sold=True, prev_hwm=120.0,
        )}
    )
    assert prior.positions["AAA"].trailing_disarmed is True
    state = prior
    for med3, armed in ((125.0, True), (108.0, False), (112.0, True)):
        state = reconcile_state(
            on_share_holdings=_fill("AAA", "US"), prior_state=state,
            snapshot=_snap(AAA={"MED3": med3, "Close": med3, "Low": med3}),
        )
        pos = state.positions["AAA"]
        assert pos.trailing_armed is armed
        assert pos.trailing_disarmed is False


def test_reconciler_t2_uses_post_entry_med3():
    prior = PortfolioState(
        positions={"AAA": PositionState(
            ticker="AAA", shares=10, avg_price=100.0, highest_3d_median=115.0,
            trailing_sold=True, prev_hwm=120.0, entry_market_asof="2026-12-28",
            post_entry_closes=[{"asof": "2026-12-29", "close": 112.0}],
        )}
    )
    out = reconcile_state(
        on_share_holdings=_fill("AAA", "US"), prior_state=prior,
        snapshot=_bar("AAA", "2026-12-30", 114.0, 130.0),
    )
    pos = out.positions["AAA"]
    assert pos.trailing_armed is False
    assert pos.trailing_disarmed is True
    assert pos.highest_3d_median == 115.0


def _armed_share_drop_prior() -> PortfolioState:
    return PortfolioState(
        positions={
            "AAA": PositionState(
                ticker="AAA",
                shares=10,
                avg_price=100.0,
                cost_basis_krw=1000.0,
                highest_3d_median=120.0,
                trailing_armed=True,
                trailing_sold=False,
                trailing_disarmed=False,
                prev_hwm=None,
            )
        }
    )


def _armed_watch() -> dict:
    return {"ticker": "AAA", "market": "US"}


def test_share_drop_without_trail_evidence_is_ordinary_sell():
    """Partial reserved sell must not lock the trail or store prev_hwm."""
    prior = _armed_share_drop_prior()
    holdings = {"AAA": {"shares": 6, "avg_price": 100.0, "cost_basis_krw": 600.0}}
    snap = _snap(AAA={"MED3": 118.0, "Close": 117.0, "Low": 116.0})
    state = reconcile_state(
        on_share_holdings=holdings,
        prior_state=prior,
        snapshot=snap,
        defer_hwm_raise=True,
        share_drop_confirms_trail=True,
        committed_plan={"reason_by_ticker": {"AAA": "FORCE_LIQ"}, "emergency_sells": []},
        prior_auto_orders=[_armed_watch()],
        current_auto_orders=[_armed_watch()],
        current_watch_markets=("US",),
    )
    pos = state.positions["AAA"]
    assert pos.shares == 6
    assert pos.trailing_sold is False
    assert pos.trailing_disarmed is False
    assert pos.prev_hwm is None
    assert pos.highest_3d_median == 120.0


def test_share_drop_with_committed_missed_trail_confirms_fill():
    prior = _armed_share_drop_prior()
    holdings = {"AAA": {"shares": 6, "avg_price": 100.0, "cost_basis_krw": 600.0}}
    snap = _snap(AAA={"MED3": 115.0, "Close": 114.0, "Low": 112.0})
    state = reconcile_state(
        on_share_holdings=holdings,
        prior_state=prior,
        snapshot=snap,
        defer_hwm_raise=True,
        share_drop_confirms_trail=True,
        committed_plan={"reason_by_ticker": {"AAA": "EXIT_MISSED_TRAILING"}},
        prior_auto_orders=[_armed_watch()],
        current_auto_orders=[_armed_watch()],
        current_watch_markets=("US",),
    )
    pos = state.positions["AAA"]
    assert pos.trailing_sold is True
    assert pos.prev_hwm == 120.0
    assert pos.trailing_disarmed is True


def test_share_drop_with_vanished_watch_confirms_fill():
    prior = _armed_share_drop_prior()
    holdings = {"AAA": {"shares": 6, "avg_price": 100.0, "cost_basis_krw": 600.0}}
    snap = _snap(AAA={"MED3": 115.0, "Close": 114.0, "Low": 112.0})
    state = reconcile_state(
        on_share_holdings=holdings,
        prior_state=prior,
        snapshot=snap,
        defer_hwm_raise=True,
        share_drop_confirms_trail=True,
        committed_plan={"reason_by_ticker": {"AAA": "FORCE_LIQ"}},
        prior_auto_orders=[_armed_watch()],
        current_auto_orders=[],
        current_watch_markets=("US",),
    )
    pos = state.positions["AAA"]
    assert pos.trailing_sold is True
    assert pos.prev_hwm == 120.0


def test_legacy_unfilled_trail_shares_restored_rearms_without_pending_fields():
    """Commit cut shares, then 0621 still shows the pre-sell quantity: undo the lock."""
    prior = PortfolioState(
        positions={
            "AAA": PositionState(
                ticker="AAA",
                shares=6,
                avg_price=100.0,
                cost_basis_krw=600.0,
                highest_3d_median=115.0,
                trailing_armed=False,
                trailing_sold=True,
                trailing_disarmed=True,
                prev_hwm=120.0,
            )
        }
    )
    holdings = {"AAA": {"shares": 10, "avg_price": 100.0, "cost_basis_krw": 1000.0}}
    snap = _snap(AAA={"MED3": 118.0, "Close": 117.0, "Low": 116.0})
    state = reconcile_state(
        on_share_holdings=holdings,
        prior_state=prior,
        snapshot=snap,
        defer_hwm_raise=True,
    )
    pos = state.positions["AAA"]
    assert pos.shares == 10
    assert pos.trailing_armed is True
    assert pos.trailing_disarmed is False
    assert pos.trailing_sold is True
    assert pos.highest_3d_median == 120.0
    assert pos.prev_hwm == 120.0


def test_watch_cancel_without_share_drop_does_not_confirm_trail():
    """Manual watch cancel with unchanged shares must not lock the trail."""
    prior = _armed_share_drop_prior()
    holdings = {"AAA": {"shares": 10, "avg_price": 100.0, "cost_basis_krw": 1000.0}}
    snap = _snap(AAA={"MED3": 118.0, "Close": 117.0, "Low": 116.0})
    state = reconcile_state(
        on_share_holdings=holdings,
        prior_state=prior,
        snapshot=snap,
        defer_hwm_raise=True,
        share_drop_confirms_trail=True,
        committed_plan={"reason_by_ticker": {"AAA": "FORCE_LIQ"}},
        prior_auto_orders=[_armed_watch()],
        current_auto_orders=[],
        current_watch_markets=("US",),
    )
    pos = state.positions["AAA"]
    assert pos.shares == 10
    assert pos.trailing_sold is False
    assert pos.trailing_disarmed is False
    assert pos.prev_hwm is None
    assert pos.highest_3d_median == 120.0
    assert pos.trailing_armed is True


def test_missing_watch_slot_is_not_treated_as_vanished_watch():
    """An unloaded 8570/9380 slot must not count as a filled-and-gone watch."""
    prior = _armed_share_drop_prior()
    holdings = {"AAA": {"shares": 6, "avg_price": 100.0, "cost_basis_krw": 600.0}}
    snap = _snap(AAA={"MED3": 118.0, "Close": 117.0, "Low": 116.0})
    state = reconcile_state(
        on_share_holdings=holdings,
        prior_state=prior,
        snapshot=snap,
        defer_hwm_raise=True,
        share_drop_confirms_trail=True,
        committed_plan={"reason_by_ticker": {"AAA": "FORCE_LIQ"}},
        prior_auto_orders=[_armed_watch()],
        current_auto_orders=[],
        current_watch_markets=(),
    )
    pos = state.positions["AAA"]
    assert pos.shares == 6
    assert pos.trailing_sold is False
    assert pos.trailing_disarmed is False
    assert pos.prev_hwm is None


def test_new_fields_survive_roundtrip_and_copy(tmp_path: Path):
    pos = PositionState(
        ticker="AAA", shares=6, avg_price=100.0, trailing_sold=True, trailing_armed=False,
        prev_hwm=120.0, trailing_disarmed=False, entry_market_asof="2026-12-28",
        post_entry_closes=[{"asof": "2026-12-29", "close": 101.0}],
    )
    empty = _placeholder("BBB", "US", "2026-12-28")
    state = PortfolioState(asof="2026-12-30", positions={"AAA": pos, "BBB": empty})
    path = tmp_path / "portfolio_state.json"
    save_portfolio_state(state, path)
    loaded = load_portfolio_state(path)
    assert loaded.positions["AAA"] == pos
    assert loaded.positions["BBB"].post_entry_closes == []
    copied = state.copy()
    copied.positions["AAA"].post_entry_closes[0]["close"] = 1.0
    assert pos.post_entry_closes[0]["close"] == 101.0
    assert copied.positions["AAA"].trailing_disarmed is False
