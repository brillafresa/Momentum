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
