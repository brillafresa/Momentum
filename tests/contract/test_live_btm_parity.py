"""Offline live-path contracts for v6.0.11 parity fixes, v6.1.0 T2 rearm,
v6.1.1 raw-Close decision MED3/EMA, v6.1.15 MED3 arming and post-entry closes,
and v6.1.16 prior-HWM fire check.

These checks do not call the network or ``run_daily_batch``.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from core.indicators import ema, rolling_close_median
from run_daily_batch import _voo_krw_series, build_snapshot_frame, upsert_breadth_history
from strategy.decision_engine import run_daily_decision
from strategy.hts_parser import parse_0621
from strategy.models import (
    AutoWatchOrder,
    PortfolioState,
    PositionState,
    ReasonCode,
    SlotStatus,
)
from strategy.order_planner import build_execution_plan
from strategy.regime import RegimeState, evaluate_breadth_from_universe
from strategy.rules import ChampionRules
from strategy.state_reconciler import load_portfolio_state, reconcile_state
from strategy.trailing import effective_post_entry_med3, trail_can_fire


def _mom(symbols: list[str]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "FMS": [8.0] * len(symbols),
            "Tradeable": [True] * len(symbols),
            "Filter_Status": ["OK"] * len(symbols),
        },
        index=pd.Index(symbols, name="Symbol"),
    )


def test_voo_index_gate_applies_fx_once():
    idx = pd.bdate_range("2026-01-02", periods=5)
    native = pd.Series([600.0, 610.0, 620.0, 630.0, 640.0], index=idx)
    fx = pd.Series(1400.0, index=idx)
    krw_panel = pd.DataFrame({"VOO": native * fx})
    series = _voo_krw_series(krw_panel, fx)
    assert series is not None
    assert float(series.iloc[-1]) == 640.0 * 1400.0
    assert float(series.iloc[-1]) != 640.0 * 1400.0 * 1400.0
    assert 800_000.0 < float(series.iloc[-1]) < 1_000_000.0


def test_missing_us_ohlc_close_stays_non_krw_and_skips_hard_stop_and_g1():
    idx = pd.bdate_range("2026-08-03", periods=80)
    native = pd.Series(np.linspace(96.0, 80.0, 80), index=idx)  # below 100*0.88 if Close were native
    prices_native = native.to_frame("AAA")
    prices_krw = (native * 1350.0).to_frame("AAA")
    snap = build_snapshot_frame(
        mom=_mom(["AAA"]),
        prices_krw=prices_krw,
        ohlc=None,
        fx_to_krw={"AAA": 1350.0},
        asof_by_symbol={"AAA": date(2026, 12, 18)},
        prices_native=prices_native,
    )
    row = snap.loc["AAA"]
    assert pd.isna(row["Close"])
    assert float(row["Close_KRW"]) == pytest_approx(float(native.iloc[-1]) * 1350.0)
    assert float(row["FX_to_KRW"]) == pytest_approx(1350.0)
    # Native EMA stays USD-scale; a KRW Close would sit far above the mid.
    assert 50.0 < float(row["EMA20"]) < 200.0

    state = PortfolioState(
        positions={
            "AAA": PositionState(
                ticker="AAA",
                market="US",
                slot_status=SlotStatus.IN.value,
                shares=10,
                avg_price=100.0,
                cost_basis_krw=1_350_000.0,
                highest_3d_median=float(row["MED3"]),
            )
        }
    )
    extra = snap.iloc[0:0].copy()
    extra.loc["NEW"] = {
        "Symbol": "NEW",
        "Market": "US",
        "FMS": 12.0,
        "Tradeable": True,
        "Filter_Status": "OK",
        "Close": 50.0,
        "Low": 49.0,
        "EMA20": 48.0,
        "EMA50": 47.0,
        "EMA200": 40.0,
        "MED3": 49.5,
        "R_1M": 0.05,
        "FX_to_KRW": 1350.0,
        "Close_KRW": 50.0 * 1350.0,
        "AsOf_Date": date(2026, 12, 18),
    }
    snap2 = pd.concat([snap, extra])
    res = run_daily_decision(
        state,
        equity_krw=100_000_000,
        available_cash_krw=0.0,
        snapshot_df=snap2,
        gates={"US": "NORMAL", "KR": "NORMAL"},
        rejected_tickers=[],
        asof="2026-12-18",
    )
    assert res.reason_by_ticker.get("AAA") != ReasonCode.EXIT_HARD_STOP.value
    assert res.reason_by_ticker.get("AAA") != ReasonCode.FORCE_LIQ_G1.value
    assert "AAA" in res.next_state.positions


def test_us_r1m_uses_native_close_21_row_ratio_not_fx_path():
    idx = pd.bdate_range("2026-08-03", periods=40)
    native_close = pd.Series(np.linspace(100.0, 110.0, 40), index=idx)
    # FX drifts, so the KRW-panel 21-row return differs from the native Close return.
    fx = pd.Series(np.linspace(1200.0, 1500.0, 40), index=idx)
    prices_native = native_close.to_frame("AAA")
    prices_krw = (native_close * fx).to_frame("AAA")
    ohlc = pd.DataFrame(
        {
            ("AAA", "High"): native_close * 1.01,
            ("AAA", "Low"): native_close * 0.99,
            ("AAA", "Close"): native_close,
        },
        index=idx,
    )
    snap = build_snapshot_frame(
        mom=_mom(["AAA"]),
        prices_krw=prices_krw,
        ohlc=ohlc,
        fx_to_krw={"AAA": float(fx.iloc[-1])},
        asof_by_symbol={"AAA": date(2026, 12, 18)},
        prices_native=prices_native,
    )
    native_r = float(native_close.iloc[-1] / native_close.iloc[-22] - 1.0)
    krw_r = float(prices_krw["AAA"].iloc[-1] / prices_krw["AAA"].iloc[-22] - 1.0)
    assert native_r != pytest_approx(krw_r)
    assert float(snap.loc["AAA", "R_1M"]) == pytest_approx(native_r)
    assert float(snap.loc["AAA", "R_1M"]) != pytest_approx(krw_r)


def test_snapshot_med3_ema_use_raw_close_when_adj_diverges():
    """Parity: decision MED3/EMA follow OHLC raw Close, not Adj Close."""
    idx = pd.bdate_range("2026-08-03", periods=80)
    raw = pd.Series(np.linspace(96.0, 102.0, 80), index=idx)
    adj = raw * 0.90
    prices_native = adj.to_frame("AAA")
    prices_krw = (adj * 1350.0).to_frame("AAA")
    ohlc = pd.DataFrame(
        {
            ("AAA", "High"): raw * 1.01,
            ("AAA", "Low"): raw * 0.99,
            ("AAA", "Close"): raw,
        },
        index=idx,
    )
    ohlc.loc[idx[-1], ("AAA", "Low")] = 99.0
    snap = build_snapshot_frame(
        mom=_mom(["AAA"]),
        prices_krw=prices_krw,
        ohlc=ohlc,
        fx_to_krw={"AAA": 1350.0},
        asof_by_symbol={"AAA": date(2026, 12, 18)},
        prices_native=prices_native,
    )
    row = snap.loc["AAA"]
    assert float(row["Close"]) == pytest_approx(102.0)
    assert float(row["Low"]) == pytest_approx(99.0)
    assert float(row["Close_KRW"]) == pytest_approx(102.0 * 0.90 * 1350.0)
    assert float(row["MED3"]) == pytest_approx(float(rolling_close_median(raw, 3).iloc[-1]))
    assert float(row["EMA20"]) == pytest_approx(float(ema(raw, 20).iloc[-1]))
    assert float(row["EMA50"]) == pytest_approx(float(ema(raw, 50).iloc[-1]))
    assert float(row["MED3"]) != pytest_approx(float(rolling_close_median(adj, 3).iloc[-1]))
    assert float(row["EMA20"]) != pytest_approx(float(ema(adj, 20).iloc[-1]))
    assert float(row["EMA50"]) != pytest_approx(float(ema(adj, 50).iloc[-1]))


def test_empty_today_breadth_is_brake_zero_even_if_history_exists():
    hist = pd.DataFrame(
        {
            "date": pd.bdate_range("2026-10-01", periods=10),
            "breadth_ratio": [0.08] * 10,
            "breadth_count": [40] * 10,
        }
    )
    result, kept = evaluate_breadth_from_universe(pd.DataFrame(), hist)
    assert result.state == RegimeState.BRAKE_ZERO
    assert len(kept) == len(hist)

    empty_px = pd.DataFrame()
    hist2, filled, batch_res = upsert_breadth_history(
        hist,
        prices_krw=empty_px,
        ohlc=None,
        symbols=[],
        asof=pd.Timestamp("2026-12-18"),
        rules=ChampionRules(),
    )
    assert filled == 0
    assert batch_res.state == RegimeState.BRAKE_ZERO
    assert len(hist2) == len(hist)


def test_missing_us_0621_fx_does_not_store_usd_as_krw_cost(tmp_path: Path):
    csv_path = tmp_path / "0621.csv"
    csv_path.write_text(
        "종목명,종목번호,상품유형,보유량,평균단가,현재가,평가금액,통화\n"
        "테스트,AAA,해외주식,10,100,0,0,USD\n",
        encoding="utf-8",
    )
    holdings, _ignored, warnings = parse_0621(csv_path, {})
    assert len(holdings) == 1
    holding = holdings[0]
    assert holding.market == "US"
    assert holding.avg_price == 100.0
    usd_notional = 10 * 100.0
    assert holding.cost_basis_krw != usd_notional
    assert holding.implied_fx is None
    assert "us_missing_fx" in warnings
    assert warnings["us_missing_fx"][0]["ticker"] == "AAA"


def pytest_approx(value: float):
    import pytest

    return pytest.approx(value, rel=1e-6)


def _t2_snap(**kw) -> pd.DataFrame:
    row = {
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
    row.update(kw)
    return pd.DataFrame.from_dict({"AAA": row}, orient="index")


def test_t2_first_fire_matches_prior_lock_and_stores_prev_hwm():
    state = PortfolioState(
        positions={
            "AAA": PositionState(
                ticker="AAA",
                market="US",
                slot_status=SlotStatus.IN.value,
                shares=10,
                avg_price=100.0,
                cost_basis_krw=1000.0,
                highest_3d_median=120.0,
                trailing_armed=True,
            )
        }
    )
    res = run_daily_decision(
        state,
        100_000_000,
        50_000_000,
        _t2_snap(Close=112.0, Low=110.0, MED3=115.0, Close_KRW=112.0),
        {"US": "NORMAL"},
        [],
        asof="2026-12-12",
    )
    pos = res.next_state.positions["AAA"]
    assert pos.prev_hwm == 120.0
    assert pos.highest_3d_median == 115.0
    assert pos.trailing_sold is True
    assert pos.trailing_armed is False
    nxt = run_daily_decision(
        res.next_state,
        100_000_000,
        50_000_000,
        _t2_snap(Close=120.0, Low=119.0, MED3=120.0, Close_KRW=120.0),
        {"US": "NORMAL"},
        [],
        asof="2026-12-13",
    )
    held = nxt.next_state.positions["AAA"]
    assert held.trailing_armed is False  # MED3 == prev_hwm does not rearm
    assert [i for i in nxt.intents if i.side == "BUY"] == []
    assert nxt.reason_by_ticker.get("AAA") == ReasonCode.BLOCK_TRAILING_LOCK.value


def test_t2_rearm_emits_watch_and_keeps_add_block():
    state = PortfolioState(
        positions={
            "AAA": PositionState(
                ticker="AAA",
                market="US",
                shares=6,
                avg_price=100.0,
                cost_basis_krw=600.0,
                highest_3d_median=115.0,
                trailing_armed=False,
                trailing_sold=True,
                prev_hwm=120.0,
            )
        }
    )
    res = run_daily_decision(
        state,
        100_000_000,
        50_000_000,
        _t2_snap(Close=126.0, Low=125.0, MED3=125.0, Close_KRW=126.0),
        {"US": "NORMAL"},
        [],
        asof="2026-12-13",
    )
    pos = res.next_state.positions["AAA"]
    assert pos.trailing_armed is True
    assert pos.trailing_sold is True
    assert [i for i in res.intents if i.side == "BUY"] == []
    plan = build_execution_plan([], res.next_state, [])
    regs = [d for d in plan.trailing_auto_orders if d.ticker == "AAA"]
    assert regs and regs[0].action == "REGISTER"


def test_t2_sold_without_prev_hwm_stays_locked(tmp_path: Path):
    raw = {
        "asof": "2026-12-20",
        "positions": {
            "AAA": {
                "ticker": "AAA",
                "shares": 2,
                "avg_price": 100.0,
                "cost_basis_krw": 200.0,
                "highest_3d_median": 266500.0,
                "trailing_armed": False,
                "trailing_sold": True,
            }
        },
    }
    path = tmp_path / "old_state.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    loaded = load_portfolio_state(path)
    assert loaded.positions["AAA"].prev_hwm is None
    res = run_daily_decision(
        loaded,
        100_000_000,
        50_000_000,
        _t2_snap(Close=280000.0, Low=279000.0, MED3=280000.0, Close_KRW=280000.0),
        {"US": "NORMAL"},
        [],
        asof="2026-12-21",
    )
    pos = res.next_state.positions["AAA"]
    assert pos.prev_hwm is None
    assert pos.trailing_armed is False
    assert pos.trailing_sold is True
    assert build_execution_plan([], res.next_state, []).trailing_auto_orders == []


def test_t2_hard_stop_still_frees_slot_same_day():
    state = PortfolioState(
        positions={
            "AAA": PositionState(
                ticker="AAA",
                shares=10,
                avg_price=100.0,
                highest_3d_median=120.0,
                trailing_sold=True,
                prev_hwm=130.0,
            )
        }
    )
    res = run_daily_decision(
        state,
        100_000_000,
        50_000_000,
        _t2_snap(Close=87.0, Low=86.0, MED3=90.0, Close_KRW=87.0),
        {"US": "NORMAL"},
        [],
        asof="2026-12-12",
    )
    assert "AAA" not in res.next_state.positions
    assert res.reason_by_ticker["AAA"] == ReasonCode.EXIT_HARD_STOP.value


def _decide(state: PortfolioState, snap: pd.DataFrame, asof: str, **kw):
    return run_daily_decision(
        state, 100_000_000, 50_000_000, snap, {"US": "NORMAL", "KR": "NORMAL"}, [],
        asof=asof, **kw,
    )


def test_trailing_activation_uses_current_med3_not_stale_hwm_alone():
    """BTM v2.1.0 ChampionStrategyEngine._trailing_is_active: arm on MED3 >= avg*1.10."""
    state = PortfolioState(
        positions={
            "AAA": PositionState(
                ticker="AAA", shares=10, avg_price=100.0, cost_basis_krw=1000.0,
                highest_3d_median=115.0, trailing_armed=True,
            )
        }
    )
    watch = AutoWatchOrder(
        ticker="AAA", name="AAA", market="US", side="SELL", status="감시중",
        qty=4, qty_is_pct=False, trigger_price=106.95, reg_no="U1",
    )
    dip = _decide(state, _t2_snap(Close=108.0, Low=106.0, MED3=108.0, Close_KRW=108.0), "2026-12-29")
    pos = dip.next_state.positions["AAA"]
    assert pos.trailing_armed is False
    assert pos.trailing_sold is False
    assert [i for i in dip.intents if i.note == "trailing_stop"] == []
    plan = build_execution_plan(dip.intents, dip.next_state, [watch])
    assert [d.action for d in plan.trailing_auto_orders] == ["DELETE"]

    up = _decide(dip.next_state, _t2_snap(Close=111.0, Low=110.0, MED3=111.0, Close_KRW=111.0), "2026-12-30")
    held = up.next_state.positions["AAA"]
    assert held.trailing_armed is True
    assert held.highest_3d_median == 115.0
    plan2 = build_execution_plan(up.intents, up.next_state, [])
    assert [d.action for d in plan2.trailing_auto_orders] == ["REGISTER"]


def test_t2_lifecycle_matches_btm_rearm_state():
    """Mirror of BTM TrailingRearmStrategyEngine._trailing_is_active."""
    pos = PositionState(
        ticker="AAA", shares=6, avg_price=100.0, highest_3d_median=115.0,
        trailing_sold=True, trailing_disarmed=True, prev_hwm=120.0,
    )
    btm_disarmed = True
    for med3 in (118.0, 120.0, 125.0, 108.0, 112.0, 109.99, 110.5):
        plus10 = med3 >= 100.0 * 1.10
        if btm_disarmed and med3 > 120.0 and plus10:
            btm_disarmed = False
        expected = (not btm_disarmed) and plus10
        assert trail_can_fire(pos, med3=med3, avg=100.0, act_pct=0.10) is expected
        assert pos.trailing_disarmed is btm_disarmed
        assert pos.highest_3d_median == 115.0


def test_post_entry_med3_matches_btm_prior_day_window():
    """Post-entry MED3 follows BTM prior_day_3d_median(on_or_after=first_entry)."""
    idx = pd.bdate_range("2026-12-22", periods=9)
    closes = pd.Series([130.0, 128.0, 126.0, 102.0, 106.0, 112.0, 109.0, 115.0, 111.0], index=idx)
    entry = 3
    pos = PositionState(
        ticker="AAA", shares=10, avg_price=100.0,
        entry_market_asof=idx[entry - 1].date().isoformat(), post_entry_closes=[],
    )
    for i in range(entry - 1, len(closes)):
        window = closes.iloc[entry:i + 1].iloc[-3:]
        expected = None if window.empty else float(window.median())
        got = effective_post_entry_med3(
            pos, 999.0, close=float(closes.iloc[i]), row_asof=idx[i].date()
        )
        assert got == expected
    assert got == pytest_approx(float(rolling_close_median(closes, 3).iloc[-1]))


def test_new_entry_flow_excludes_pre_entry_closes():
    """Placeholder → reconcile → decision keeps pre-entry closes out of trailing."""
    seed = _t2_snap(FMS=12.0, Close=120.0, Low=119.0, MED3=120.0, Close_KRW=120.0,
                    AsOf_Date=date(2026, 12, 28))
    first = _decide(PortfolioState(), seed, "2026-12-29",
                    market_asof={"KR": "2026-12-28", "US": "2026-12-28"})
    placeholder = first.next_state.positions["AAA"]
    assert placeholder.entry_market_asof == "2026-12-28"
    assert placeholder.post_entry_closes == []

    holdings = {"AAA": {"shares": 10, "avg_price": 100.0, "cost_basis_krw": 1000.0}}
    snap = _t2_snap(Close=102.0, Low=101.0, MED3=118.0, Close_KRW=102.0,
                    AsOf_Date=date(2026, 12, 29))
    mkt = {"KR": "2026-12-29", "US": "2026-12-29"}
    recon = reconcile_state(
        on_share_holdings=holdings, prior_state=first.next_state, snapshot=snap,
        asof="2026-12-30", market_asof=mkt,
    )
    out = _decide(recon, snap, "2026-12-30", market_asof=mkt).next_state.positions["AAA"]
    assert out.post_entry_closes == [{"asof": "2026-12-29", "close": 102.0}]
    assert out.highest_3d_median == 102.0
    assert out.trailing_armed is False
