"""Offline live-path contracts for the v6.0.11 parity fixes.

These checks do not call the network or ``run_daily_batch``.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from run_daily_batch import _voo_krw_series, build_snapshot_frame, upsert_breadth_history
from strategy.decision_engine import run_daily_decision
from strategy.hts_parser import parse_0621
from strategy.models import PortfolioState, PositionState, ReasonCode, SlotStatus
from strategy.regime import RegimeState, evaluate_breadth_from_universe
from strategy.rules import ChampionRules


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
