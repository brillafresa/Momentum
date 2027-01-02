"""US snapshot MED3/EMA must stay in native USD so trail and G1 share Close/Low units."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from core.indicators import ema, rolling_close_median
from run_daily_batch import build_snapshot_frame
from strategy.decision_engine import run_daily_decision
from strategy.models import PortfolioState, PositionState, ReasonCode, SlotStatus
from strategy.state_reconciler import reconcile_state


FX = 1350.0
AVG = 100.0
CLOSE = 102.0
LOW = 99.0
CLOSE_KRW = 137700.0


def _mom(symbols: list[str]) -> pd.DataFrame:
    """Minimal FMS panel so snapshot rows keep Tradeable/FMS unchanged."""
    return pd.DataFrame(
        {
            "FMS": [8.0] * len(symbols),
            "Tradeable": [True] * len(symbols),
            "Filter_Status": ["OK"] * len(symbols),
        },
        index=pd.Index(symbols, name="Symbol"),
    )


def _uptrend_native(end: float = CLOSE, n: int = 80, start: float = 96.0) -> pd.Series:
    """Mild uptrend ending at ``end`` so native EMA mid stays below last Close."""
    idx = pd.bdate_range("2026-08-03", periods=n)
    vals = np.linspace(start, end, n)
    return pd.Series(vals, index=idx, dtype=float)


def _ohlc_from_close(close: pd.Series, last_low: float) -> pd.DataFrame:
    """OHLC MultiIndex with last Low overridden to the fixture value."""
    frames = {}
    sym = close.name
    frames[(sym, "High")] = close * 1.01
    low = close * 0.99
    low.iloc[-1] = last_low
    frames[(sym, "Low")] = low
    frames[(sym, "Close")] = close
    return pd.DataFrame(frames, index=close.index)


def _us_fixture() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, float]]:
    """US native ~100 panel plus KRW panel at FX 1350."""
    native = _uptrend_native()
    native.name = "AAA"
    krw = native * FX
    krw.name = "AAA"
    prices_native = native.to_frame("AAA")
    prices_krw = krw.to_frame("AAA")
    ohlc = _ohlc_from_close(native, LOW)
    fx_map = {"AAA": FX}
    return prices_krw, prices_native, ohlc, fx_map


def _build_us_snap() -> pd.DataFrame:
    """Snapshot for the specified US fixture."""
    prices_krw, prices_native, ohlc, fx_map = _us_fixture()
    return build_snapshot_frame(
        mom=_mom(["AAA"]),
        prices_krw=prices_krw,
        ohlc=ohlc,
        fx_to_krw=fx_map,
        asof_by_symbol={"AAA": date(2026, 12, 18)},
        prices_native=prices_native,
    )


def test_us_snapshot_med3_ema_native_usd_not_krw():
    snap = _build_us_snap()
    row = snap.loc["AAA"]
    prices_krw, prices_native, _, _ = _us_fixture()
    native = prices_native["AAA"]
    expected_med3 = float(rolling_close_median(native, 3).iloc[-1])
    expected_ema20 = float(ema(native, 20).iloc[-1])
    expected_ema50 = float(ema(native, 50).iloc[-1])

    assert float(row["Close"]) == pytest.approx(CLOSE)
    assert float(row["Low"]) == pytest.approx(LOW)
    assert str(row["Bar_Date"])[:10] == str(native.dropna().index[-1].date())
    assert float(row["FX_to_KRW"]) == pytest.approx(FX)
    assert float(row["Close_KRW"]) == pytest.approx(CLOSE_KRW)
    assert float(row["FMS"]) == 8.0
    assert bool(row["Tradeable"]) is True

    for col, expected in (
        ("MED3", expected_med3),
        ("EMA20", expected_ema20),
        ("EMA50", expected_ema50),
    ):
        val = float(row[col])
        assert val == pytest.approx(expected)
        # USD scale near 100, not KRW scale near 135_000
        assert 50.0 < val < 200.0

    krw_med3 = float(rolling_close_median(prices_krw["AAA"], 3).iloc[-1])
    assert krw_med3 > 100_000.0
    assert float(row["MED3"]) != pytest.approx(krw_med3)


def test_us_snapshot_med3_ema_use_raw_close_when_adj_diverges():
    """Adj Close vs raw Close divergence must not pull MED3/EMA onto Adj Close."""
    raw = _uptrend_native()
    raw.name = "AAA"
    adj = raw * 0.90
    adj.name = "AAA"
    prices_native = adj.to_frame("AAA")
    prices_krw = (adj * FX).to_frame("AAA")
    ohlc = _ohlc_from_close(raw, LOW)
    snap = build_snapshot_frame(
        mom=_mom(["AAA"]),
        prices_krw=prices_krw,
        ohlc=ohlc,
        fx_to_krw={"AAA": FX},
        asof_by_symbol={"AAA": date(2026, 12, 18)},
        prices_native=prices_native,
    )
    row = snap.loc["AAA"]
    expected_med3 = float(rolling_close_median(raw, 3).iloc[-1])
    expected_ema20 = float(ema(raw, 20).iloc[-1])
    expected_ema50 = float(ema(raw, 50).iloc[-1])
    adj_med3 = float(rolling_close_median(adj, 3).iloc[-1])
    adj_ema20 = float(ema(adj, 20).iloc[-1])
    adj_ema50 = float(ema(adj, 50).iloc[-1])

    assert float(row["Close"]) == pytest.approx(CLOSE)
    assert float(row["Low"]) == pytest.approx(LOW)
    assert float(row["Close_KRW"]) == pytest.approx(CLOSE * 0.90 * FX)
    assert float(row["FMS"]) == 8.0
    assert float(row["MED3"]) == pytest.approx(expected_med3)
    assert float(row["EMA20"]) == pytest.approx(expected_ema20)
    assert float(row["EMA50"]) == pytest.approx(expected_ema50)
    assert float(row["MED3"]) != pytest.approx(adj_med3)
    assert float(row["EMA20"]) != pytest.approx(adj_ema20)
    assert float(row["EMA50"]) != pytest.approx(adj_ema50)


def test_us_uptrend_not_falsely_armed_or_trail_fired():
    snap = _build_us_snap()
    med3 = float(snap.loc["AAA", "MED3"])
    state = PortfolioState(
        positions={
            "AAA": PositionState(
                ticker="AAA",
                market="US",
                slot_status=SlotStatus.IN.value,
                shares=10,
                avg_price=AVG,
                cost_basis_krw=10 * AVG * FX,
                highest_3d_median=med3,
                trailing_armed=False,
                trailing_sold=False,
            )
        }
    )
    reconciled = reconcile_state(
        on_share_holdings={
            "AAA": {
                "shares": 10,
                "avg_price": AVG,
                "cost_basis_krw": 10 * AVG * FX,
                "market": "US",
            }
        },
        prior_state=state,
        snapshot=snap,
        asof="2026-12-18",
    )
    pos = reconciled.positions["AAA"]
    assert pos.highest_3d_median == pytest.approx(med3)
    assert pos.trailing_armed is False
    assert pos.trailing_sold is False

    res = run_daily_decision(
        reconciled,
        equity_krw=100_000_000,
        available_cash_krw=50_000_000,
        snapshot_df=snap,
        gates={"US": "NORMAL", "KR": "NORMAL"},
        rejected_tickers=[],
        asof="2026-12-18",
    )
    assert "AAA" in res.next_state.positions
    held = res.next_state.positions["AAA"]
    assert held.trailing_armed is False
    assert held.trailing_sold is False
    assert res.reason_by_ticker.get("AAA") != ReasonCode.EXIT_MISSED_TRAILING.value
    sells = [i for i in res.intents if i.side == "SELL" and i.ticker == "AAA"]
    assert sells == []


def test_us_close_above_native_ema_mid_is_not_force_liq_g1():
    snap = _build_us_snap()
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
        "FX_to_KRW": FX,
        "Close_KRW": 50.0 * FX,
        "AsOf_Date": date(2026, 12, 18),
    }
    snap = pd.concat([snap, extra])
    snap.loc["AAA", "R_1M"] = 0.04
    close = float(snap.loc["AAA", "Close"])
    mid = (float(snap.loc["AAA", "EMA20"]) + float(snap.loc["AAA", "EMA50"])) / 2.0
    assert close > mid
    mixed_mid = mid * FX
    assert close < mixed_mid

    state = PortfolioState(
        positions={
            "AAA": PositionState(
                ticker="AAA",
                market="US",
                slot_status=SlotStatus.IN.value,
                shares=10,
                avg_price=AVG,
                cost_basis_krw=10 * AVG * FX,
                highest_3d_median=float(snap.loc["AAA", "MED3"]),
            )
        }
    )
    res = run_daily_decision(
        state,
        equity_krw=100_000_000,
        available_cash_krw=0.0,
        snapshot_df=snap,
        gates={"US": "NORMAL", "KR": "NORMAL"},
        rejected_tickers=[],
        asof="2026-12-18",
    )
    assert res.reason_by_ticker.get("AAA") != ReasonCode.FORCE_LIQ_G1.value
    if "AAA" in res.next_state.positions:
        assert res.next_state.positions["AAA"].out_reason != "SELL_FORCE"


def test_kr_snapshot_and_trail_behavior_unchanged():
    native = _uptrend_native(end=70_000.0, start=66_000.0)
    native.name = "005930.KS"
    prices = native.to_frame("005930.KS")
    ohlc = _ohlc_from_close(native, 69_200.0)
    snap = build_snapshot_frame(
        mom=_mom(["005930.KS"]),
        prices_krw=prices,
        ohlc=ohlc,
        fx_to_krw={"005930.KS": 1.0},
        asof_by_symbol={"005930.KS": date(2026, 12, 18)},
        prices_native=prices,
    )
    row = snap.loc["005930.KS"]
    expected_med3 = float(rolling_close_median(native, 3).iloc[-1])
    expected_ema20 = float(ema(native, 20).iloc[-1])
    expected_ema50 = float(ema(native, 50).iloc[-1])
    assert float(row["Close"]) == pytest.approx(70_000.0)
    assert float(row["Low"]) == pytest.approx(69_200.0)
    assert float(row["FX_to_KRW"]) == pytest.approx(1.0)
    assert float(row["Close_KRW"]) == pytest.approx(70_000.0)
    assert float(row["MED3"]) == pytest.approx(expected_med3)
    assert float(row["EMA20"]) == pytest.approx(expected_ema20)
    assert float(row["EMA50"]) == pytest.approx(expected_ema50)

    state = PortfolioState(
        positions={
            "005930.KS": PositionState(
                ticker="005930.KS",
                market="KR",
                slot_status=SlotStatus.IN.value,
                shares=2,
                avg_price=68_000.0,
                cost_basis_krw=136_000.0,
                highest_3d_median=float(row["MED3"]),
            )
        }
    )
    extra = snap.iloc[0:0].copy()
    extra.loc["000660.KS"] = {
        "Symbol": "000660.KS",
        "Market": "KR",
        "FMS": 12.0,
        "Tradeable": True,
        "Filter_Status": "OK",
        "Close": 120_000.0,
        "Low": 119_000.0,
        "EMA20": 118_000.0,
        "EMA50": 117_000.0,
        "EMA200": 110_000.0,
        "MED3": 119_500.0,
        "R_1M": 0.03,
        "FX_to_KRW": 1.0,
        "Close_KRW": 120_000.0,
        "AsOf_Date": date(2026, 12, 18),
    }
    snap2 = pd.concat([snap, extra])
    snap2.loc["005930.KS", "R_1M"] = 0.02
    res = run_daily_decision(
        state,
        equity_krw=100_000_000,
        available_cash_krw=0.0,
        snapshot_df=snap2,
        gates={"US": "NORMAL", "KR": "NORMAL"},
        rejected_tickers=[],
        asof="2026-12-18",
    )
    held = res.next_state.positions["005930.KS"]
    assert held.trailing_sold is False
    assert res.reason_by_ticker.get("005930.KS") != ReasonCode.EXIT_MISSED_TRAILING.value
    assert res.reason_by_ticker.get("005930.KS") != ReasonCode.FORCE_LIQ_G1.value


def test_ohlc_missing_close_stays_nan_not_krw_close():
    prices_krw, prices_native, _, fx_map = _us_fixture()
    snap = build_snapshot_frame(
        mom=_mom(["AAA"]),
        prices_krw=prices_krw,
        ohlc=None,
        fx_to_krw=fx_map,
        asof_by_symbol={"AAA": date(2026, 12, 18)},
        prices_native=prices_native,
    )
    row = snap.loc["AAA"]
    assert pd.isna(row["Close"])
    assert float(row["FX_to_KRW"]) == pytest.approx(FX)
    assert float(row["Close_KRW"]) == pytest.approx(CLOSE_KRW)
    assert 50.0 < float(row["MED3"]) < 200.0
