"""Offline tests for run_daily_batch (FixtureAdapter; no network)."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from adapters.market_data import FixtureAdapter
from core.indicators import ema, rolling_close_median
from run_daily_batch import (
    exclude_hk_symbols,
    panel_valid_trade_dates,
    run_daily_batch,
    upsert_breadth_history,
)
from strategy.completed_bars import truncate_incomplete_bars
from strategy.rules import ChampionRules

KST = ZoneInfo("Asia/Seoul")


def _synth_panel(n: int = 90) -> tuple[pd.DataFrame, pd.DataFrame]:
    idx = pd.bdate_range("2024-01-02", periods=n)
    rng = np.random.default_rng(42)
    def walk(start: float, drift: float) -> np.ndarray:
        rets = drift + rng.normal(0, 0.01, size=n)
        return start * np.exp(np.cumsum(rets))

    prices = pd.DataFrame(
        {
            "AAA": walk(100.0, 0.002),
            "BBB": walk(50.0, 0.001),
            "005930.KS": walk(70000.0, 0.0015),
            "0700.HK": walk(300.0, 0.001),  # must be excluded by batch path
            "VOO": walk(400.0, 0.001),
            "102110.KS": walk(30000.0, 0.0005),
        },
        index=idx,
    )
    # MultiIndex OHLC (symbol, field)
    frames = {}
    for sym in prices.columns:
        close = prices[sym]
        frames[(sym, "High")] = close * 1.01
        frames[(sym, "Low")] = close * 0.99
        frames[(sym, "Close")] = close
    ohlc = pd.DataFrame(frames, index=idx)
    return prices, ohlc


@pytest.fixture()
def fixture_md():
    prices, ohlc = _synth_panel()
    usdkrw = pd.Series(1300.0, index=prices.index, name="USDKRW")
    empty = pd.Series(dtype=float)
    return FixtureAdapter(
        prices=prices,
        ohlc=ohlc,
        usdkrw=usdkrw,
        usdjpy=empty,
        jpykrw=empty,
        hkdkrw=empty,
    )


def test_exclude_hk_symbols() -> None:
    assert exclude_hk_symbols(["AAPL", "0700.HK", "005930.KS"]) == ["AAPL", "005930.KS"]


def test_panel_valid_trade_dates_skips_all_nan_weekday() -> None:
    idx = pd.to_datetime(["2024-06-03", "2024-06-04", "2024-06-05"])  # Mon-Wed
    prices = pd.DataFrame(
        {"AAA": [1.0, np.nan, 3.0], "005930.KS": [1.0, np.nan, 3.0]},
        index=idx,
    )
    # Mid weekday all-NaN → holiday-like; must not appear
    dates = panel_valid_trade_dates(prices, ["AAA", "005930.KS"])
    assert list(dates) == [pd.Timestamp("2024-06-03"), pd.Timestamp("2024-06-05")]


def test_upsert_breadth_skips_holiday_and_fills_gaps() -> None:
    prices, ohlc = _synth_panel(80)
    # Punch a holiday: one weekday all NaN for non-HK
    holiday = prices.index[40]
    for c in prices.columns:
        if not str(c).endswith(".HK"):
            prices.loc[holiday, c] = np.nan
            if isinstance(ohlc.columns, pd.MultiIndex):
                for fld in ("High", "Low", "Close"):
                    if (c, fld) in ohlc.columns:
                        ohlc.loc[holiday, (c, fld)] = np.nan

    symbols = [c for c in prices.columns if not str(c).endswith(".HK")]
    asof = prices.index[-1]
    # Seed history ending 3 trade days before asof (skipping holiday)
    trade = panel_valid_trade_dates(prices, symbols)
    trade = trade[trade <= asof]
    seed_last = trade[-4]
    hist = pd.DataFrame(
        {
            "date": [seed_last],
            "breadth_ratio": [0.5],
            "breadth_count": [10],
        }
    )
    out, filled, res = upsert_breadth_history(
        hist,
        prices_krw=prices,
        ohlc=ohlc,
        symbols=symbols,
        asof=asof,
        rules=ChampionRules(),
    )
    assert filled >= 1
    assert pd.Timestamp(holiday).normalize() not in set(pd.to_datetime(out["date"]))
    assert pd.Timestamp(asof).normalize() in set(pd.to_datetime(out["date"]))
    assert res is not None


def test_run_daily_batch_offline(tmp_path: Path, fixture_md) -> None:
    prices, _ = _synth_panel()
    # After KR close / US close window: Wed 2024-05-08 06:30 KST
    now = datetime(2024, 5, 8, 6, 30, tzinfo=KST)
    symbols = ["AAA", "BBB", "005930.KS", "0700.HK", "VOO", "102110.KS"]
    meta = run_daily_batch(
        skip_universe_update=True,
        state_dir=tmp_path,
        market_data=fixture_md,
        now_kst=now,
        symbols_override=symbols,
    )
    assert meta["n_symbols"] >= 3
    assert "0700.HK" not in pd.read_parquet(meta["parquet"])["Symbol"].astype(str).tolist()

    breadth = pd.read_csv(tmp_path / "breadth_history.csv", parse_dates=["date"])
    assert len(breadth) >= 60
    # Tradeable=False rows must still be in snapshot if scored
    snap = pd.read_parquet(meta["parquet"])
    assert "Tradeable" in snap.columns
    assert len(snap) == meta["n_symbols"]
    snap_ix = snap.set_index("Symbol", drop=False)
    # US decision MED3 stays native USD; Close_KRW remains FX-scaled.
    aaa_close = float(snap_ix.loc["AAA", "Close"])
    aaa_med3 = float(snap_ix.loc["AAA", "MED3"])
    aaa_ema20 = float(snap_ix.loc["AAA", "EMA20"])
    aaa_krw = float(snap_ix.loc["AAA", "Close_KRW"])
    assert aaa_med3 == pytest.approx(aaa_close, rel=0.15)
    assert aaa_ema20 == pytest.approx(aaa_close, rel=0.25)
    assert aaa_krw == pytest.approx(aaa_close * 1300.0, rel=1e-4)
    kr_close = float(snap_ix.loc["005930.KS", "Close"])
    kr_krw = float(snap_ix.loc["005930.KS", "Close_KRW"])
    assert kr_krw == pytest.approx(kr_close, rel=1e-6)
    assert float(snap_ix.loc["005930.KS", "FX_to_KRW"]) == pytest.approx(1.0)

    assert (tmp_path / "latest_meta.json").exists()
    regime = Path(meta["regime_json"])
    assert regime.exists()
    payload = pd.read_json(regime) if False else __import__("json").loads(regime.read_text(encoding="utf-8"))
    assert "breadth" in payload and "effective_gate" in payload

    # Second run with gap: truncate history then refill
    hist = breadth.iloc[:-3].copy()
    hist.to_csv(tmp_path / "breadth_history.csv", index=False)
    meta2 = run_daily_batch(
        skip_universe_update=True,
        state_dir=tmp_path,
        market_data=fixture_md,
        now_kst=now,
        symbols_override=symbols,
    )
    assert meta2["breadth_rows_upserted"] >= 1
    breadth2 = pd.read_csv(tmp_path / "breadth_history.csv", parse_dates=["date"])
    assert len(breadth2) >= len(hist)


def test_offline_batch_med3_ema_follow_raw_close_when_adj_diverges(tmp_path: Path) -> None:
    """A dividend-style Adj vs raw Close gap must not change decision MED3/EMA."""
    prices, ohlc = _synth_panel()
    adj = prices.copy()
    adj["AAA"] = adj["AAA"] * 0.90
    usdkrw = pd.Series(1300.0, index=prices.index, name="USDKRW")
    empty = pd.Series(dtype=float)
    md = FixtureAdapter(
        prices=adj,
        ohlc=ohlc,
        usdkrw=usdkrw,
        usdjpy=empty,
        jpykrw=empty,
        hkdkrw=empty,
    )
    now = datetime(2024, 5, 8, 6, 30, tzinfo=KST)
    symbols = ["AAA", "BBB", "005930.KS", "0700.HK", "VOO", "102110.KS"]
    meta = run_daily_batch(
        skip_universe_update=True,
        state_dir=tmp_path,
        market_data=md,
        now_kst=now,
        symbols_override=symbols,
    )
    snap_ix = pd.read_parquet(meta["parquet"]).set_index("Symbol", drop=False)
    raw_ohlc = ohlc.copy()
    raw_ohlc.index = pd.DatetimeIndex(pd.to_datetime(raw_ohlc.index)).normalize()
    raw_ohlc = truncate_incomplete_bars(raw_ohlc, now_kst=now).frame
    raw_close = raw_ohlc[("AAA", "Close")].dropna().astype(float)
    adj_close = truncate_incomplete_bars(
        adj[["AAA"]].copy(), now_kst=now
    ).frame["AAA"].dropna().astype(float)

    expected_med3 = float(rolling_close_median(raw_close, 3).iloc[-1])
    expected_ema20 = float(ema(raw_close, 20).iloc[-1])
    expected_ema50 = float(ema(raw_close, 50).iloc[-1])
    adj_med3 = float(rolling_close_median(adj_close, 3).iloc[-1])
    adj_ema20 = float(ema(adj_close, 20).iloc[-1])
    adj_ema50 = float(ema(adj_close, 50).iloc[-1])

    assert float(snap_ix.loc["AAA", "Close"]) == pytest.approx(float(raw_close.iloc[-1]))
    assert float(snap_ix.loc["AAA", "Close_KRW"]) == pytest.approx(
        float(adj_close.iloc[-1]) * 1300.0, rel=1e-4
    )
    assert float(snap_ix.loc["AAA", "MED3"]) == pytest.approx(expected_med3)
    assert float(snap_ix.loc["AAA", "EMA20"]) == pytest.approx(expected_ema20)
    assert float(snap_ix.loc["AAA", "EMA50"]) == pytest.approx(expected_ema50)
    assert float(snap_ix.loc["AAA", "MED3"]) != pytest.approx(adj_med3)
    assert float(snap_ix.loc["AAA", "EMA20"]) != pytest.approx(adj_ema20)
    assert float(snap_ix.loc["AAA", "EMA50"]) != pytest.approx(adj_ema50)
