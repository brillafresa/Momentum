"""Unit tests: strategy.regime vs BackTestMomentum champion_engine boundaries."""

from __future__ import annotations

import pandas as pd
import pytest

from strategy.regime import (
    RegimeState,
    compute_breadth_snapshot,
    effective_market_gate,
    evaluate_breadth_from_universe,
    evaluate_breadth_trend,
    evaluate_index_gate,
)
from strategy.rules import ChampionRules


def _uni(rows):
    return pd.DataFrame(
        {"FMS": [r[1] for r in rows], "Tradeable": [r[2] for r in rows]},
        index=[r[0] for r in rows],
    )


def _dates(n: int):
    return pd.bdate_range("2024-01-01", periods=n)


def test_champion_rules_defaults_match_v200() -> None:
    r = ChampionRules()
    assert r.exclude_markets == (".HK",)
    assert r.no_rebuy_after_trailing is True
    assert r.max_position_cost_krw == 9_000_000.0
    assert r.dynamic_cap_equity_pct == pytest.approx(0.045)
    assert r.dynamic_budget_equity_pct == (0.0040, 0.0027)
    assert r.dynamic_budget_floor_krw == (900_000.0, 600_000.0)
    assert r.trail_activation_pct == pytest.approx(0.10)
    assert r.trail_drop_pct == pytest.approx(0.07)
    assert r.trail_sell_fraction == pytest.approx(0.40)
    assert r.hard_stop_pct == pytest.approx(0.12)
    assert r.max_positions == 25
    assert r.new_entry_rank_limit == 20
    assert r.liquidation_days == 20
    assert r.liquidation_small_threshold_krw == 1_000_000.0
    assert r.liquidation_small_daily_krw == 200_000.0
    assert r.regime_brake_mode == "breadth_trend"
    assert (r.breadth_ma_short, r.breadth_ma_long) == (5, 60)
    assert r.min_breadth_ratio_floor == pytest.approx(0.030)
    assert r.min_breadth_count == 15
    assert r.market_index_gate is True
    assert r.index_gate_smas == (50, 100)
    assert r.us_index_ticker == "VOO"
    assert r.kr_index_ticker == "102110.KS"
    assert r.default_ignored_tickers == ("2563",)


def test_hk_excluded_from_breadth_denominator() -> None:
    uni = _uni(
        [("VOO", 5.0, True), ("QQQ", 5.0, True), ("IAU", 5.0, True)]
        + [(f"{i:04d}.HK", 9.0, True) for i in range(10)]
    )
    snap = compute_breadth_snapshot(uni)
    assert snap.eligible_count == 3
    assert snap.breadth_count == 3
    assert snap.breadth_ratio == pytest.approx(1.0)


def test_empty_fms_frame_is_brake_zero() -> None:
    result, _ = evaluate_breadth_from_universe(pd.DataFrame(), None)
    assert result.state == RegimeState.BRAKE_ZERO


def test_breadth_trend_normal_when_stable() -> None:
    up = _uni([(f"T{i:02d}", 5.0, True) for i in range(20)])
    hist = None
    states = []
    for d in _dates(6):
        res, hist = evaluate_breadth_from_universe(up, hist, asof_date=d)
        states.append(res.state)
    assert states == [RegimeState.NORMAL] * 6


def test_breadth_trend_brake_zero_on_cooling_and_below_floor() -> None:
    up = _uni([(f"T{i:02d}", 5.0, True) for i in range(20)])
    dn = _uni([(f"T{i:02d}", 0.0, True) for i in range(20)])
    days = _dates(7)
    hist = None
    for d in days[:6]:
        _, hist = evaluate_breadth_from_universe(up, hist, asof_date=d)
    res, _ = evaluate_breadth_from_universe(dn, hist, asof_date=days[6])
    assert res.state == RegimeState.BRAKE_ZERO
    assert res.cooling is True
    assert res.below_floor is True


def test_breadth_trend_brake_half_on_cooling_only() -> None:
    up = _uni([(f"T{i:02d}", 5.0, True) for i in range(20)])
    mid = _uni([(f"T{i:02d}", 5.0 if i < 16 else 0.0, True) for i in range(20)])
    days = _dates(7)
    hist = None
    for d in days[:6]:
        _, hist = evaluate_breadth_from_universe(up, hist, asof_date=d)
    res, _ = evaluate_breadth_from_universe(mid, hist, asof_date=days[6])
    assert res.state == RegimeState.BRAKE_HALF
    assert res.cooling is True
    assert res.below_floor is False


def test_history_shorter_than_ma_short_cooling_false() -> None:
    # 4 days of low breadth: below_floor True but cooling False → BRAKE_HALF
    dn = _uni([(f"T{i:02d}", 0.0, True) for i in range(20)])
    hist = None
    for d in _dates(4):
        res, hist = evaluate_breadth_from_universe(dn, hist, asof_date=d)
    assert res.cooling is False
    assert res.below_floor is True
    assert res.state == RegimeState.BRAKE_HALF


def test_ratio_equal_to_floor_is_not_below_floor() -> None:
    # ratio == 0.030 is NOT < 0.030; need count >= 15 too
    rows = [(f"T{i:02d}", 5.0, True) for i in range(15)] + [
        (f"U{i:02d}", 0.0, True) for i in range(485)
    ]
    # 15/500 = 0.03 exactly
    uni = _uni(rows)
    snap = compute_breadth_snapshot(uni)
    assert snap.breadth_ratio == pytest.approx(0.030)
    assert snap.breadth_count == 15
    hist = pd.DataFrame(
        {
            "date": _dates(5),
            "breadth_ratio": [0.10, 0.10, 0.10, 0.10, 0.030],
            "breadth_count": [50, 50, 50, 50, 15],
        }
    )
    # MA5 of ratios vs MA5 (only 5 pts = MA long truncated): likely cooling;
    # below_floor: ratio 0.030 < 0.030? False; count 15 < 15? False → not below
    res = evaluate_breadth_trend(hist)
    assert res.below_floor is False


def test_regime_mode_none_disables_brake() -> None:
    rules = ChampionRules(regime_brake_mode="none")
    dn = _uni([(f"T{i:02d}", 0.0, True) for i in range(20)])
    res, _ = evaluate_breadth_from_universe(dn, None, rules=rules, asof_date=_dates(1)[0])
    assert res.state == RegimeState.NORMAL


def _series(values):
    return pd.Series(
        values, index=pd.bdate_range("2019-01-01", periods=len(values)), dtype=float
    )


def test_index_gate_three_tier() -> None:
    normal = _series([90.0] * 50 + [100.0] * 49 + [101.0])
    half = _series([90.0] * 50 + [100.0] * 49 + [98.0])
    zero = _series([100.0] * 99 + [95.0])
    assert evaluate_index_gate(normal, asof=normal.index[-1]).state == RegimeState.NORMAL
    assert evaluate_index_gate(half, asof=half.index[-1]).state == RegimeState.BRAKE_HALF
    assert evaluate_index_gate(zero, asof=zero.index[-1]).state == RegimeState.BRAKE_ZERO


def test_index_gate_px_equals_sma50_is_normal() -> None:
    # last px == mean of last 50
    vals = [100.0] * 50
    s = _series(vals)
    res = evaluate_index_gate(s, asof=s.index[-1])
    assert res.state == RegimeState.NORMAL
    assert res.warning is False


def test_index_gate_insufficient_history_normal_with_warning() -> None:
    s = _series([100.0] * 20)
    res = evaluate_index_gate(s, asof=s.index[-1])
    assert res.state == RegimeState.NORMAL
    assert res.warning is True


def test_index_gate_none_series_warning() -> None:
    res = evaluate_index_gate(None)
    assert res.state == RegimeState.NORMAL
    assert res.warning is True


def test_effective_market_gate_takes_max() -> None:
    assert (
        effective_market_gate(RegimeState.NORMAL, RegimeState.BRAKE_HALF)
        == RegimeState.BRAKE_HALF
    )
    assert (
        effective_market_gate(RegimeState.BRAKE_ZERO, RegimeState.BRAKE_HALF)
        == RegimeState.BRAKE_ZERO
    )
    assert (
        effective_market_gate(RegimeState.NORMAL, RegimeState.NORMAL)
        == RegimeState.NORMAL
    )


def test_missing_tradeable_column_treated_as_tradeable() -> None:
    df = pd.DataFrame({"FMS": [5.0, 5.0]}, index=["A", "B"])
    snap = compute_breadth_snapshot(df)
    assert snap.breadth_count == 2
    assert snap.eligible_count == 2


def test_idempotent_same_day_upsert() -> None:
    up = _uni([(f"T{i:02d}", 5.0, True) for i in range(20)])
    d0 = _dates(1)[0]
    _, hist1 = evaluate_breadth_from_universe(up, None, asof_date=d0)
    dn = _uni([(f"T{i:02d}", 0.0, True) for i in range(20)])
    _, hist2 = evaluate_breadth_from_universe(dn, hist1, asof_date=d0)
    assert len(hist2) == 1
    assert hist2.iloc[0]["breadth_ratio"] == pytest.approx(0.0)
