"""v2.0.0 hybrid regime gates (breadth_trend + per-market index SMA).

Boundary conditions match BackTestMomentum ``champion_engine``:
``_compute_regime_state``, ``_eval_index_gate``, ``_effective_gate_state``.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Any, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from strategy.rules import ChampionRules


class RegimeState(IntEnum):
    """Ordered gate severity: NORMAL < BRAKE_HALF < BRAKE_ZERO."""

    NORMAL = 0
    BRAKE_HALF = 1
    BRAKE_ZERO = 2


def _coerce_tradeable(value: Any) -> bool:
    """Fail-closed Tradeable parse (BTM ``coerce_tradeable`` parity)."""
    if value is None:
        return False
    try:
        if pd.isna(value):
            return False
    except (TypeError, ValueError):
        pass
    if isinstance(value, bool):
        return bool(value)
    if isinstance(value, (int, float)):
        if value != value:  # NaN
            return False
        return bool(value)
    text = str(value).strip().lower()
    if text in {"", "nan", "none", "null"}:
        return False
    if text in {"1", "true", "t", "yes", "y"}:
        return True
    if text in {"0", "false", "f", "no", "n"}:
        return False
    return False


def _is_excluded_market(ticker: str, rules: ChampionRules) -> bool:
    if not rules.exclude_markets:
        return False
    t_upper = str(ticker).upper()
    return any(t_upper.endswith(sfx.upper()) for sfx in rules.exclude_markets)


@dataclass(frozen=True)
class BreadthSnapshot:
    breadth_ratio: float
    breadth_count: int
    eligible_count: int


@dataclass(frozen=True)
class BreadthTrendResult:
    state: RegimeState
    cooling: bool
    below_floor: bool
    breadth_ratio: float
    breadth_count: int
    ma_short: float
    ma_long: float
    history_len: int


@dataclass(frozen=True)
class IndexGateResult:
    state: RegimeState
    warning: bool
    close: Optional[float]
    sma_short: Optional[float]
    sma_long: Optional[float]


def compute_breadth_snapshot(
    universe_fms: pd.DataFrame,
    rules: Optional[ChampionRules] = None,
) -> BreadthSnapshot:
    """Count non-excluded finite-FMS names; ratio uses FMS>=mid AND Tradeable."""
    rules = rules or ChampionRules()
    if universe_fms is None or universe_fms.empty or "FMS" not in universe_fms.columns:
        return BreadthSnapshot(breadth_ratio=0.0, breadth_count=0, eligible_count=0)

    eligible_count = 0
    breadth_count = 0
    has_tr = "Tradeable" in universe_fms.columns
    mid = float(rules.fms_cut_accum_mid)

    for ticker, row in universe_fms.iterrows():
        if _is_excluded_market(str(ticker), rules):
            continue
        try:
            fms_val = float(row["FMS"])
        except (TypeError, ValueError):
            continue
        if not np.isfinite(fms_val):
            continue
        eligible_count += 1
        # BTM: missing Tradeable column → treat as tradeable True
        tr = _coerce_tradeable(row["Tradeable"]) if has_tr else True
        if fms_val >= mid and tr:
            breadth_count += 1

    ratio = (breadth_count / eligible_count) if eligible_count > 0 else 0.0
    return BreadthSnapshot(
        breadth_ratio=float(ratio),
        breadth_count=int(breadth_count),
        eligible_count=int(eligible_count),
    )


def empty_today_breadth_brake(history_len: int = 0) -> BreadthTrendResult:
    """Fail closed when today's universe or breadth score is empty.

    Callers must not reuse the last history row for today's gate.
    """
    return BreadthTrendResult(
        state=RegimeState.BRAKE_ZERO,
        cooling=False,
        below_floor=True,
        breadth_ratio=0.0,
        breadth_count=0,
        ma_short=0.0,
        ma_long=0.0,
        history_len=int(history_len or 0),
    )


def evaluate_breadth_trend(
    breadth_history_df: pd.DataFrame,
    rules: Optional[ChampionRules] = None,
) -> BreadthTrendResult:
    """Evaluate breadth_trend brake from a history frame (includes as-of day).

    Required columns: ``breadth_ratio`` (and optionally ``breadth_count`` for
    floor checks on the *last* row). Empty / missing FMS path is handled by
    callers via ``compute_breadth_snapshot`` before append; an empty history
    with no last ratio yields BRAKE_ZERO only when ratio series is empty —
    matching BTM empty-universe behaviour when the caller recorded 0/0.
    """
    rules = rules or ChampionRules()
    if rules.regime_brake_mode != "breadth_trend":
        return BreadthTrendResult(
            state=RegimeState.NORMAL,
            cooling=False,
            below_floor=False,
            breadth_ratio=0.0,
            breadth_count=0,
            ma_short=0.0,
            ma_long=0.0,
            history_len=0,
        )

    if breadth_history_df is None or breadth_history_df.empty:
        # BTM empty FMS frame → BRAKE_ZERO
        return BreadthTrendResult(
            state=RegimeState.BRAKE_ZERO,
            cooling=False,
            below_floor=True,
            breadth_ratio=0.0,
            breadth_count=0,
            ma_short=0.0,
            ma_long=0.0,
            history_len=0,
        )

    hist = breadth_history_df.copy()
    if "breadth_ratio" not in hist.columns:
        raise KeyError("breadth_history_df requires column 'breadth_ratio'")

    ratios = [float(x) for x in hist["breadth_ratio"].tolist()]
    last_ratio = float(ratios[-1])
    if "breadth_count" in hist.columns:
        last_count = int(hist["breadth_count"].iloc[-1])
    else:
        last_count = 0

    ma_long_n = max(1, int(rules.breadth_ma_long))
    ma_short_n = max(1, int(rules.breadth_ma_short))
    # BTM keeps at most ma_long_n entries
    window = ratios[-ma_long_n:]
    ma_short = float(np.mean(window[-ma_short_n:]))
    ma_long = float(np.mean(window[-ma_long_n:]))
    history_len = len(window)

    cooling = (history_len >= ma_short_n) and (ma_short < ma_long)
    below_floor = (last_ratio < float(rules.min_breadth_ratio_floor)) or (
        last_count < int(rules.min_breadth_count)
    )

    if cooling and below_floor:
        state = RegimeState.BRAKE_ZERO
    elif cooling or below_floor:
        state = RegimeState.BRAKE_HALF
    else:
        state = RegimeState.NORMAL

    return BreadthTrendResult(
        state=state,
        cooling=bool(cooling),
        below_floor=bool(below_floor),
        breadth_ratio=last_ratio,
        breadth_count=last_count,
        ma_short=ma_short,
        ma_long=ma_long,
        history_len=history_len,
    )


def evaluate_index_gate(
    close_series: Optional[pd.Series],
    smas: Tuple[int, int] = (50, 100),
    *,
    asof: Optional[pd.Timestamp] = None,
) -> IndexGateResult:
    """Three-tier SMA gate (BTM ``_eval_index_gate`` parity)."""
    short_w, long_w = int(smas[0]), int(smas[1])
    if close_series is None or close_series.empty:
        return IndexGateResult(
            state=RegimeState.NORMAL,
            warning=True,
            close=None,
            sma_short=None,
            sma_long=None,
        )

    series = close_series.copy()
    series.index = pd.DatetimeIndex(pd.to_datetime(series.index)).normalize()
    series = series.sort_index()
    if asof is not None:
        hist = series.loc[: pd.Timestamp(asof)].dropna()
    else:
        hist = series.dropna()

    if len(hist) < short_w:
        return IndexGateResult(
            state=RegimeState.NORMAL,
            warning=True,
            close=float(hist.iloc[-1]) if len(hist) else None,
            sma_short=None,
            sma_long=None,
        )

    px = float(hist.iloc[-1])
    sma_s = float(hist.tail(short_w).mean())
    sma_l: Optional[float] = None
    if len(hist) >= long_w:
        sma_l = float(hist.tail(long_w).mean())

    if px >= sma_s:
        state = RegimeState.NORMAL
    elif sma_l is not None and px < sma_l:
        state = RegimeState.BRAKE_ZERO
    else:
        state = RegimeState.BRAKE_HALF

    return IndexGateResult(
        state=state,
        warning=False,
        close=px,
        sma_short=sma_s,
        sma_long=sma_l,
    )


def effective_market_gate(
    breadth_state: RegimeState,
    market_index_state: RegimeState,
) -> RegimeState:
    """Stricter of breadth and market-index gates."""
    return RegimeState(max(int(breadth_state), int(market_index_state)))


def evaluate_breadth_from_universe(
    universe_fms: pd.DataFrame,
    prior_history_df: Optional[pd.DataFrame],
    rules: Optional[ChampionRules] = None,
    *,
    asof_date: Optional[pd.Timestamp] = None,
) -> Tuple[BreadthTrendResult, pd.DataFrame]:
    """Compute today's breadth, upsert into history, evaluate trend.

    Returns ``(result, updated_history_df)``. Same-day upsert is idempotent
    (overwrites last row when ``date`` matches), matching BTM in-place update.
    """
    rules = rules or ChampionRules()

    # BTM: empty / missing FMS column → BRAKE_ZERO (no useful history update).
    if (
        universe_fms is None
        or universe_fms.empty
        or "FMS" not in getattr(universe_fms, "columns", [])
    ):
        empty_hist = (
            prior_history_df.copy()
            if prior_history_df is not None
            else pd.DataFrame(columns=["date", "breadth_ratio", "breadth_count"])
        )
        result = BreadthTrendResult(
            state=RegimeState.BRAKE_ZERO,
            cooling=False,
            below_floor=True,
            breadth_ratio=0.0,
            breadth_count=0,
            ma_short=0.0,
            ma_long=0.0,
            history_len=len(empty_hist),
        )
        return result, empty_hist

    snap = compute_breadth_snapshot(universe_fms, rules)
    row = {
        "date": pd.Timestamp(asof_date).normalize() if asof_date is not None else pd.NaT,
        "breadth_ratio": snap.breadth_ratio,
        "breadth_count": snap.breadth_count,
    }
    if prior_history_df is None or prior_history_df.empty:
        hist = pd.DataFrame([row])
    else:
        hist = prior_history_df.copy()
        if "date" in hist.columns and asof_date is not None:
            dt = pd.Timestamp(asof_date).normalize()
            hist["date"] = pd.to_datetime(hist["date"]).dt.normalize()
            mask = hist["date"] == dt
            if mask.any():
                hist.loc[mask, "breadth_ratio"] = snap.breadth_ratio
                hist.loc[mask, "breadth_count"] = snap.breadth_count
            else:
                hist = pd.concat([hist, pd.DataFrame([row])], ignore_index=True)
        else:
            hist = pd.concat([hist, pd.DataFrame([row])], ignore_index=True)

    ma_long_n = max(1, int(rules.breadth_ma_long))
    if len(hist) > ma_long_n:
        hist = hist.iloc[-ma_long_n:].reset_index(drop=True)

    result = evaluate_breadth_trend(hist, rules)
    return result, hist
