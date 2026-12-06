"""
Unit tests for momentum-table action labels + detail chart scale (v5.1.1–5.2.0).

v5.2.0: 편출 컷 ``FMS_ACTION_CUT_EXIT`` 1.5 → 0.75 (FMS < 0.75 → 편출).

Purpose
-------
Lock ``classify_fms_action`` / ``build_fms_action_series`` /
``momentum_table_column_order`` / ``symbols_for_detail_chart_scale``
without Streamlit or network I/O.

Covered behaviors
-----------------
- Boundary cuts at config FMS_ACTION_CUT_* (unrounded FMS)
- Tradeable=False → 적립중단 when FMS >= cut_exit; 편출 when below
- NaN FMS → "-"; Tradeable NaN fail-closed
- Filter_Status fallback when Tradeable column missing
- Column order: FMS immediately followed by MOMENTUM_ACTION_COL
- Detail y-range (v5.1.2): finite FMS included even when Tradeable=False

Usage (from repo root)
----------------------
    python -m pytest tests/unit/test_momentum_table_action.py -q
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from adapters.ui_data_bundle import (
    FMS_ACTION_EXIT,
    FMS_ACTION_HOLD,
    FMS_ACTION_MISSING,
    FMS_ACTION_200K,
    FMS_ACTION_300K,
    MOMENTUM_ACTION_COL,
    build_fms_action_series,
    classify_fms_action,
    momentum_table_column_order,
    symbols_for_detail_chart_scale,
)
from config import (
    FMS_ACTION_CUT_200K,
    FMS_ACTION_CUT_300K,
    FMS_ACTION_CUT_EXIT,
)
from core.fms_features import MOMENTUM_TABLE_FMS_FEATURE_ORDER


@pytest.mark.parametrize(
    "fms, tradeable, expected",
    [
        (7.5, True, FMS_ACTION_300K),
        (7.49, True, FMS_ACTION_200K),
        (4.5, True, FMS_ACTION_200K),
        (4.499, True, FMS_ACTION_HOLD),
        (1.5, True, FMS_ACTION_HOLD),
        (1.49, True, FMS_ACTION_HOLD),  # v5.2.0: 구 편출선(1.5) 아래도 이제 적립중단
        (0.75, True, FMS_ACTION_HOLD),  # exit cut inclusive-hold boundary
        (0.749, True, FMS_ACTION_EXIT),
        (30.0, False, FMS_ACTION_HOLD),
        (0.8, False, FMS_ACTION_HOLD),  # Tradeable=False & FMS >= cut → 적립중단
        (0.7, False, FMS_ACTION_EXIT),
        (float("nan"), True, FMS_ACTION_MISSING),
        (7.5, float("nan"), FMS_ACTION_HOLD),  # Tradeable NaN → fail-closed
    ],
)
def test_classify_fms_action_boundaries(fms, tradeable, expected) -> None:
    assert classify_fms_action(fms, tradeable) == expected


def test_classify_uses_config_cuts_as_defaults() -> None:
    assert FMS_ACTION_CUT_300K == pytest.approx(7.5)
    assert FMS_ACTION_CUT_200K == pytest.approx(4.5)
    assert FMS_ACTION_CUT_EXIT == pytest.approx(0.75)
    assert classify_fms_action(FMS_ACTION_CUT_300K, True) == FMS_ACTION_300K
    assert classify_fms_action(FMS_ACTION_CUT_200K, True) == FMS_ACTION_200K
    assert classify_fms_action(FMS_ACTION_CUT_EXIT, True) == FMS_ACTION_HOLD
    assert classify_fms_action(
        math.nextafter(FMS_ACTION_CUT_EXIT, -math.inf), True
    ) == FMS_ACTION_EXIT


def test_build_fms_action_series_with_tradeable() -> None:
    mom = pd.DataFrame(
        {
            "FMS": [7.5, 4.499, 0.5, np.nan],
            "Tradeable": [True, True, True, True],
        },
        index=["A", "B", "C", "D"],
    )
    actions = build_fms_action_series(mom)
    assert list(actions) == [
        FMS_ACTION_300K,
        FMS_ACTION_HOLD,
        FMS_ACTION_EXIT,
        FMS_ACTION_MISSING,
    ]
    assert actions.name == MOMENTUM_ACTION_COL


def test_build_fms_action_series_filter_status_fallback() -> None:
    mom = pd.DataFrame(
        {
            "FMS": [8.0, 8.0],
            "Filter_Status": ["정상", "치명적 변동성"],
        },
        index=["OK", "DQ"],
    )
    actions = build_fms_action_series(mom)
    assert actions.loc["OK"] == FMS_ACTION_300K
    assert actions.loc["DQ"] == FMS_ACTION_HOLD


def test_build_fms_action_series_no_tradeability_cols_defaults_true() -> None:
    mom = pd.DataFrame({"FMS": [5.0]}, index=["X"])
    assert build_fms_action_series(mom).loc["X"] == FMS_ACTION_200K


def test_detail_chart_scale_includes_not_tradeable_finite_fms() -> None:
    """Tradeable=False (적립중단) must still participate in shared y-range."""
    mom = pd.DataFrame(
        {
            "FMS": [8.0, 5.0, np.nan],
            "Tradeable": [False, True, True],
        },
        index=["HOLD_DQ", "OK", "MISSING"],
    )
    scaled = symbols_for_detail_chart_scale(
        ["HOLD_DQ", "OK", "MISSING", "ABSENT"], mom
    )
    assert scaled == ["HOLD_DQ", "OK"]


def test_momentum_table_column_order_action_right_after_fms() -> None:
    cols = [
        "Symbol",
        "FMS",
        MOMENTUM_ACTION_COL,
        "Tradeable",
        "Filter_Status",
        "ΔFMS_1D",
        "ΔFMS_5D",
        MOMENTUM_TABLE_FMS_FEATURE_ORDER[0],
        "Vol20(ann)",
        "AboveEMA50",
    ]
    ordered = momentum_table_column_order(cols)
    fms_i = ordered.index("FMS")
    assert ordered[fms_i + 1] == MOMENTUM_ACTION_COL
    assert ordered.index("Tradeable") > ordered.index("ΔFMS_5D")
    assert ordered.index(MOMENTUM_TABLE_FMS_FEATURE_ORDER[0]) == fms_i + 2
