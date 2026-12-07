"""
Unit tests for momentum-table column order and shared detail-view y-range (v5.3.0).

Purpose
-------
Lock the UI helpers that survive the removal of the momentum-table action column (v5.3.0):
- ``symbols_for_detail_chart_scale``: shared y-range uses every finite FMS,
  regardless of ``Tradeable`` (v5.1.2).
- ``momentum_table_column_order``: exact display order, with no action column.

Usage (from repo root)
----------------------
    python -m pytest tests/unit/test_ui_table_and_scale.py -q
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from adapters.ui_data_bundle import (
    momentum_table_column_order,
    symbols_for_detail_chart_scale,
)
from core.fms_features import MOMENTUM_TABLE_FMS_FEATURE_ORDER


def test_detail_chart_scale_includes_not_tradeable_finite_fms() -> None:
    """Tradeable=False must not remove a symbol from the shared y-range."""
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


def test_momentum_table_column_order_exact() -> None:
    """Exact order: Symbol, FMS, features, deltas, Tradeable, Filter_Status, rest sorted.

    No action column may appear; it was removed in v5.3.0.
    """
    shuffled = [
        "Symbol",
        "FMS",
        "Tradeable",
        "Filter_Status",
        "ΔFMS_1D",
        "ΔFMS_5D",
        MOMENTUM_TABLE_FMS_FEATURE_ORDER[0],
        "Vol20(ann)",
        "AboveEMA50",
    ]
    expected = [
        "Symbol",
        "FMS",
        MOMENTUM_TABLE_FMS_FEATURE_ORDER[0],
        "ΔFMS_1D",
        "ΔFMS_5D",
        "Tradeable",
        "Filter_Status",
        "AboveEMA50",
        "Vol20(ann)",
    ]
    assert momentum_table_column_order(shuffled) == expected
