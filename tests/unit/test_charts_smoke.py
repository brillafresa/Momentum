"""Smoke tests for ui.charts pure Plotly builders."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ui.charts import (
    make_comparison_fig,
    make_detail_price_fig,
    make_drawdown_fig,
    rebase_100,
    shared_rebased_log_range,
)


def _panel(n: int = 80) -> pd.DataFrame:
    idx = pd.bdate_range("2025-01-01", periods=n)
    a = pd.Series(np.linspace(100, 130, n), index=idx)
    b = pd.Series(np.linspace(50, 70, n), index=idx)
    return pd.DataFrame({"AAA": a, "BBB": b})


def test_rebase_100_first_point():
    s = pd.Series([50.0, 55.0, 60.0])
    r = rebase_100(s)
    assert float(r.iloc[0]) == 100.0
    assert float(r.iloc[-1]) == 120.0


def test_comparison_and_detail_figs():
    prices = _panel()
    fig_c = make_comparison_fig(prices, period_key="3M", names={"AAA": "Aaa"})
    assert len(fig_c.data) == 2
    yrange = shared_rebased_log_range(prices, "3M")
    assert yrange is not None
    fig_d = make_detail_price_fig(
        prices["AAA"], hover_label="Aaa (AAA)", period_key="3M", y_log_range=yrange
    )
    assert len(fig_d.data) == 5  # rebased + MED3 + 3 EMA
    fig_dd = make_drawdown_fig(prices["AAA"], hover_label="Aaa", period_key="3M")
    assert len(fig_dd.data) == 1
