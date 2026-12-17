"""Smoke tests for ui.charts pure Plotly builders."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ui.charts import (
    DEFAULT_CHART_PERIOD,
    comparison_legend_top_margin,
    detail_option_labels,
    detail_price_bottom_margin,
    display_name_for_symbol,
    make_comparison_fig,
    make_detail_price_fig,
    make_drawdown_fig,
    rebase_100,
    shared_rebased_log_range,
    slice_prices_for_period,
    sort_symbols_by_fms,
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


def test_default_chart_period_is_3m():
    assert DEFAULT_CHART_PERIOD == "3M"


def test_slice_prices_for_period_3m_keeps_last_63_rows():
    prices = _panel(80)
    sliced = slice_prices_for_period(prices, "3M")
    assert len(sliced) == 63
    assert list(sliced.index) == list(prices.index[-63:])
    short = slice_prices_for_period(_panel(40), DEFAULT_CHART_PERIOD)
    assert len(short) == 40


def test_comparison_and_detail_figs():
    prices = _panel()
    fig_c = make_comparison_fig(prices, period_key="3M", names={"AAA": "Aaa"})
    assert len(fig_c.data) == 2
    assert fig_c.data[0].name == "Aaa"
    # Legend stays above the plot with enough top margin (v5 composition).
    assert fig_c.layout.legend.y == 1.02
    assert fig_c.layout.margin.t >= comparison_legend_top_margin(2)
    yrange = shared_rebased_log_range(prices, "3M")
    assert yrange is not None
    fig_d = make_detail_price_fig(
        prices["AAA"], hover_label="Aaa (AAA)", period_key="3M", y_log_range=yrange
    )
    assert len(fig_d.data) == 5  # rebased + MED3 + 3 EMA
    assert fig_d.layout.margin.b >= detail_price_bottom_margin()
    fig_dd = make_drawdown_fig(prices["AAA"], hover_label="Aaa", period_key="3M")
    assert len(fig_dd.data) == 1


def test_comparison_legend_margin_grows_with_series_count():
    assert comparison_legend_top_margin(2) < comparison_legend_top_margin(25)
    fig = make_comparison_fig(_dense_panel(25), period_key="3M")
    assert fig.layout.margin.t >= comparison_legend_top_margin(25)


def _dense_panel(n_cols: int) -> pd.DataFrame:
    idx = pd.bdate_range("2025-01-01", periods=40)
    data = {
        f"T{i:02d}": pd.Series(np.linspace(100, 100 + i, 40), index=idx)
        for i in range(n_cols)
    }
    return pd.DataFrame(data)


def test_sort_symbols_by_fms_descending():
    mom = pd.DataFrame(
        {"FMS": [3.0, 9.0, np.nan]},
        index=["LOW", "HIGH", "MISS"],
    )
    assert sort_symbols_by_fms(["LOW", "HIGH", "MISS", "GONE"], mom) == [
        "HIGH",
        "LOW",
        "GONE",
        "MISS",
    ]


def test_detail_option_labels_include_rank_and_name():
    labels = detail_option_labels(
        ["003490.KS", "AAPL"],
        {"003490.KS": "대한항공", "AAPL": "Apple"},
    )
    assert labels["003490.KS"].startswith("[01]")
    assert "대한항공" in labels["003490.KS"]
    assert "003490.KS" in labels["003490.KS"]
    assert labels["AAPL"].startswith("[02]")
    assert display_name_for_symbol("003490.KS", {"003490.KS": "대한항공"}) == (
        "대한항공 (003490.KS)"
    )
