"""Pure Plotly chart builders for the v6 execution cockpit (no Streamlit)."""

from __future__ import annotations

from typing import Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from core.indicators import ema, rolling_close_median

CHART_WIN_MAP = {"1M": 21, "3M": 63, "6M": 126, "1Y": 252, "2Y": 504}
DEFAULT_CHART_PERIOD = "3M"
# Horizontal legend wraps ~10 tickers per row at typical wide layout width.
_LEGEND_ITEMS_PER_ROW = 10
_LEGEND_ROW_PX = 18


def rebase_100(s: pd.Series) -> pd.Series:
    """Rebase a price series so the first valid value is 100."""
    s = s.dropna()
    if s.empty:
        return s
    base = float(s.iloc[0])
    if base <= 0 or pd.isna(base):
        return pd.Series(dtype=float, index=s.index)
    return (s / base) * 100.0


def slice_prices_for_period(prices: pd.DataFrame, period_key: str) -> pd.DataFrame:
    """Keep the last N trading rows for ``period_key``."""
    if prices is None or prices.empty:
        return prices if prices is not None else pd.DataFrame()
    win = CHART_WIN_MAP.get(period_key, 126)
    if prices.shape[0] > win:
        return prices.iloc[-win:]
    return prices


def comparison_legend_top_margin(n_series: int) -> int:
    """Top margin so a horizontal legend above the plot does not cover traces.

    v5 used ``y=1.02`` with a thin margin (Top-N charts). Portfolio holdings can
    wrap into many legend rows; expand ``t`` so the plot area stays clear.
    """
    n = max(0, int(n_series))
    rows = max(1, (n + _LEGEND_ITEMS_PER_ROW - 1) // _LEGEND_ITEMS_PER_ROW) if n else 1
    return int(max(28, 10 + rows * _LEGEND_ROW_PX))


def detail_price_bottom_margin() -> int:
    """Bottom margin so the below-plot EMA/MED3 legend clears the axes."""
    return 56


def sort_symbols_by_fms(
    symbols: Sequence[str],
    mom: Optional[pd.DataFrame],
) -> list[str]:
    """Return ``symbols`` ordered by FMS descending (missing/NaN last).

    Matches v5 detail select ordering (``mom_ranked``). Stable for ties.
    """
    ordered = [str(s) for s in symbols]
    if not ordered:
        return []
    if mom is None or getattr(mom, "empty", True) or "FMS" not in getattr(mom, "columns", []):
        return ordered

    def _key(sym: str) -> Tuple[int, float, str]:
        if sym not in mom.index:
            return (1, 0.0, sym)
        try:
            val = float(mom.loc[sym, "FMS"])
        except (TypeError, ValueError):
            return (1, 0.0, sym)
        if pd.isna(val) or not np.isfinite(val):
            return (1, 0.0, sym)
        return (0, -val, sym)

    return sorted(ordered, key=_key)


def detail_option_labels(
    ordered_symbols: Sequence[str],
    name_map: Optional[Mapping[str, str]] = None,
) -> dict[str, str]:
    """v5-style select labels: ``[01] Name (TICKER)`` (rank is FMS order)."""
    opts = [str(s) for s in ordered_symbols]
    width = max(2, len(str(max(1, len(opts)))))
    out: dict[str, str] = {}
    for idx, sym in enumerate(opts, 1):
        nm = ""
        if name_map:
            nm = str(name_map.get(sym) or "").strip()
        if nm and nm != sym:
            display = f"{nm} ({sym})"
        else:
            display = sym
        out[sym] = f"[{idx:0{width}d}] {display}"
    return out


def display_name_for_symbol(
    symbol: str,
    name_map: Optional[Mapping[str, str]] = None,
) -> str:
    """``Name (TICKER)`` when a distinct name exists; else bare ticker."""
    sym = str(symbol or "").strip()
    if not sym:
        return ""
    nm = ""
    if name_map:
        nm = str(name_map.get(sym) or "").strip()
    if nm and nm != sym:
        return f"{nm} ({sym})"
    return sym


def shared_rebased_log_range(
    prices: pd.DataFrame,
    period_key: str,
) -> Optional[tuple[float, float]]:
    """Log10 y-range across rebased series (shared detail scale)."""
    if prices is None or prices.empty:
        return None
    sub = slice_prices_for_period(prices, period_key)
    rebased_list = []
    for col in sub.columns:
        s_col = sub[col].dropna()
        if s_col.empty:
            continue
        rebased_list.append(rebase_100(s_col))
    if not rebased_list:
        return None
    all_vals = pd.concat(rebased_list, axis=0).dropna()
    all_vals = all_vals[all_vals > 0]
    if all_vals.empty:
        return None
    mn = float(all_vals.min())
    mx = float(all_vals.max())
    mn = max(mn, 1e-6)
    mx = max(mx, mn * 1.000001)
    return (float(np.log10(mn)), float(np.log10(mx)))


def shared_drawdown_range(
    prices: pd.DataFrame,
    period_key: str,
) -> Optional[tuple[float, float]]:
    """Shared drawdown % y-range across columns."""
    if prices is None or prices.empty:
        return None
    win = CHART_WIN_MAP.get(period_key, 126)
    dd_list = []
    for col in prices.columns:
        s_col = prices[col].dropna()
        if s_col.empty:
            continue
        s_win = s_col.iloc[-win:] if s_col.shape[0] > win else s_col
        roll_max = s_win.cummax()
        dd_list.append((s_win / roll_max - 1.0) * 100.0)
    if not dd_list:
        return None
    dd_vals = pd.concat(dd_list, axis=0).dropna()
    if dd_vals.empty:
        return None
    mn = float(dd_vals.min())
    mx = float(dd_vals.max())
    if mn == mx:
        return (mn - 1.0, mx + 1.0)
    pad = (mx - mn) * 0.05
    return (mn - pad, mx + pad)


def make_comparison_fig(
    prices_krw: pd.DataFrame,
    *,
    period_key: str = DEFAULT_CHART_PERIOD,
    names: Optional[Mapping[str, str]] = None,
    height: int = 420,
) -> go.Figure:
    """Multi-symbol Rebased-100 log comparison chart (v5 legend composition)."""
    fig = go.Figure()
    empty_layout = dict(height=height, margin=dict(l=10, r=10, t=28, b=10))
    if prices_krw is None or prices_krw.empty:
        fig.update_layout(**empty_layout)
        return fig
    df_view = slice_prices_for_period(prices_krw.dropna(how="all"), period_key)
    if df_view.empty:
        fig.update_layout(**empty_layout)
        return fig
    n_traces = 0
    for c in df_view.columns:
        s = df_view[c].dropna()
        if s.empty:
            continue
        s100 = rebase_100(s)
        ticker = str(c)
        pretty = ""
        if names:
            pretty = str(names.get(ticker) or "").strip()
        # Legend: short display name when available (less wrap than raw tickers).
        legend_name = pretty if pretty and pretty != ticker else ticker
        hover_name = f"{pretty} ({ticker})" if pretty and pretty != ticker else ticker
        fig.add_trace(
            go.Scatter(
                x=s100.index,
                y=s100.values,
                mode="lines",
                name=legend_name,
                customdata=np.array([hover_name] * len(s100)),
                hovertemplate="%{customdata}<br>%{x|%Y-%m-%d}<br>Index:%{y:.2f}<extra></extra>",
            )
        )
        n_traces += 1
    top_m = comparison_legend_top_margin(n_traces)
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=top_m, b=10),
        yaxis=dict(type="log", title="Rebased 100"),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            font=dict(size=10),
            bgcolor="rgba(255,255,255,0.85)",
            itemsizing="constant",
            traceorder="normal",
        ),
        uirevision=f"cmp-{period_key}-{n_traces}",
    )
    return fig


def make_detail_price_fig(
    series_krw: pd.Series,
    *,
    hover_label: str = "",
    period_key: str = DEFAULT_CHART_PERIOD,
    y_log_range: Optional[tuple[float, float]] = None,
    height: int = 420,
) -> go.Figure:
    """Single-name Rebased 100 + MED3 + EMA20/50/200 (log y)."""
    fig = go.Figure()
    s_full = series_krw.dropna() if series_krw is not None else pd.Series(dtype=float)
    bottom_m = detail_price_bottom_margin()
    if s_full.empty:
        fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=bottom_m))
        return fig
    win = CHART_WIN_MAP.get(period_key, 126)
    s = s_full.iloc[-win:] if s_full.shape[0] > win else s_full
    s100 = rebase_100(s)
    med3 = rolling_close_median(s100, window=3)
    e20, e50, e200 = ema(s100, 20), ema(s100, 50), ema(s100, 200)
    label = hover_label or "series"
    fig.add_trace(
        go.Scatter(
            x=s100.index,
            y=s100.values,
            mode="lines",
            name="Rebased(100)",
            customdata=np.array([label] * len(s100)),
            hovertemplate="%{customdata}<br>%{x|%Y-%m-%d}<br>%{y:.2f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=med3.index,
            y=med3.values,
            mode="lines",
            name="MED3",
            line=dict(color="#c8c8c8", width=1),
            customdata=np.array([label] * len(med3)),
            hovertemplate="%{customdata}<br>MED3<br>%{x|%Y-%m-%d}<br>%{y:.2f}<extra></extra>",
        )
    )
    for name, series in (("EMA20", e20), ("EMA50", e50), ("EMA200", e200)):
        fig.add_trace(
            go.Scatter(
                x=series.index,
                y=series.values,
                mode="lines",
                name=name,
                customdata=np.array([label] * len(series)),
                hovertemplate="%{customdata}<br>"
                + name
                + "<br>%{x|%Y-%m-%d}<br>%{y:.2f}<extra></extra>",
            )
        )
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=10, b=bottom_m),
        yaxis_title="Rebased 100 (log)",
        yaxis=dict(type="log"),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.12,
            xanchor="center",
            x=0.5,
            font=dict(size=10),
            bgcolor="rgba(255,255,255,0.85)",
            itemsizing="constant",
        ),
        uirevision=f"det-{period_key}-{label}",
    )
    if y_log_range is not None:
        fig.update_yaxes(range=[y_log_range[0], y_log_range[1]])
    return fig


def make_drawdown_fig(
    series_krw: pd.Series,
    *,
    hover_label: str = "",
    period_key: str = DEFAULT_CHART_PERIOD,
    y_range: Optional[tuple[float, float]] = None,
    height: int = 180,
) -> go.Figure:
    """Drawdown (%) from windowed price series."""
    s_full = series_krw.dropna() if series_krw is not None else pd.Series(dtype=float)
    win = CHART_WIN_MAP.get(period_key, 126)
    s = s_full.iloc[-win:] if s_full.shape[0] > win else s_full
    label = hover_label or "series"
    if s.empty:
        fig = go.Figure()
        fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10))
        return fig
    roll_max = s.cummax()
    dd = (s / roll_max - 1.0) * 100.0
    fig = go.Figure(
        [
            go.Scatter(
                x=dd.index,
                y=dd.values,
                mode="lines",
                name="Drawdown(%)",
                customdata=np.array([label] * len(dd)),
                hovertemplate="%{customdata}<br>Drawdown<br>%{x|%Y-%m-%d}<br>%{y:.2f}%<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=10, b=10),
        yaxis_title="%",
        uirevision=f"dd-{period_key}-{label}",
    )
    if y_range is not None:
        fig.update_yaxes(range=[y_range[0], y_range[1]])
    return fig
