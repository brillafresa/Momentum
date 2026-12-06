# -*- coding: utf-8 -*-
"""UI watchlist / detail-view session bundles (no network I/O).

Fingerprint helpers and ``DetailViewAtom`` keep detail-view labels bound to the
exact price series used for charts so ticker/index drift cannot silently
mismatch chart data.

``rolling_close_median`` is re-exported from ``core.indicators`` (MED3 SSOT)
for detail-chart orchestration. Tradeability uses the same core helper;
alive_pullback FMS does not.

Momentum-table action labels (``classify_fms_action``) are UI-only; they do not
alter production FMS scoring.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from config import (
    FMS_ACTION_CUT_EXIT,
    FMS_ACTION_CUT_HIGH,
    FMS_ACTION_CUT_MID,
    FMS_ACTION_LABEL_HIGH,
    FMS_ACTION_LABEL_MID,
)
from core.fms_features import MOMENTUM_TABLE_FMS_FEATURE_ORDER
from core.indicators import rolling_close_median  # noqa: F401 — re-export for app.py

# Momentum-table action column (display name) and labels.
MOMENTUM_ACTION_COL = "적립/편출"
FMS_ACTION_HIGH = FMS_ACTION_LABEL_HIGH  # 적립 금액 라벨은 config에서 관리
FMS_ACTION_MID = FMS_ACTION_LABEL_MID
FMS_ACTION_HOLD = "적립중단"
FMS_ACTION_EXIT = "편출"
FMS_ACTION_MISSING = "-"


def _as_bool_tradeable(value: Any) -> bool:
    """Parse a Tradeable-like value; NaN/None/unknown → False (fail-closed)."""
    if value is None:
        return False
    try:
        if pd.isna(value):
            return False
    except (TypeError, ValueError):
        pass
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, float, np.integer, np.floating)):
        return bool(value) and value != 0
    s = str(value).strip().lower()
    if s in {"true", "1", "yes", "y", "t"}:
        return True
    return False


def classify_fms_action(
    fms: Any,
    tradeable: Any = True,
    *,
    cut_high: float = FMS_ACTION_CUT_HIGH,
    cut_mid: float = FMS_ACTION_CUT_MID,
    cut_exit: float = FMS_ACTION_CUT_EXIT,
) -> str:
    """Map pure FMS (+ tradeability) to a momentum-table action label.

    Priority:
    1. non-finite FMS → ``-``
    2. FMS < cut_exit → ``편출`` (ignores tradeable)
    3. not tradeable → ``적립중단``
    4. FMS >= cut_high → ``FMS_ACTION_HIGH`` (config label, e.g. ``50만``)
    5. FMS >= cut_mid → ``FMS_ACTION_MID`` (config label, e.g. ``30만``)
    6. else → ``적립중단``
    """
    try:
        f = float(fms)
    except (TypeError, ValueError):
        return FMS_ACTION_MISSING
    if not np.isfinite(f):
        return FMS_ACTION_MISSING
    if f < cut_exit:
        return FMS_ACTION_EXIT
    if not _as_bool_tradeable(tradeable):
        return FMS_ACTION_HOLD
    if f >= cut_high:
        return FMS_ACTION_HIGH
    if f >= cut_mid:
        return FMS_ACTION_MID
    return FMS_ACTION_HOLD


def build_fms_action_series(
    mom_df: pd.DataFrame,
    *,
    cut_high: float = FMS_ACTION_CUT_HIGH,
    cut_mid: float = FMS_ACTION_CUT_MID,
    cut_exit: float = FMS_ACTION_CUT_EXIT,
) -> pd.Series:
    """Build ``적립/편출`` labels for a momentum snapshot DataFrame.

    Uses ``Tradeable`` when present; else ``Filter_Status == \"정상\"``;
    else treats all rows as tradeable.
    """
    if mom_df is None or mom_df.empty or "FMS" not in mom_df.columns:
        return pd.Series(dtype=object, name=MOMENTUM_ACTION_COL)

    if "Tradeable" in mom_df.columns:
        tradeable = mom_df["Tradeable"].map(_as_bool_tradeable)
    elif "Filter_Status" in mom_df.columns:
        tradeable = mom_df["Filter_Status"].astype(str) == "정상"
    else:
        tradeable = pd.Series(True, index=mom_df.index)

    labels = [
        classify_fms_action(
            fms,
            is_tr,
            cut_high=cut_high,
            cut_mid=cut_mid,
            cut_exit=cut_exit,
        )
        for fms, is_tr in zip(mom_df["FMS"], tradeable)
    ]
    return pd.Series(labels, index=mom_df.index, name=MOMENTUM_ACTION_COL)


def symbols_for_detail_chart_scale(
    ordered_symbols: Sequence[str],
    mom: pd.DataFrame,
) -> List[str]:
    """Watchlist symbols included in shared detail-view y-range.

    v5.1+: include every symbol with a **finite** FMS. ``Tradeable`` must not
    exclude names — holdings with ``Tradeable=False`` (적립중단) still need to
    fit the Rebased/Drawdown scale. Pre-v5.1 ``FMS == -999`` exclusion is gone.
    """
    if mom is None or mom.empty or "FMS" not in mom.columns:
        return [str(s) for s in ordered_symbols]
    out: List[str] = []
    for sym in ordered_symbols:
        key = str(sym)
        if key not in mom.index:
            continue
        fms = mom.loc[key, "FMS"]
        try:
            if pd.isna(fms) or not np.isfinite(float(fms)):
                continue
        except (TypeError, ValueError):
            continue
        out.append(key)
    return out


def momentum_table_column_order(
    available_columns: Iterable[str],
    feature_order: Sequence[str] = MOMENTUM_TABLE_FMS_FEATURE_ORDER,
) -> List[str]:
    """Order momentum-table columns: FMS → action → features → deltas/filter.

    ``available_columns`` is the set of columns present on the display frame.
    Missing names are skipped.
    """
    available = list(available_columns)
    column_order: List[str] = []
    if "Symbol" in available:
        column_order.append("Symbol")
    if "FMS" in available:
        column_order.append("FMS")
    if MOMENTUM_ACTION_COL in available:
        column_order.append(MOMENTUM_ACTION_COL)
    for col in feature_order:
        if col in available and col not in column_order:
            column_order.append(col)
    for col in ("ΔFMS_1D", "ΔFMS_5D", "Tradeable", "Filter_Status"):
        if col in available and col not in column_order:
            column_order.append(col)
    remaining = sorted(c for c in available if c not in column_order)
    column_order.extend(remaining)
    return column_order


def _ts_key(ts: Any) -> Optional[str]:
    """Normalize a timestamp-like value to a stable string key."""
    if ts is None:
        return None
    try:
        if pd.isna(ts):
            return None
    except (TypeError, ValueError):
        pass
    try:
        return pd.Timestamp(ts).isoformat()
    except (TypeError, ValueError):
        return str(ts)


def fingerprint_price_panel(prices_krw: pd.DataFrame) -> Tuple:
    """Return a hashable fingerprint of a KRW price panel (no full DataFrame hash).

    Uses column order, per-column last valid index, and non-null counts so a
    newer bar or column set changes the fingerprint without hashing values.
    """
    if prices_krw is None or prices_krw.empty:
        return ("empty",)
    cols = tuple(str(c) for c in prices_krw.columns)
    parts: List[Tuple[str, Optional[str], int]] = []
    for col in prices_krw.columns:
        series = prices_krw[col]
        last = series.last_valid_index()
        n_valid = int(series.notna().sum())
        parts.append((str(col), _ts_key(last), n_valid))
    return ("prices", cols, tuple(parts))


def fingerprint_ohlc_panel(ohlc_data: Optional[pd.DataFrame]) -> Tuple:
    """Fingerprint an OHLC MultiIndex panel (symbol, field) or empty marker."""
    if ohlc_data is None or ohlc_data.empty:
        return ("ohlc_empty",)
    if isinstance(ohlc_data.columns, pd.MultiIndex):
        symbols = tuple(str(s) for s in ohlc_data.columns.get_level_values(0).unique())
    else:
        symbols = tuple(str(c) for c in ohlc_data.columns)
    parts: List[Tuple[str, Optional[str], int]] = []
    for sym in symbols:
        try:
            block = ohlc_data[sym] if isinstance(ohlc_data.columns, pd.MultiIndex) else ohlc_data[[sym]]
        except (KeyError, TypeError):
            continue
        if isinstance(block, pd.DataFrame):
            last = None
            n_valid = 0
            for col in block.columns:
                s = block[col]
                lv = s.last_valid_index()
                if last is None or (lv is not None and (last is None or lv > last)):
                    last = lv
                n_valid = max(n_valid, int(s.notna().sum()))
        else:
            last = block.last_valid_index()
            n_valid = int(block.notna().sum())
        parts.append((str(sym), _ts_key(last), n_valid))
    return ("ohlc", symbols, tuple(parts))


def watchlist_bundle_key(
    account_mode: str,
    watchlist: Sequence[str],
    min_data_period: str,
    prices_krw: pd.DataFrame,
    ohlc_data: Optional[pd.DataFrame] = None,
) -> Tuple:
    """Session memo key for the full watchlist price/OHLC/FMS bundle."""
    return (
        str(account_mode),
        tuple(str(s) for s in watchlist),
        str(min_data_period),
        fingerprint_price_panel(prices_krw),
        fingerprint_ohlc_panel(ohlc_data),
    )


@dataclass(frozen=True)
class DetailViewAtom:
    """Atomic detail-view payload: symbol identity bound to its price series."""

    symbol: str
    display_name: str
    series_krw: pd.Series
    period_key: str
    fingerprint: Tuple
    fms_row: Optional[pd.Series] = None

    def is_consistent(self) -> bool:
        """True iff series name and optional FMS row match ``symbol``."""
        if self.series_krw is None or self.series_krw.name != self.symbol:
            return False
        if self.fms_row is not None and self.fms_row.name != self.symbol:
            return False
        return True


def format_detail_view_caption(atom: DetailViewAtom) -> str:
    """Caption above the detail chart: symbol · name · FMS · 적립/편출.

    Uses the atom's bound ``fms_row`` when present so the label cannot drift
    from the selected symbol. Missing/non-finite FMS omits the score and shows
    ``-`` for the action.
    """
    parts: List[str] = [f"**{atom.symbol}**", str(atom.display_name)]
    row = atom.fms_row
    if row is None or "FMS" not in row.index:
        parts.append(f"{MOMENTUM_ACTION_COL} {FMS_ACTION_MISSING}")
        return " · ".join(parts)

    fms = row["FMS"]
    tradeable: Any = True
    if "Tradeable" in row.index:
        tradeable = row["Tradeable"]
    elif "Filter_Status" in row.index:
        tradeable = str(row["Filter_Status"]) == "정상"
    action = classify_fms_action(fms, tradeable)
    try:
        fms_f = float(fms)
        if np.isfinite(fms_f):
            parts.append(f"FMS {fms_f:.2f}")
        else:
            parts.append("FMS -")
    except (TypeError, ValueError):
        parts.append("FMS -")
    parts.append(f"{MOMENTUM_ACTION_COL} {action}")
    return " · ".join(parts)


def build_detail_view_atom(
    symbol: str,
    prices_krw: pd.DataFrame,
    name_map: Optional[Mapping[str, str]] = None,
    mom: Optional[pd.DataFrame] = None,
    period_key: str = "6M",
) -> Optional[DetailViewAtom]:
    """Build a DetailViewAtom for ``symbol`` or return None if missing.

    Never silently substitutes another column when ``symbol`` is absent.
    """
    if symbol is None or prices_krw is None or prices_krw.empty:
        return None
    sym = str(symbol)
    if sym not in prices_krw.columns:
        return None

    series = prices_krw[sym].copy()
    series.name = sym

    display = sym
    if name_map:
        mapped = name_map.get(sym)
        if mapped:
            display = str(mapped)

    fms_row: Optional[pd.Series] = None
    if mom is not None and not mom.empty and sym in mom.index:
        fms_row = mom.loc[sym].copy()
        fms_row.name = sym

    panel_fp = fingerprint_price_panel(prices_krw[[sym]])
    atom = DetailViewAtom(
        symbol=sym,
        display_name=display,
        series_krw=series,
        period_key=str(period_key),
        fingerprint=panel_fp,
        fms_row=fms_row,
    )
    if not atom.is_consistent():
        return None
    return atom


def reconcile_detail_selection(
    ordered_options: Sequence[str],
    current_symbol: Optional[str],
    default_sym: str,
) -> Tuple[str, int]:
    """Return (valid_symbol, index) for detail select against current options.

    If ``current_symbol`` is missing or not in options, fall back to ``default_sym``
    (or first option). Index is always derived from the resolved symbol.
    """
    options = [str(s) for s in ordered_options]
    if not options:
        return str(default_sym), 0

    default = str(default_sym) if str(default_sym) in options else options[0]
    if current_symbol is not None and str(current_symbol) in options:
        sym = str(current_symbol)
    else:
        sym = default
    return sym, options.index(sym)


SESSION_BUNDLE_KEY = "ui_watchlist_bundle"
SESSION_BUNDLE_FP_KEY = "ui_watchlist_bundle_fp"
DETAIL_ATOM_CACHE_KEY = "ui_detail_atom_cache"
DETAIL_SELECT_KEY = "detail_selectbox"
DETAIL_INDEX_KEY = "detail_symbol_index"


def clear_ui_session_caches(session_state: Dict[str, Any]) -> None:
    """Drop watchlist memo + detail atom caches from a session_state mapping."""
    for key in (
        SESSION_BUNDLE_KEY,
        SESSION_BUNDLE_FP_KEY,
        DETAIL_ATOM_CACHE_KEY,
        DETAIL_SELECT_KEY,
        DETAIL_INDEX_KEY,
    ):
        if key in session_state:
            del session_state[key]
