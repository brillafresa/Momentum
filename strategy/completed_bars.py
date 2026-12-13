"""Truncate incomplete intraday bars by market session close (KST-aware).

Pure helpers — injectable ``now_kst``, no network / UI.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from typing import Iterable, List, Optional, Sequence, Tuple, Union
from zoneinfo import ZoneInfo

import pandas as pd

KST = ZoneInfo("Asia/Seoul")
NY = ZoneInfo("America/New_York")
KR_SESSION_END = time(15, 30)
US_SESSION_END = time(16, 0)  # America/New_York local


@dataclass(frozen=True)
class CompletedBarsResult:
    """Panel truncated to completed session closes plus audit metadata."""

    frame: pd.DataFrame
    truncated_bars: int
    kr_asof_date: Optional[date]
    us_asof_date: Optional[date]


def classify_market(symbol: str) -> str:
    """Return ``KR`` for KRX suffixes, else ``US`` (HK not in live universe)."""
    s = str(symbol).upper()
    if s.endswith(".KS") or s.endswith(".KQ"):
        return "KR"
    return "US"


def _as_kst(now_kst: Optional[datetime]) -> datetime:
    if now_kst is None:
        return datetime.now(tz=KST)
    if now_kst.tzinfo is None:
        return now_kst.replace(tzinfo=KST)
    return now_kst.astimezone(KST)


def _normalize_index(idx: pd.DatetimeIndex) -> pd.DatetimeIndex:
    if getattr(idx, "tz", None) is not None:
        return idx.tz_convert(None).normalize()
    return pd.DatetimeIndex(pd.to_datetime(idx)).normalize()


def _previous_weekday(d: date) -> date:
    out = d - timedelta(days=1)
    while out.weekday() >= 5:
        out -= timedelta(days=1)
    return out


def last_completed_session_date(market: str, now_kst: Optional[datetime] = None) -> date:
    """Latest calendar date whose daily bar is fully closed for ``market``."""
    now = _as_kst(now_kst)
    today_kst = now.date()

    if market == "KR":
        # KR trades Mon–Fri; session ends 15:30 KST.
        if today_kst.weekday() >= 5:
            return _previous_weekday(today_kst)
        if now.time() < KR_SESSION_END:
            return _previous_weekday(today_kst)
        return today_kst

    # US: session end is 16:00 America/New_York (DST-aware).
    now_ny = now.astimezone(NY)
    today_ny = now_ny.date()
    if today_ny.weekday() >= 5:
        return _previous_weekday(today_ny)
    if now_ny.time() < US_SESSION_END:
        return _previous_weekday(today_ny)
    return today_ny


def truncate_incomplete_bars(
    frame: pd.DataFrame,
    *,
    now_kst: Optional[datetime] = None,
    symbols: Optional[Sequence[str]] = None,
) -> CompletedBarsResult:
    """Keep only completed daily bars per market; drop incomplete session rows.

    ``frame`` must be DatetimeIndex rows × symbol columns (or MultiIndex OHLC).
    For MultiIndex columns ``(field, symbol)``, truncation applies to the date
    axis only (all fields share the same calendar).
    """
    if frame is None or frame.empty:
        return CompletedBarsResult(
            frame=frame.copy() if frame is not None else pd.DataFrame(),
            truncated_bars=0,
            kr_asof_date=None,
            us_asof_date=None,
        )

    out = frame.copy()
    out.index = _normalize_index(pd.DatetimeIndex(out.index))
    out = out.sort_index()

    kr_asof = last_completed_session_date("KR", now_kst)
    us_asof = last_completed_session_date("US", now_kst)
    kr_ts = pd.Timestamp(kr_asof)
    us_ts = pd.Timestamp(us_asof)

    cols = list(out.columns)
    if symbols is not None:
        sym_list = list(symbols)
    elif isinstance(out.columns, pd.MultiIndex):
        # OHLC MultiIndex: level -1 is symbol
        sym_list = list(dict.fromkeys(out.columns.get_level_values(-1)))
    else:
        sym_list = [str(c) for c in cols]

    truncated = 0

    if isinstance(out.columns, pd.MultiIndex):
        keep_cols: List[Tuple] = []
        for col in out.columns:
            sym = str(col[-1])
            mkt = classify_market(sym)
            asof = kr_ts if mkt == "KR" else us_ts
            series = out[col]
            n_drop = int((series.index > asof).sum())
            truncated += n_drop
            keep_cols.append(col)
        # Rebuild by masking rows per column group is awkward for MultiIndex;
        # instead clip each market's columns independently then recombine.
        pieces = []
        for col in keep_cols:
            sym = str(col[-1])
            asof = kr_ts if classify_market(sym) == "KR" else us_ts
            pieces.append(out.loc[out.index <= asof, [col]])
        if not pieces:
            clipped = out.iloc[0:0].copy()
        else:
            clipped = pd.concat(pieces, axis=1)
            # Align to union of remaining indexes with NaN for missing (caller
            # typically uses last valid). Prefer outer join then drop all-NaN rows.
            clipped = clipped.sort_index()
        return CompletedBarsResult(
            frame=clipped,
            truncated_bars=truncated,
            kr_asof_date=kr_asof,
            us_asof_date=us_asof,
        )

    # Flat symbol columns: truncate each column to its market asof.
    pieces = []
    for col in cols:
        sym = str(col)
        asof = kr_ts if classify_market(sym) == "KR" else us_ts
        series = out[col]
        n_drop = int((series.dropna().index > asof).sum()) if series.notna().any() else int(
            (series.index > asof).sum()
        )
        # Count calendar rows beyond asof that had any non-null in this column.
        beyond = series.index[series.index > asof]
        if len(beyond):
            truncated += int(series.loc[beyond].notna().sum())
        pieces.append(series.loc[series.index <= asof].rename(sym))

    clipped = pd.concat(pieces, axis=1) if pieces else out.iloc[0:0].copy()
    clipped = clipped.sort_index()
    return CompletedBarsResult(
        frame=clipped,
        truncated_bars=truncated,
        kr_asof_date=kr_asof,
        us_asof_date=us_asof,
    )


def truncate_price_panel_to_asof(
    frame: pd.DataFrame,
    *,
    kr_asof: date,
    us_asof: date,
) -> pd.DataFrame:
    """Clip a flat symbol panel using explicit as-of dates (offline helpers)."""
    if frame is None or frame.empty:
        return frame.copy() if frame is not None else pd.DataFrame()
    out = frame.copy()
    out.index = _normalize_index(pd.DatetimeIndex(out.index))
    kr_ts = pd.Timestamp(kr_asof)
    us_ts = pd.Timestamp(us_asof)
    pieces = []
    for col in out.columns:
        asof = kr_ts if classify_market(str(col)) == "KR" else us_ts
        pieces.append(out[col].loc[out.index <= asof])
    return pd.concat(pieces, axis=1).sort_index() if pieces else out.iloc[0:0]
