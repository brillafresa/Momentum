# -*- coding: utf-8 -*-
"""KRX ETF master -> Korean ETF universes (pure DataFrame logic, no I/O; v5.2.0).

Input is the KRX data system ``[13104] ETF 전종목 기본정보`` table (already
loaded into a DataFrame by a script; the file is cp949 and needs a KRX login).

Rules reproduced from the pre-v5.2 universe files (verified against the
2026-12-06 export):

- ``korean_etf_univers.csv`` (IRP): every ETF whose ``추적배수`` is ``일반``.
- ``korean_universe.csv`` (FREE) ETF part: ``기초시장분류 == 국내`` and
  ``추적배수 == 일반``. The stock part (KOSPI200 + KOSDAQ150) is preserved.
- v5.2.0 additionally drops long/short pair ETFs (``숏``), which KRX labels
  ``일반``, via :func:`core.universe_policy.is_leveraged_or_inverse_etf`.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Optional, Tuple

import pandas as pd

from core.universe_policy import (
    is_leveraged_or_inverse_etf,
    tracking_label_is_leveraged_or_inverse,
)

KRX_COL_CODE = "단축코드"
KRX_COL_NAME_SHORT = "한글종목약명"
KRX_COL_TRACKING = "추적배수"
KRX_COL_MARKET = "기초시장분류"
KRX_REQUIRED_COLUMNS = (
    KRX_COL_CODE,
    KRX_COL_NAME_SHORT,
    KRX_COL_TRACKING,
    KRX_COL_MARKET,
)

MARKET_DOMESTIC = "국내"

# Single SSOT for the snapshot column naming (script, loader, contract tests).
TRACKING_LABEL_COL = "TrackingLabel"
TRACKING_SNAPSHOT_COLUMNS: Tuple[str, ...] = (
    "Symbol",
    "Name",
    TRACKING_LABEL_COL,
    "MarketScope",
    "AsOf",
)

KRX_SYMBOL_SUFFIX = ".KS"

# ETF brand prefixes used to recognise stale ETF rows in korean_universe.csv.
# The brand must be followed by whitespace: ETF names are "<brand> <product>"
# while stocks such as "BNK금융지주", "IBK기업은행", "HK이노엔" have no space.
_ETF_BRAND_RE = re.compile(
    r"^(?:KODEX|TIGER|RISE|ACE|SOL|HANARO|PLUS|KIWOOM|KoAct|TIME|TIMEFOLIO|1Q|WON|"
    r"MIDAS|FOCUS|ARIRANG|KBSTAR|KOSEF|VITA|UNICORN|ITF|IBK|DAISHIN|BNK|HK|마이티)\s"
)


def normalize_krx_etf_frame(raw: pd.DataFrame, as_of: str) -> pd.DataFrame:
    """Reduce the raw KRX table to the snapshot schema.

    Args:
        raw: Raw KRX ``[13104]`` frame (Korean column names).
        as_of: ISO date (``YYYY-MM-DD``) of the export.

    Returns:
        Frame with :data:`TRACKING_SNAPSHOT_COLUMNS`, in input order.

    Raises:
        ValueError: missing columns or duplicated symbols.
    """
    missing = [c for c in KRX_REQUIRED_COLUMNS if c not in raw.columns]
    if missing:
        raise ValueError(f"KRX ETF table is missing columns: {missing}")
    out = pd.DataFrame(
        {
            "Symbol": raw[KRX_COL_CODE].astype(str).str.strip() + KRX_SYMBOL_SUFFIX,
            "Name": raw[KRX_COL_NAME_SHORT].astype(str).str.strip(),
            TRACKING_LABEL_COL: raw[KRX_COL_TRACKING].astype(str).str.strip(),
            "MarketScope": raw[KRX_COL_MARKET].astype(str).str.strip(),
            "AsOf": as_of,
        }
    ).reset_index(drop=True)
    dup = out["Symbol"][out["Symbol"].duplicated()].tolist()
    if dup:
        raise ValueError(f"Duplicated KRX symbols: {dup[:5]}")
    return out[list(TRACKING_SNAPSHOT_COLUMNS)]


def tracking_labels_from_snapshot(snapshot: pd.DataFrame) -> Dict[str, str]:
    """``{Symbol: TrackingLabel}`` lookup from a normalized snapshot frame."""
    if snapshot is None or snapshot.empty:
        return {}
    if TRACKING_LABEL_COL not in snapshot.columns or "Symbol" not in snapshot.columns:
        return {}
    return dict(zip(snapshot["Symbol"].astype(str), snapshot[TRACKING_LABEL_COL].astype(str)))


def _is_excluded_row(row: pd.Series) -> bool:
    return is_leveraged_or_inverse_etf(
        row["Symbol"],
        row["Name"],
        is_fund=True,
        tracking_label=row[TRACKING_LABEL_COL],
    )


def eligible_etf_rows(snapshot: pd.DataFrame, *, domestic_only: bool) -> pd.DataFrame:
    """ETF rows allowed in a Korean universe (plain tracking, no long/short)."""
    mask = snapshot[TRACKING_LABEL_COL].map(
        lambda v: tracking_label_is_leveraged_or_inverse(v) is False
    )
    if domestic_only:
        mask &= snapshot["MarketScope"] == MARKET_DOMESTIC
    plain = snapshot.loc[mask]
    keep = ~plain.apply(_is_excluded_row, axis=1) if len(plain) else pd.Series(dtype=bool)
    return plain.loc[keep].reset_index(drop=True)


def rebuild_irp_universe(snapshot: pd.DataFrame) -> pd.DataFrame:
    """IRP universe: all plain-tracking ETFs (``Symbol``, ``Name``), KRX order."""
    rows = eligible_etf_rows(snapshot, domestic_only=False)
    return rows[["Symbol", "Name"]].reset_index(drop=True)


def split_korean_universe_rows(
    existing: pd.DataFrame,
    known_etf_symbols: Iterable[str],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split ``korean_universe.csv`` rows into (stock rows, ETF rows).

    A row is an ETF when its symbol is in ``known_etf_symbols`` (KRX snapshot ∪
    previous IRP file) or its name starts with an ETF brand (covers delisted ETFs
    absent from both lists).
    """
    known = set(str(s) for s in known_etf_symbols)
    is_etf = existing["Symbol"].astype(str).isin(known) | existing["Name"].astype(
        str
    ).str.contains(_ETF_BRAND_RE)
    return existing.loc[~is_etf].reset_index(drop=True), existing.loc[is_etf].reset_index(drop=True)


def rebuild_korean_universe(
    snapshot: pd.DataFrame,
    existing: pd.DataFrame,
    old_irp_symbols: Iterable[str],
    *,
    expected_stock_rows: Optional[int] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Rebuild ``korean_universe.csv``: preserved stock rows + domestic plain ETFs.

    Args:
        snapshot: Normalized KRX snapshot.
        existing: Current ``korean_universe.csv`` (``Symbol``, ``Name``).
        old_irp_symbols: Symbols of the previous ``korean_etf_univers.csv``.
        expected_stock_rows: When given, abort if the preserved stock row count
            differs (guards against misclassifying stocks as ETFs).

    Returns:
        ``(new_universe, report)``.
    """
    known = set(snapshot["Symbol"].astype(str)) | set(str(s) for s in old_irp_symbols)
    stocks, old_etfs = split_korean_universe_rows(existing, known)
    if expected_stock_rows is not None and len(stocks) != expected_stock_rows:
        raise ValueError(
            f"Preserved stock rows {len(stocks)} != expected {expected_stock_rows}; "
            "review ETF/stock split before overwriting korean_universe.csv"
        )
    etfs = eligible_etf_rows(snapshot, domestic_only=True)[["Symbol", "Name"]]
    new_universe = pd.concat([stocks[["Symbol", "Name"]], etfs], ignore_index=True)
    report = diff_universes(old_etfs[["Symbol", "Name"]], etfs)
    report["stock_rows"] = int(len(stocks))
    report["total_rows"] = int(len(new_universe))
    return new_universe, report


def diff_universes(old: pd.DataFrame, new: pd.DataFrame) -> Dict[str, Any]:
    """Compare two ``Symbol``/``Name`` frames (added / removed / renamed)."""
    old_map = dict(zip(old["Symbol"].astype(str), old["Name"].astype(str)))
    new_map = dict(zip(new["Symbol"].astype(str), new["Name"].astype(str)))
    added: List[str] = [s for s in new_map if s not in old_map]
    removed: List[str] = [s for s in old_map if s not in new_map]
    renamed: List[Tuple[str, str, str]] = [
        (s, old_map[s], new_map[s])
        for s in new_map
        if s in old_map and old_map[s] != new_map[s]
    ]
    return {
        "old_rows": len(old_map),
        "new_rows": len(new_map),
        "added": added,
        "removed": removed,
        "renamed": renamed,
    }
