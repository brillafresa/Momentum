"""Ticker → display-name lookup for execution checklist (KR + overseas)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Union

import pandas as pd

PathLike = Union[str, Path]


def clean_display_name(name: str) -> str:
    """Strip fractional / noise suffixes from HTS names."""
    text = str(name or "").strip()
    if text.endswith("(소수)"):
        text = text[: -len("(소수)")].strip()
    return text


def load_symbol_names_cache(path: PathLike) -> Dict[str, str]:
    """Load ``symbol_names_cache.json`` (Symbol → Name). Missing file → {}."""
    p = Path(path)
    if not p.is_file():
        return {}
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}
    out: Dict[str, str] = {}
    if not isinstance(raw, dict):
        return out
    for k, v in raw.items():
        sym = str(k or "").strip()
        nm = clean_display_name(str(v or ""))
        if sym and nm:
            out[sym] = nm
    return out


def names_from_universe_csv(path: PathLike) -> Dict[str, str]:
    """Symbol → Name from a universe CSV (Symbol/Name or Company)."""
    p = Path(path)
    if not p.is_file():
        return {}
    try:
        udf = pd.read_csv(p, dtype=str).fillna("")
    except Exception:
        return {}
    sym_col = "Symbol" if "Symbol" in udf.columns else None
    name_col = (
        "Name"
        if "Name" in udf.columns
        else ("Company" if "Company" in udf.columns else None)
    )
    if not sym_col or not name_col:
        return {}
    out: Dict[str, str] = {}
    for _, row in udf.iterrows():
        sym = str(row.get(sym_col) or "").strip()
        nm = clean_display_name(str(row.get(name_col) or ""))
        if sym and nm and sym not in out:
            out[sym] = nm
    return out


def names_from_name_to_symbol(name_to_sym: Mapping[str, str]) -> Dict[str, str]:
    """Invert Name→Symbol map (first symbol wins when building; keep first name)."""
    out: Dict[str, str] = {}
    for name, sym in name_to_sym.items():
        sym_s = str(sym).strip()
        nm = clean_display_name(str(name or ""))
        if sym_s and nm and sym_s not in out:
            out[sym_s] = nm
    return out


def names_from_portfolio(portfolio: Any) -> Dict[str, str]:
    """Symbol → Name from PortfolioState / dict with ``positions``."""
    out: Dict[str, str] = {}
    if portfolio is None:
        return out
    positions = getattr(portfolio, "positions", None)
    if positions is None and isinstance(portfolio, Mapping):
        positions = portfolio.get("positions")
    if not isinstance(positions, Mapping):
        return out
    for ticker, pos in positions.items():
        t = str(ticker or "").strip()
        if hasattr(pos, "name"):
            nm = clean_display_name(str(getattr(pos, "name", "") or ""))
        elif isinstance(pos, Mapping):
            nm = clean_display_name(str(pos.get("name") or pos.get("Name") or ""))
        else:
            nm = ""
        if t and nm:
            out[t] = nm
    return out


def names_from_hts_parse(parsed: Any) -> Dict[str, str]:
    """Symbol → Name from holdings / auto orders on an HTS parse result."""
    out: Dict[str, str] = {}
    if parsed is None:
        return out
    for h in getattr(parsed, "holdings", []) or []:
        t = str(getattr(h, "ticker", "") or "").strip()
        n = clean_display_name(str(getattr(h, "name", "") or ""))
        if t and n:
            out[t] = n
    for a in getattr(parsed, "auto_orders", []) or []:
        t = str(getattr(a, "ticker", "") or "").strip()
        n = clean_display_name(str(getattr(a, "name", "") or ""))
        if t and n and t not in out:
            out[t] = n
    return out


def names_from_snapshot(snap: Optional[pd.DataFrame]) -> Dict[str, str]:
    """Symbol → Name from daily snapshot if a Name column exists."""
    out: Dict[str, str] = {}
    if snap is None or getattr(snap, "empty", True):
        return out
    if "Name" not in getattr(snap, "columns", []):
        return out
    for sym, row in snap.iterrows():
        n = clean_display_name(str(row.get("Name") or ""))
        if n:
            out[str(sym)] = n
    return out


def merge_ticker_names(*maps: Mapping[str, str]) -> Dict[str, str]:
    """Merge maps left→right; later non-empty names override earlier ones."""
    out: Dict[str, str] = {}
    for m in maps:
        if not m:
            continue
        for k, v in m.items():
            sym = str(k or "").strip()
            nm = clean_display_name(str(v or ""))
            if sym and nm:
                out[sym] = nm
    return out
