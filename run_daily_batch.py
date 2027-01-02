#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Daily batch for v6 execution cockpit (Phase 3-1).

Loads US+KR universe (``.HK`` excluded at runtime), scores full panels with
completed-bar guards, writes ``state/`` snapshots + breadth history (gap
backfill on panel trade dates only), and evaluates v2.0.0 regime gates.

Offline tests inject ``MarketDataPort`` / ``state_dir`` / ``now_kst`` — no live
yfinance when those are provided.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import pytz

from core.fms import compute_fms_snapshot, momentum_now_and_delta
from core.indicators import ema, rolling_close_median
from core.universe_policy import filter_leveraged_or_inverse
from strategy.completed_bars import (
    classify_market,
    last_completed_session_date,
    truncate_incomplete_bars,
)
from strategy.regime import (
    RegimeState,
    compute_breadth_snapshot,
    effective_market_gate,
    empty_today_breadth_brake,
    evaluate_breadth_trend,
    evaluate_index_gate,
)
from strategy.rules import ChampionRules

KST = pytz.timezone("Asia/Seoul")
STATE_DIR_DEFAULT = Path("state")
BREADTH_CSV_NAME = "breadth_history.csv"
SNAPSHOT_DIR_NAME = "daily_snapshots"
PORTFOLIO_STATE_NAME = "portfolio_state.json"
GATE_US = "VOO"
GATE_KR = "102110.KS"
GATE_FX = "USDKRW=X"


def _ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def exclude_hk_symbols(symbols: Sequence[str]) -> List[str]:
    return [s for s in symbols if not str(s).upper().endswith(".HK")]


def load_us_kr_universe(
    *,
    skip_universe_update: bool = True,
    screened_path: str = "screened_universe.csv",
    korean_path: str = "korean_universe.csv",
) -> Tuple[List[str], str]:
    """Load Finviz US + KR universe; never merge Hong Kong."""
    from universe_utils import (
        _exclude_leveraged_inverse,
        update_universe_file,
    )

    if not skip_universe_update:
        ok, msg, n = update_universe_file()
        if not ok:
            return [], f"universe update failed: {msg}"

    symbols: List[str] = []
    li_n = 0
    if os.path.exists(screened_path):
        usa = pd.read_csv(screened_path)
        usa, excl = _exclude_leveraged_inverse(
            usa,
            symbol_col="Symbol",
            name_col="Name" if "Name" in usa.columns else None,
        )
        li_n += len(excl)
        symbols.extend(usa["Symbol"].astype(str).tolist())
    if os.path.exists(korean_path):
        kor = pd.read_csv(korean_path)
        kor, excl = _exclude_leveraged_inverse(
            kor,
            symbol_col="Symbol",
            name_col="Name" if "Name" in kor.columns else None,
        )
        li_n += len(excl)
        symbols.extend(kor["Symbol"].astype(str).tolist())

    symbols = exclude_hk_symbols(list(dict.fromkeys(symbols)))
    msg = f"US+KR universe {len(symbols)} (L&I dropped {li_n}, HK excluded)"
    return symbols, msg


def load_held_tickers(portfolio_state_path: Path) -> List[str]:
    if not portfolio_state_path.exists():
        return []
    try:
        raw = json.loads(portfolio_state_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    held: List[str] = []
    if isinstance(raw, dict):
        positions = raw.get("positions") or raw.get("holdings") or {}
        if isinstance(positions, dict):
            held.extend(str(k) for k in positions.keys())
        elif isinstance(positions, list):
            for item in positions:
                if isinstance(item, str):
                    held.append(item)
                elif isinstance(item, dict) and "symbol" in item:
                    held.append(str(item["symbol"]))
                elif isinstance(item, dict) and "ticker" in item:
                    held.append(str(item["ticker"]))
    return exclude_hk_symbols(list(dict.fromkeys(held)))


def panel_valid_trade_dates(
    prices: pd.DataFrame,
    symbols: Sequence[str],
) -> pd.DatetimeIndex:
    """Dates with ≥1 finite price among non-HK universe symbols."""
    if prices is None or prices.empty:
        return pd.DatetimeIndex([])
    cols = [
        c
        for c in symbols
        if c in prices.columns and not str(c).upper().endswith(".HK")
    ]
    if not cols:
        return pd.DatetimeIndex([])
    sub = prices[cols].apply(pd.to_numeric, errors="coerce")
    mask = np.isfinite(sub.to_numpy(dtype=float)).any(axis=1)
    idx = pd.DatetimeIndex(pd.to_datetime(prices.index)).normalize()
    return pd.DatetimeIndex(idx[mask]).sort_values().unique()


def _ohlc_field(ohlc: Optional[pd.DataFrame], symbol: str, field: str) -> pd.Series:
    if ohlc is None or ohlc.empty:
        return pd.Series(dtype=float)
    if isinstance(ohlc.columns, pd.MultiIndex):
        # Prefer (symbol, field) then (field, symbol)
        for key in ((symbol, field), (field, symbol)):
            if key in ohlc.columns:
                s = ohlc[key].astype(float)
                s.index = pd.DatetimeIndex(pd.to_datetime(s.index)).normalize()
                return s
        # level search
        try:
            if symbol in ohlc.columns.get_level_values(0):
                s = ohlc[symbol][field].astype(float)
                s.index = pd.DatetimeIndex(pd.to_datetime(s.index)).normalize()
                return s
        except Exception:
            pass
        try:
            if field in ohlc.columns.get_level_values(0) and symbol in ohlc.columns.get_level_values(1):
                s = ohlc[(field, symbol)].astype(float)
                s.index = pd.DatetimeIndex(pd.to_datetime(s.index)).normalize()
                return s
        except Exception:
            pass
    return pd.Series(dtype=float)


def _symbol_bar_date(
    ohlc: Optional[pd.DataFrame],
    native_panel: Optional[pd.DataFrame],
    symbol: str,
) -> Optional[date]:
    """Last real completed bar date for ``symbol`` after session truncation."""
    series = _decision_close_series(ohlc, native_panel, symbol)
    if series is None or series.empty:
        return None
    last = series.dropna()
    if last.empty:
        return None
    ts = pd.Timestamp(last.index[-1])
    if pd.isna(ts):
        return None
    return ts.date()


def _decision_close_series(
    ohlc: Optional[pd.DataFrame],
    native_panel: Optional[pd.DataFrame],
    symbol: str,
) -> pd.Series:
    """Raw OHLC Close for decision MED3/EMA; native Adj only if Close is missing.

    FMS keeps the Adj Close panel. Snapshot ``Close``/``Low`` stay raw. When a
    day's Adj Close and raw Close diverge (dividends), trail and Group 1 must
    still share units and the same raw Close path as ``Low``.
    """
    close_s = _ohlc_field(ohlc, symbol, "Close")
    raw = close_s.dropna().astype(float) if not close_s.dropna().empty else pd.Series(dtype=float)
    if not raw.empty:
        return raw
    if native_panel is not None and symbol in native_panel.columns:
        return native_panel[symbol].dropna()
    return pd.Series(dtype=float)


def build_snapshot_frame(
    *,
    mom: pd.DataFrame,
    prices_krw: pd.DataFrame,
    ohlc: Optional[pd.DataFrame],
    fx_to_krw: Dict[str, float],
    asof_by_symbol: Dict[str, date],
    prices_native: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Assemble per-symbol daily snapshot columns (all names kept).

    ``Close_KRW`` stays on the KRW panel used by FMS (Adj Close). Decision
    columns ``MED3`` / ``EMA20`` / ``EMA50`` / ``EMA200`` use OHLC raw Close
    so they share the same series and currency as snapshot ``Close`` and
    ``Low``. ``R_1M`` is the native Close 21-row ratio and does not follow
    the KRW/FX path. When OHLC Close is missing, decision MED3/EMA fall back
    to ``prices_native`` (Adj Close) for scale only; snapshot ``Close`` stays
    NaN. When ``prices_native`` is omitted, the KRW panel is reused
    (KR-only callers). ``AsOf_Date`` stays the market completed-session date.
    ``Bar_Date`` is the last real bar on that series, so a holiday can advance
    ``AsOf_Date`` without pretending a new trail bar printed.
    """
    rows = []
    native_panel = prices_native if prices_native is not None else prices_krw
    for sym in mom.index.astype(str):
        px = prices_krw[sym].dropna() if sym in prices_krw.columns else pd.Series(dtype=float)
        px_native = (
            native_panel[sym].dropna()
            if native_panel is not None and sym in native_panel.columns
            else pd.Series(dtype=float)
        )
        if px.empty:
            close_krw = np.nan
        else:
            close_krw = float(px.iloc[-1])

        low_s = _ohlc_field(ohlc, sym, "Low")
        close_s = _ohlc_field(ohlc, sym, "Close")
        px_decision = _decision_close_series(ohlc, native_panel, sym)
        if px_decision.empty:
            ema20 = ema50 = ema200 = med3 = np.nan
        else:
            ema20 = float(ema(px_decision, 20).iloc[-1]) if len(px_decision) else np.nan
            ema50 = float(ema(px_decision, 50).iloc[-1]) if len(px_decision) else np.nan
            ema200 = float(ema(px_decision, 200).iloc[-1]) if len(px_decision) else np.nan
            med3_s = rolling_close_median(px_decision, 3)
            med3 = float(med3_s.iloc[-1]) if len(med3_s) and pd.notna(med3_s.iloc[-1]) else np.nan

        fx = float(fx_to_krw.get(sym, 1.0))
        low = float(low_s.dropna().iloc[-1]) if not low_s.dropna().empty else np.nan
        close_native = (
            float(close_s.dropna().iloc[-1]) if not close_s.dropna().empty else np.nan
        )
        # Missing OHLC Close stays NaN. Do not substitute KRW Close: hard stop
        # and Group 1 must skip rather than mix native avg/EMA with KRW Close.
        r1_src = close_s.dropna().astype(float) if not close_s.dropna().empty else px_native
        if len(r1_src) > 21:
            r1m = float(r1_src.iloc[-1] / r1_src.iloc[-22] - 1.0)
        else:
            r1m = np.nan

        mkt = classify_market(sym)
        rows.append(
            {
                "Symbol": sym,
                "Market": mkt,
                "FMS": float(mom.loc[sym, "FMS"]) if "FMS" in mom.columns else np.nan,
                "Tradeable": bool(mom.loc[sym, "Tradeable"])
                if "Tradeable" in mom.columns
                else True,
                "Filter_Status": str(mom.loc[sym, "Filter_Status"])
                if "Filter_Status" in mom.columns
                else "",
                "Close": close_native,
                "Low": low,
                "EMA20": ema20,
                "EMA50": ema50,
                "EMA200": ema200,
                "MED3": med3,
                "R_1M": r1m,
                "FX_to_KRW": fx,
                "Close_KRW": close_krw if np.isfinite(close_krw) else close_native * fx,
                "AsOf_Date": asof_by_symbol.get(sym),
                "Bar_Date": _symbol_bar_date(ohlc, native_panel, sym),
            }
        )
    return pd.DataFrame(rows).set_index("Symbol", drop=False)


def _sanitize_price_columns(prices: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """Drop non-finite / non-positive sparse columns before FMS (core stays untouched)."""
    if prices is None or prices.empty:
        return pd.DataFrame(), []
    px = prices.replace([np.inf, -np.inf], np.nan)
    keep: List[str] = []
    dropped: List[str] = []
    for col in px.columns:
        vals = pd.to_numeric(px[col], errors="coerce").to_numpy(dtype=float)
        finite = vals[np.isfinite(vals)]
        positive = finite[finite > 0]
        if len(positive) < 21:
            dropped.append(str(col))
            continue
        keep.append(col)
    if not keep:
        return px.iloc[:, 0:0].copy(), dropped
    out = px[keep].copy()
    for col in keep:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    return out, dropped


def _score_panel_resilient(
    score_fn,
    prices: pd.DataFrame,
    *,
    ohlc_data: Optional[pd.DataFrame],
    symbols: Sequence[str],
    reference_prices_krw=None,
    chunk_size: int = 32,
) -> Tuple[pd.DataFrame, List[str]]:
    """Score a price panel; isolate symbols that raise LinAlgError inside core polyfit.

    Scores in fixed chunks first (avoids one toxic column aborting a full-panel
    pass). Within a failing chunk, binary-splits down to single-symbol calls.
    """
    cols = [s for s in symbols if s in prices.columns]
    skipped: List[str] = []
    if not cols:
        return pd.DataFrame(), skipped
    size = max(1, int(chunk_size))

    def _call(subset: Sequence[str]) -> pd.DataFrame:
        return score_fn(
            prices[list(subset)],
            reference_prices_krw=reference_prices_krw,
            ohlc_data=ohlc_data,
            symbols=list(subset),
        )

    def _walk(subset: Sequence[str]) -> List[pd.DataFrame]:
        if not subset:
            return []
        try:
            return [_call(subset)]
        except np.linalg.LinAlgError:
            if len(subset) == 1:
                skipped.append(str(subset[0]))
                return []
            mid = len(subset) // 2
            return _walk(subset[:mid]) + _walk(subset[mid:])
        except Exception as exc:
            # Guard unexpected numeric failures the same way (do not hide logic bugs
            # outside linear algebra by re-raising non-numeric TypeErrors).
            if isinstance(exc, (ValueError, FloatingPointError, ArithmeticError)):
                if len(subset) == 1:
                    skipped.append(str(subset[0]))
                    return []
                mid = len(subset) // 2
                return _walk(subset[:mid]) + _walk(subset[mid:])
            raise

    frames: List[pd.DataFrame] = []
    for i in range(0, len(cols), size):
        frames.extend(_walk(cols[i : i + size]))
    if not frames:
        return pd.DataFrame(), skipped
    return pd.concat(frames, axis=0), skipped


def _score_asof(
    prices_krw: pd.DataFrame,
    ohlc: Optional[pd.DataFrame],
    symbols: Sequence[str],
    asof: pd.Timestamp,
) -> pd.DataFrame:
    """FMS snapshot using only bars on/before ``asof``."""
    asof = pd.Timestamp(asof).normalize()
    px = prices_krw.loc[prices_krw.index <= asof].copy()
    oh = None
    if ohlc is not None and not ohlc.empty:
        oh = ohlc.loc[ohlc.index <= asof].copy()
    cols = [s for s in symbols if s in px.columns]
    if not cols:
        return pd.DataFrame()
    px, _dropped = _sanitize_price_columns(px[cols])
    cols = [s for s in cols if s in px.columns]
    if not cols:
        return pd.DataFrame()
    mom, _skipped = _score_panel_resilient(
        compute_fms_snapshot,
        px,
        ohlc_data=oh,
        symbols=cols,
        reference_prices_krw=None,
    )
    return mom


def upsert_breadth_history(
    history: pd.DataFrame,
    *,
    prices_krw: pd.DataFrame,
    ohlc: Optional[pd.DataFrame],
    symbols: Sequence[str],
    asof: pd.Timestamp,
    rules: ChampionRules,
    cold_start_days: int = 65,
    persist_path: Optional[Path] = None,
) -> Tuple[pd.DataFrame, int, Any]:
    """Backfill missing panel trade dates then evaluate breadth trend.

    Only dates with ≥1 finite non-HK price are recorded (no holiday empty rows).
    When ``persist_path`` is set, the CSV is rewritten after each filled day so a
    killed batch can resume without re-scoring completed dates.
    """
    rules = rules or ChampionRules()
    asof = pd.Timestamp(asof).normalize()
    trade_dates = panel_valid_trade_dates(prices_krw, symbols)
    trade_dates = trade_dates[trade_dates <= asof]

    if history is None or history.empty:
        hist = pd.DataFrame(columns=["date", "breadth_ratio", "breadth_count"])
    else:
        hist = history.copy()
        hist["date"] = pd.to_datetime(hist["date"]).dt.normalize()

    if len(hist) < 60:
        targets = trade_dates[-cold_start_days:]
    else:
        last = pd.Timestamp(hist["date"].max()).normalize()
        targets = trade_dates[trade_dates > last]
        # Always refresh asof if it is a valid trade date
        if asof in trade_dates and asof not in targets:
            targets = targets.union(pd.DatetimeIndex([asof])).sort_values()

    # Resume-friendly: never re-score dates already stored (except refresh asof).
    if len(hist):
        have = set(pd.to_datetime(hist["date"]).dt.normalize().tolist())
        refresh_asof = asof in trade_dates
        keep = []
        for d in targets:
            dn = pd.Timestamp(d).normalize()
            if dn in have and not (refresh_asof and dn == asof):
                continue
            keep.append(dn)
        targets = pd.DatetimeIndex(keep).sort_values()

    filled = 0
    target_list = list(targets)
    total_targets = len(target_list)
    for i, d in enumerate(target_list, start=1):
        print(
            f"[batch] breadth backfill {i}/{total_targets} asof={pd.Timestamp(d).date()}",
            flush=True,
        )
        snap = _score_asof(prices_krw, ohlc, symbols, d)
        if snap.empty or "FMS" not in snap.columns:
            # No scorable names — skip writing a holiday/zero row. Today's
            # empty score is fail-closed after the loop (BRAKE_ZERO).
            continue
        b = compute_breadth_snapshot(snap, rules)
        row = {
            "date": pd.Timestamp(d).normalize(),
            "breadth_ratio": b.breadth_ratio,
            "breadth_count": b.breadth_count,
        }
        mask = hist["date"] == row["date"] if len(hist) else pd.Series([], dtype=bool)
        if len(hist) and mask.any():
            hist.loc[mask, "breadth_ratio"] = row["breadth_ratio"]
            hist.loc[mask, "breadth_count"] = row["breadth_count"]
        else:
            add = pd.DataFrame([row])
            if hist.empty:
                hist = add
            else:
                hist = pd.concat([hist, add], ignore_index=True)
        filled += 1
        if persist_path is not None:
            _ensure_dir(persist_path.parent)
            hist.sort_values("date").drop_duplicates("date", keep="last").to_csv(
                persist_path, index=False
            )

    if len(hist):
        hist = hist.sort_values("date").drop_duplicates("date", keep="last")
        ma_long_n = max(1, int(rules.breadth_ma_long))
        if len(hist) > ma_long_n + 5:
            # keep a little headroom beyond MA60 for audits
            hist = hist.iloc[-(ma_long_n + 5) :].reset_index(drop=True)
        else:
            hist = hist.reset_index(drop=True)

    if prices_krw is None or prices_krw.empty or not list(symbols):
        result = empty_today_breadth_brake(len(hist))
        return hist, filled, result
    today_snap = _score_asof(prices_krw, ohlc, symbols, asof)
    if today_snap.empty or "FMS" not in today_snap.columns:
        result = empty_today_breadth_brake(len(hist))
        return hist, filled, result

    result = evaluate_breadth_trend(hist, rules)
    return hist, filled, result


def _fx_map_for_symbols(
    symbols: Sequence[str],
    usdkrw: Optional[pd.Series],
) -> Dict[str, float]:
    rate = 1.0
    if usdkrw is not None and not usdkrw.dropna().empty:
        rate = float(usdkrw.dropna().iloc[-1])
    out: Dict[str, float] = {}
    for s in symbols:
        m = classify_market(s)
        out[s] = rate if m == "US" else 1.0
    return out


def _voo_krw_series(
    prices: pd.DataFrame,
    usdkrw: Optional[pd.Series] = None,
) -> Optional[pd.Series]:
    """Return the US index series from the KRW panel (FX already applied once).

    ``prices`` is the batch KRW panel: US columns were multiplied by USD/KRW
    once. Multiplying by FX again would square the rate. ``usdkrw`` is ignored
    and kept only for call-site compatibility.
    """
    del usdkrw
    if GATE_US not in prices.columns:
        return None
    return prices[GATE_US].astype(float)


def run_daily_batch(
    *,
    skip_universe_update: bool = True,
    state_dir: Path | str = STATE_DIR_DEFAULT,
    market_data=None,
    now_kst: Optional[datetime] = None,
    symbols_override: Optional[Sequence[str]] = None,
    period: str = "1y",
    rules: Optional[ChampionRules] = None,
) -> Dict[str, Any]:
    """Execute one daily batch. Returns meta dict (also written to disk)."""
    t0 = time.time()
    rules = rules or ChampionRules()
    state_dir = Path(state_dir)
    snap_dir = _ensure_dir(state_dir / SNAPSHOT_DIR_NAME)
    breadth_path = state_dir / BREADTH_CSV_NAME
    portfolio_path = state_dir / PORTFOLIO_STATE_NAME

    if market_data is None:
        from adapters.price_cache import make_caching_yfinance_adapter

        market_data = make_caching_yfinance_adapter()

    if symbols_override is not None:
        universe = exclude_hk_symbols(list(dict.fromkeys(symbols_override)))
        uni_msg = f"override {len(universe)}"
    else:
        universe, uni_msg = load_us_kr_universe(skip_universe_update=skip_universe_update)

    held = load_held_tickers(portfolio_path)
    gate_syms = [GATE_US, GATE_KR]
    targets = list(dict.fromkeys(universe + held + gate_syms))
    targets = exclude_hk_symbols(targets)

    prices_raw, _miss_px = market_data.get_prices(targets, period, "1d")
    ohlc_raw, _miss_oh = market_data.get_ohlc(targets, period, "1d")
    try:
        usdkrw, _, _, _ = market_data.get_fx(period, "1d")
    except Exception:
        usdkrw = pd.Series(dtype=float)

    # Convert US prices to KRW when FX available (simple last-rate path for gates;
    # full multi-day FX align uses ffill). prices_raw / prices_native are Adj
    # Close (FMS). Decision MED3/EMA20/EMA50 come from OHLC raw Close inside
    # build_snapshot_frame so they stay on the same series as snapshot Close/Low.
    prices_native = prices_raw.copy() if prices_raw is not None else pd.DataFrame()
    prices = prices_native.copy()
    if not prices.empty:
        prices.index = pd.DatetimeIndex(pd.to_datetime(prices.index)).normalize()
        prices = prices.sort_index()
        prices_native = prices.copy()
        if usdkrw is not None and not usdkrw.dropna().empty:
            fx = usdkrw.copy()
            fx.index = pd.DatetimeIndex(pd.to_datetime(fx.index)).normalize()
            fx = fx.reindex(prices.index).ffill()
            for col in prices.columns:
                if classify_market(str(col)) == "US":
                    prices[col] = prices[col].astype(float) * fx

    ohlc = ohlc_raw
    if ohlc is not None and not ohlc.empty:
        ohlc = ohlc.copy()
        ohlc.index = pd.DatetimeIndex(pd.to_datetime(ohlc.index)).normalize()
        ohlc = ohlc.sort_index()

    bar_meta = truncate_incomplete_bars(prices, now_kst=now_kst)
    prices = bar_meta.frame
    if not prices_native.empty:
        native_meta = truncate_incomplete_bars(prices_native, now_kst=now_kst)
        prices_native = native_meta.frame
        prices_native = prices_native.reindex(prices.index)
    if ohlc is not None and not ohlc.empty:
        oh_meta = truncate_incomplete_bars(ohlc, now_kst=now_kst)
        ohlc = oh_meta.frame
        truncated_bars = bar_meta.truncated_bars + oh_meta.truncated_bars
    else:
        truncated_bars = bar_meta.truncated_bars

    kr_asof = bar_meta.kr_asof_date or last_completed_session_date("KR", now_kst)
    us_asof = bar_meta.us_asof_date or last_completed_session_date("US", now_kst)
    # Snapshot asof key: max of market asofs that exist in panel
    asof_ts = pd.Timestamp(max(kr_asof, us_asof))

    score_symbols = [s for s in targets if s in prices.columns and s not in (GATE_FX,)]
    # Keep gate tickers out of FMS if desired but VOO/102110 may still score
    score_cols = [c for c in score_symbols if c in prices.columns]
    score_px, dropped_sparse = _sanitize_price_columns(
        prices[score_cols] if score_cols else prices.iloc[:, 0:0]
    )
    if dropped_sparse:
        print(
            f"[batch] skipped {len(dropped_sparse)} sparse/non-positive symbols "
            f"before FMS (e.g. {dropped_sparse[:5]})",
            flush=True,
        )
    score_ok = [c for c in score_cols if c in score_px.columns]
    print(f"[batch] scoring FMS for {len(score_ok)} symbols (chunked)…", flush=True)
    mom, skipped_linalg = _score_panel_resilient(
        momentum_now_and_delta,
        score_px,
        ohlc_data=ohlc,
        symbols=score_ok,
        reference_prices_krw=None,
    )
    if skipped_linalg:
        print(
            f"[batch] skipped {len(skipped_linalg)} symbols after LinAlg/numeric "
            f"FMS failure (e.g. {skipped_linalg[:5]})"
        )
    if mom is None or mom.empty:
        raise RuntimeError(
            "FMS scoring produced an empty panel after sanitization/LinAlg isolation; "
            "check price cache coverage."
        )

    asof_by_symbol = {
        s: (kr_asof if classify_market(s) == "KR" else us_asof) for s in mom.index.astype(str)
    }
    fx_map = _fx_map_for_symbols(mom.index.astype(str), usdkrw)
    snap = build_snapshot_frame(
        mom=mom,
        prices_krw=prices,
        ohlc=ohlc,
        fx_to_krw=fx_map,
        asof_by_symbol=asof_by_symbol,
        prices_native=prices_native,
    )

    # Breadth uses non-HK scored names
    if breadth_path.exists():
        hist = pd.read_csv(breadth_path, parse_dates=["date"])
    else:
        hist = pd.DataFrame(columns=["date", "breadth_ratio", "breadth_count"])

    breadth_symbols = [s for s in snap["Symbol"].astype(str).tolist() if not s.endswith(".HK")]
    hist, filled, breadth_res = upsert_breadth_history(
        hist,
        prices_krw=prices,
        ohlc=ohlc,
        symbols=breadth_symbols,
        asof=asof_ts,
        rules=rules,
        persist_path=breadth_path,
    )
    _ensure_dir(state_dir)
    hist.to_csv(breadth_path, index=False)

    voo_krw = _voo_krw_series(prices, usdkrw)
    kr_idx = prices[GATE_KR] if GATE_KR in prices.columns else None
    us_gate = evaluate_index_gate(
        voo_krw, rules.index_gate_smas, asof=pd.Timestamp(us_asof)
    )
    kr_gate = evaluate_index_gate(
        kr_idx, rules.index_gate_smas, asof=pd.Timestamp(kr_asof)
    )
    us_eff = effective_market_gate(breadth_res.state, us_gate.state)
    kr_eff = effective_market_gate(breadth_res.state, kr_gate.state)

    day_key = asof_ts.strftime("%Y-%m-%d")
    parquet_path = snap_dir / f"{day_key}.parquet"
    regime_path = snap_dir / f"{day_key}_regime.json"
    snap.to_parquet(parquet_path)

    regime_payload = {
        "asof": day_key,
        "breadth": {
            "ratio": breadth_res.breadth_ratio,
            "count": breadth_res.breadth_count,
            "ma_short": breadth_res.ma_short,
            "ma_long": breadth_res.ma_long,
            "cooling": breadth_res.cooling,
            "below_floor": breadth_res.below_floor,
            "state": breadth_res.state.name,
            "history_len": breadth_res.history_len,
            "rows_upserted": filled,
        },
        "index_gate": {
            "US": {
                "state": us_gate.state.name,
                "warning": us_gate.warning,
                "close": us_gate.close,
                "sma_short": us_gate.sma_short,
                "sma_long": us_gate.sma_long,
                "ticker": GATE_US,
            },
            "KR": {
                "state": kr_gate.state.name,
                "warning": kr_gate.warning,
                "close": kr_gate.close,
                "sma_short": kr_gate.sma_short,
                "sma_long": kr_gate.sma_long,
                "ticker": GATE_KR,
            },
        },
        "effective_gate": {"US": us_eff.name, "KR": kr_eff.name},
    }
    regime_path.write_text(
        json.dumps(regime_payload, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )

    elapsed = time.time() - t0
    meta = {
        "snapshot_date": day_key,
        "parquet": str(parquet_path).replace("\\", "/"),
        "regime_json": str(regime_path).replace("\\", "/"),
        "kr_asof_date": str(kr_asof),
        "us_asof_date": str(us_asof),
        "truncated_bars": int(truncated_bars),
        "universe_msg": uni_msg,
        "n_symbols": int(len(snap)),
        "breadth_rows_upserted": int(filled),
        "held_union": held,
        "run_at_kst": (now_kst or datetime.now(tz=KST)).isoformat(),
        "elapsed_sec": round(elapsed, 3),
    }
    (state_dir / "latest_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    return meta


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="KRW Momentum daily batch (v6 cockpit)")
    parser.add_argument(
        "--skip-universe-update",
        action="store_true",
        help="Skip Finviz screened_universe.csv refresh",
    )
    parser.add_argument(
        "--state-dir",
        default=str(STATE_DIR_DEFAULT),
        help="Runtime state directory (default: state/)",
    )
    args = parser.parse_args(argv)

    print("[DailyBatch] starting…")
    meta = run_daily_batch(
        skip_universe_update=args.skip_universe_update,
        state_dir=Path(args.state_dir),
    )
    print(
        f"[DailyBatch] done asof={meta.get('snapshot_date')} "
        f"symbols={meta.get('n_symbols')} "
        f"breadth_upserts={meta.get('breadth_rows_upserted')} "
        f"elapsed={meta.get('elapsed_sec')}s"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
