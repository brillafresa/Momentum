# -*- coding: utf-8 -*-
"""LIVE: audit BackTestMomentum buys for leveraged / inverse ETFs the policy misses.

Purpose
-------
``screened_universe.csv`` carries only ``Symbol`` (no names), so US leveraged /
inverse products are excluded **only** via ``CURATED_US_LEVERAGED_INVERSE``; a
missing curated ticker means it enters the universe. This harness collects every
US ticker actually bought in past backtests, looks up ``quoteType`` /
``longName`` / Morningstar ``category`` via yfinance, and lists ETFs/ETNs that
``is_leveraged_or_inverse_etf(ticker, name, is_fund=True)`` does not block.
Candidates in a ``Trading--*`` category (or with leverage-ish names) are flagged
for human review before being added to the curated list (v5.2.1 found CHAU,
CWEB, SJB this way).

Input (read-only)
-----------------
``<BackTestMomentum>/logs/snapshots/**/snapshot_*.json`` → ``events.new_buys[].ticker``
(suffixes ``.KS`` / ``.KQ`` / ``.HK`` / ``.T`` are skipped).

Run (LIVE network; not for CI)
------------------------------
    python -m harness.audit_backtest_buys_leveraged_inverse
    python -m harness.audit_backtest_buys_leveraged_inverse --snapshots-root E:/path/to/logs/snapshots
    python -m harness.audit_backtest_buys_leveraged_inverse --cache-json audit_lookups.json  # resume / reuse

Yahoo rate-limits aggressive concurrency (8 workers → many 429s on 2026-12-06);
default is 3 workers with retry back-off. Exit 1 when review candidates exist.

Offline asserts for the pure helpers: ``tests/unit/test_audit_backtest_buys.py``.
Do not import this module from ``app.py`` or ``run_scan_batch.py``.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, Iterable, List, Mapping, Optional, Tuple

from core.universe_policy import is_leveraged_or_inverse_etf

NON_US_SUFFIXES = (".KS", ".KQ", ".HK", ".T")
FUND_QUOTE_TYPES = ("ETF", "ETN", "MUTUALFUND")
SUSPECT_NAME_TOKENS = ("bull", "bear", "short", "inverse", "ultra", "leverag", "2x", "3x", "-1x")
DEFAULT_SNAPSHOTS_ROOT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "..",
    "BackTestMomentum",
    "logs",
    "snapshots",
)


def collect_us_buy_tickers(snapshots: Iterable[Mapping]) -> List[str]:
    """Sorted unique US tickers from snapshot dicts' ``events.new_buys``."""
    out = set()
    for snap in snapshots:
        events = (snap or {}).get("events") or {}
        for buy in events.get("new_buys") or []:
            t = str((buy or {}).get("ticker", "")).strip().upper()
            if t and not t.endswith(NON_US_SUFFIXES):
                out.add(t)
    return sorted(out)


def review_candidates(lookups: Mapping[str, Mapping]) -> List[Tuple[str, Dict]]:
    """Fund-like tickers the policy does not block but that look leveraged / inverse.

    A candidate is a fund (``quoteType`` in :data:`FUND_QUOTE_TYPES`) not caught by
    ``is_leveraged_or_inverse_etf(..., is_fund=True)`` whose Morningstar category
    starts with ``Trading`` or whose name contains a leverage-ish token.
    """
    out: List[Tuple[str, Dict]] = []
    for ticker, info in sorted(lookups.items()):
        if (info or {}).get("quoteType") not in FUND_QUOTE_TYPES:
            continue
        name = info.get("longName") or ""
        if is_leveraged_or_inverse_etf(ticker, name, is_fund=True):
            continue
        category = info.get("category") or ""
        lname = name.lower()
        if category.startswith("Trading") or any(tok in lname for tok in SUSPECT_NAME_TOKENS):
            out.append((ticker, dict(info)))
    return out


def _load_snapshots(root: str) -> Iterable[Dict]:
    for path in glob.glob(os.path.join(root, "**", "snapshot_*.json"), recursive=True):
        try:
            with open(path, encoding="utf-8") as fh:
                yield json.load(fh)
        except (OSError, ValueError):
            continue


def _lookup(ticker: str, retries: int = 4) -> Tuple[str, Dict]:
    import yfinance as yf

    err = ""
    for attempt in range(retries):
        try:
            info = yf.Ticker(ticker).info or {}
            return ticker, {
                "quoteType": info.get("quoteType"),
                "longName": info.get("longName") or info.get("shortName"),
                "category": info.get("category"),
            }
        except Exception as exc:  # yfinance raises assorted HTTP / parse errors
            err = f"{type(exc).__name__}: {str(exc)[:60]}"
            time.sleep(3 * (attempt + 1))
    return ticker, {"error": err}


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit backtest buys for missed L&I ETFs (LIVE).")
    parser.add_argument("--snapshots-root", default=DEFAULT_SNAPSHOTS_ROOT)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--cache-json", default=None, help="optional lookup cache (read + write)")
    args = parser.parse_args()

    root = os.path.abspath(args.snapshots_root)
    if not os.path.isdir(root):
        print(f"snapshots root not found: {root}")
        return 2
    tickers = collect_us_buy_tickers(_load_snapshots(root))
    print(f"US tickers bought: {len(tickers)}")

    lookups: Dict[str, Dict] = {}
    if args.cache_json and os.path.exists(args.cache_json):
        with open(args.cache_json, encoding="utf-8") as fh:
            lookups = json.load(fh)
    todo = [t for t in tickers if not (lookups.get(t) or {}).get("quoteType")]
    print(f"lookups needed: {len(todo)} (workers={args.workers})")
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        for ticker, info in ex.map(_lookup, todo):
            lookups[ticker] = info
    if args.cache_json:
        with open(args.cache_json, "w", encoding="utf-8") as fh:
            json.dump(lookups, fh, ensure_ascii=False, indent=1)

    scoped = {t: lookups.get(t, {}) for t in tickers}
    funds = [t for t, i in scoped.items() if i.get("quoteType") in FUND_QUOTE_TYPES]
    unresolved = [t for t, i in scoped.items() if not i.get("quoteType")]
    blocked = [t for t in funds if is_leveraged_or_inverse_etf(t, scoped[t].get("longName") or "", is_fund=True)]
    print(f"funds: {len(funds)}  blocked by policy: {len(blocked)}  unresolved: {len(unresolved)}")
    if unresolved:
        print("unresolved (check manually):", ", ".join(unresolved))

    candidates = review_candidates(scoped)
    if not candidates:
        print("review candidates: none")
        return 0
    print("review candidates (confirm before adding to CURATED_US_LEVERAGED_INVERSE):")
    for ticker, info in candidates:
        print(f"  {ticker:6s} | {info.get('longName')} | {info.get('category')}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
