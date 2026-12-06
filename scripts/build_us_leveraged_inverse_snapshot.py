# -*- coding: utf-8 -*-
"""Build ``policy_data/us_leveraged_inverse_etfs.csv`` from Morningstar categories (LIVE).

Purpose
-------
Snapshot US-listed leveraged / inverse ETFs using the Morningstar ``categoryname``
exposed by Yahoo Finance's ETF screener (``yfinance.ETFQuery``) so the universe
policy can complement its curated ticker list.

Categories queried
    Trading--Leveraged Equity, Trading--Inverse Equity,
    Trading - Leveraged/Inverse Equity, Trading - Leveraged/Inverse Commodities

Limitation (verified 2026-12-06 with yfinance 0.2.65)
-----------------------------------------------------
``yfinance`` only ships ``EquityQuery`` and ``FundQuery``. ``FundQuery`` returns
*mutual funds* (``quoteType == MUTUALFUND``) for these categories, not ETFs, so it
is NOT used. Without ``ETFQuery`` this script exits with code 2 and writes nothing;
the policy then relies on ``core.universe_policy.CURATED_US_LEVERAGED_INVERSE``
(the loader treats a missing snapshot as an empty denylist).

Output columns
    Symbol,Name,Category,Source,FetchedAt

Usage (from repo root)
----------------------
    python scripts/build_us_leveraged_inverse_snapshot.py

Not imported by ``app.py`` or ``run_scan_batch.py`` — manual maintenance only.
"""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_PATH = REPO_ROOT / "policy_data" / "us_leveraged_inverse_etfs.csv"
CATEGORIES = (
    "Trading--Leveraged Equity",
    "Trading--Inverse Equity",
    "Trading - Leveraged/Inverse Equity",
    "Trading - Leveraged/Inverse Commodities",
)
PAGE_SIZE = 250
SOURCE = "Morningstar via Yahoo Finance ETF screener"


def fetch_category(yf_module, category: str) -> list[dict]:
    """Page through the ETF screener for one Morningstar category."""
    query = yf_module.ETFQuery("eq", ["categoryname", category])
    rows: list[dict] = []
    offset = 0
    while True:
        res = yf_module.screen(query, offset=offset, size=PAGE_SIZE)
        quotes = res.get("quotes", []) or []
        for q in quotes:
            sym = str(q.get("symbol", "")).strip().upper()
            if not sym or "." in sym or q.get("quoteType") not in (None, "ETF"):
                continue  # US tickers only (no exchange suffix), ETFs only
            rows.append(
                {
                    "Symbol": sym,
                    "Name": q.get("longName") or q.get("shortName") or "",
                    "Category": category,
                }
            )
        offset += PAGE_SIZE
        if not quotes or offset >= int(res.get("total", 0) or 0):
            return rows


def main() -> int:
    import yfinance as yf

    if not hasattr(yf, "ETFQuery"):
        print(
            "ERROR: installed yfinance has no ETFQuery (FundQuery only returns mutual "
            "funds). Upgrade yfinance or keep relying on the curated US list.",
            file=sys.stderr,
        )
        return 2

    rows: list[dict] = []
    for cat in CATEGORIES:
        got = fetch_category(yf, cat)
        print(f"{cat}: {len(got)} ETFs")
        rows += got
    if not rows:
        print("ERROR: no rows fetched; nothing written.", file=sys.stderr)
        return 3

    fetched_at = datetime.now().strftime("%Y-%m-%d")
    out = (
        pd.DataFrame(rows)
        .drop_duplicates("Symbol")
        .assign(Source=SOURCE, FetchedAt=fetched_at)
        .sort_values("Symbol")
        .reset_index(drop=True)
    )
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig", lineterminator="\n")
    print(f"wrote {len(out)} rows -> {OUTPUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
