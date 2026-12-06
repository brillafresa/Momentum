"""
Offline leveraged / inverse exclusion report — Validation Harness (manual scenario).

Purpose
-------
Run the production exclusion policy (``core.universe_policy`` + the
``policy_data/`` snapshots loaded by ``universe_utils``) over universe CSVs and
print which rows would be dropped. Use it after refreshing the KRX snapshot,
regenerating Korean ETF universes, or editing a universe CSV by hand.
Checked-in universes are expected to report 0 exclusions.

Usage (from repo root)
----------------------
    python -m harness.report_universe_leveraged_inverse
    python -m harness.report_universe_leveraged_inverse --csv some_universe.csv
    python -m harness.report_universe_leveraged_inverse --demo   # built-in edge cases

Related automated asserts: ``tests/contract/test_universe_csv_no_leveraged_inverse.py``,
``tests/unit/test_leveraged_inverse_policy.py``.
No network access. Do not import this module from ``app.py`` or ``run_scan_batch.py``.
"""

from __future__ import annotations

import argparse
import os
from typing import List

import pandas as pd

import universe_utils

DEFAULT_CSVS = (
    "screened_universe.csv",
    "korean_universe.csv",
    "korean_etf_univers.csv",
    "hongkong_universe.csv",
)

DEMO_ROWS = pd.DataFrame(
    {
        "Symbol": [
            "TQQQ", "TVIX", "SHOP", "0112X0.KS", "114800.KS", "360140.KS",
            "304660.KS", "7226.HK", "0016.HK", "PG",
        ],
        "Name": [
            "ProShares UltraPro QQQ", "VelocityShares Daily 2x VIX ST ETN", "Shopify Inc.",
            "마이티 200TR", "KODEX 인버스", "KODEX 200롱코스닥150숏선물",
            "KODEX 미국채울트라30년선물(H)", "CSOP Hang Seng Index Daily (2x) Leveraged",
            "Sun Hung Kai Properties", "Procter & Gamble Company",
        ],
    }
)


def report_frame(label: str, df: pd.DataFrame) -> List[str]:
    """Print and return the symbols the policy would exclude from ``df``."""
    name_col = "Name" if "Name" in df.columns else None
    kept, excluded = universe_utils._exclude_leveraged_inverse(
        df, symbol_col="Symbol", name_col=name_col
    )
    print(f"{label}: rows={len(df)} kept={len(kept)} excluded={len(excluded)}")
    if excluded:
        names = dict(zip(df["Symbol"], df[name_col])) if name_col else {}
        for sym in excluded:
            print(f"    - {sym}  {names.get(sym, '')}")
    return excluded


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--csv", action="append", help="universe CSV path (repeatable)")
    parser.add_argument("--demo", action="store_true", help="run built-in edge cases")
    args = parser.parse_args()

    labels = universe_utils.load_krx_tracking_labels()
    denylist = universe_utils.load_us_leveraged_inverse_denylist()
    print(f"policy_data: KRX labels={len(labels)} US snapshot tickers={len(denylist)}")

    if args.demo:
        report_frame("demo", DEMO_ROWS)
        return 0

    total = 0
    for path in args.csv or DEFAULT_CSVS:
        if not os.path.exists(path):
            print(f"{path}: missing (skipped)")
            continue
        total += len(report_frame(path, pd.read_csv(path, dtype=str)))
    return 1 if total else 0


if __name__ == "__main__":
    raise SystemExit(main())
