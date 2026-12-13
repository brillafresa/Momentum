# -*- coding: utf-8 -*-
"""Regenerate Korean ETF rows in ``korean_universe.csv`` from a KRX ETF export.

Purpose
-------
Rebuild, from the KRX ``[13104] ETF 전종목 기본정보`` table:

- ``korean_universe.csv`` (FREE): the existing KOSPI200/KOSDAQ150 stock rows
  are preserved; the ETF part becomes ``기초시장 국내`` & tracking ``일반``
  (long/short pair ETFs removed).

IRP ``korean_etf_univers.csv`` is no longer produced (v6 Phase 3-1).

Safety
------
- The preserved stock row count must equal ``--expect-stock-rows`` (default 350
  = KOSPI200 + KOSDAQ150) or the script aborts without writing.
- ``--dry-run`` prints the diff report only.

Usage (from repo root)
----------------------
    python scripts/build_korean_etf_universes_from_krx.py --input <KRX_CSV> --dry-run
    python scripts/build_korean_etf_universes_from_krx.py --input <KRX_CSV>

Not imported by ``app.py`` or batch entrypoints — manual maintenance only.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.krx_universe import (  # noqa: E402
    diff_universes,
    normalize_krx_etf_frame,
    rebuild_korean_universe,
    split_korean_universe_rows,
)
from scripts.build_krx_etf_tracking_multiple import infer_as_of, read_krx_csv  # noqa: E402

KOREAN_UNIVERSE = REPO_ROOT / "korean_universe.csv"
DEFAULT_EXPECT_STOCK_ROWS = 350


def _write_universe(df: pd.DataFrame, path: Path) -> None:
    df.to_csv(path, index=False, encoding="utf-8-sig", lineterminator="\n")


def _print_report(title: str, report: dict) -> None:
    print(f"\n=== {title} ===")
    print(
        f"rows: {report['old_rows']} -> {report['new_rows']}  "
        f"(+{len(report['added'])} / -{len(report['removed'])} / "
        f"renamed {len(report['renamed'])})"
    )
    if report.get("stock_rows") is not None:
        print(f"stock rows preserved: {report['stock_rows']}  total rows: {report['total_rows']}")
    if report["removed"]:
        print(
            "removed:",
            ", ".join(report["removed"][:60]),
            "..." if len(report["removed"]) > 60 else "",
        )
    if report["added"]:
        print("added (first 40):", ", ".join(report["added"][:40]))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--input", required=True, type=Path, help="KRX [13104] CSV")
    parser.add_argument("--as-of", default=None)
    parser.add_argument("--expect-stock-rows", type=int, default=DEFAULT_EXPECT_STOCK_ROWS)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    snapshot = normalize_krx_etf_frame(
        read_krx_csv(args.input), args.as_of or infer_as_of(args.input)
    )

    old_kr = pd.read_csv(KOREAN_UNIVERSE, dtype=str, encoding="utf-8-sig")
    _stocks, old_etfs = split_korean_universe_rows(
        old_kr[["Symbol", "Name"]], set(snapshot["Symbol"].astype(str))
    )

    new_kr, kr_report = rebuild_korean_universe(
        snapshot,
        old_kr[["Symbol", "Name"]],
        old_etfs["Symbol"].tolist(),
        expected_stock_rows=args.expect_stock_rows,
    )
    kr_full_report = diff_universes(old_kr[["Symbol", "Name"]], new_kr)
    kr_full_report["stock_rows"] = kr_report["stock_rows"]
    kr_full_report["total_rows"] = kr_report["total_rows"]

    _print_report("korean_universe.csv (FREE)", kr_full_report)

    if args.dry_run:
        print("\n[dry-run] no files written")
        return 0

    _write_universe(new_kr, KOREAN_UNIVERSE)
    print(f"\nwrote {KOREAN_UNIVERSE.name} ({len(new_kr)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
