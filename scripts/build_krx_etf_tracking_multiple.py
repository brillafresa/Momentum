# -*- coding: utf-8 -*-
"""Build ``policy_data/krx_etf_tracking_multiple.csv`` from a KRX ETF export.

Purpose
-------
Snapshot the official KRX ``추적배수`` (tracking multiple) for every listed
Korean ETF so the universe policy can exclude leveraged / inverse products by
the exchange's own classification instead of guessing from names.

Input
-----
KRX data system ``[13104] ETF 전종목 기본정보`` CSV (login required since
2026-02; download manually: 기본통계 > 증권상품 > ETF > 전종목 기본정보 > CSV).
The export is cp949-encoded; utf-8 is tried as a fallback.

Output columns (SSOT: ``core.krx_universe.TRACKING_SNAPSHOT_COLUMNS``)
    Symbol,Name,TrackingLabel,MarketScope,AsOf
``TrackingLabel`` keeps the KRX text label (``일반``, ``2X 레버리지``,
``1X 인버스``, ``2X 인버스`` ...). Anything other than ``일반`` is excluded.

Usage (from repo root)
----------------------
    python scripts/build_krx_etf_tracking_multiple.py --input <KRX_CSV>
    python scripts/build_krx_etf_tracking_multiple.py --input <KRX_CSV> --as-of 2026-12-06

Not imported by ``app.py`` or ``run_scan_batch.py`` — manual maintenance only.
"""

from __future__ import annotations

import argparse
import re
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.krx_universe import normalize_krx_etf_frame  # noqa: E402

DEFAULT_OUTPUT = REPO_ROOT / "policy_data" / "krx_etf_tracking_multiple.csv"


def read_krx_csv(path: Path) -> pd.DataFrame:
    """Read a KRX export (cp949 first, then utf-8)."""
    last_err: Exception | None = None
    for enc in ("cp949", "utf-8-sig"):
        try:
            return pd.read_csv(path, encoding=enc, dtype=str)
        except UnicodeDecodeError as exc:
            last_err = exc
    raise ValueError(f"Cannot decode {path}: {last_err}")


def infer_as_of(path: Path) -> str:
    """Infer ``YYYY-MM-DD`` from a ``..._YYYYMMDD.csv`` file name, else today."""
    m = re.search(r"(20\d{2})(\d{2})(\d{2})", path.stem)
    if m:
        return f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
    return datetime.now().strftime("%Y-%m-%d")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--input", required=True, type=Path, help="KRX [13104] CSV")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--as-of", default=None, help="YYYY-MM-DD (default: from file name)")
    args = parser.parse_args()

    raw = read_krx_csv(args.input)
    as_of = args.as_of or infer_as_of(args.input)
    snapshot = normalize_krx_etf_frame(raw, as_of)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    snapshot.to_csv(args.output, index=False, encoding="utf-8-sig", lineterminator="\n")

    print(f"[KRX] rows: {len(snapshot)}  as_of: {as_of}  -> {args.output}")
    print(snapshot["TrackingLabel"].value_counts().to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
