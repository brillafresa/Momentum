#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Deprecated thin wrapper → ``run_daily_batch``.

Kept for external schedulers that still invoke ``run_scan_batch.py``.
IRP mode is removed (Phase 3-1). Prefer ``python run_daily_batch.py``.
"""

from __future__ import annotations

import argparse
import sys
import warnings


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Deprecated wrapper for run_daily_batch (FREE only)"
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["FREE"],
        default="FREE",
        help="Account mode (FREE only; IRP removed)",
    )
    parser.add_argument(
        "--skip-universe-update",
        action="store_true",
        help="Skip Finviz screened_universe.csv refresh",
    )
    args, unknown = parser.parse_known_args()
    warnings.warn(
        "run_scan_batch.py is deprecated; use run_daily_batch.py",
        DeprecationWarning,
        stacklevel=2,
    )
    from run_daily_batch import main as daily_main

    argv = []
    if args.skip_universe_update:
        argv.append("--skip-universe-update")
    # Forward unknown flags that daily batch understands
    argv.extend(unknown)
    return daily_main(argv)


if __name__ == "__main__":
    sys.exit(main())
