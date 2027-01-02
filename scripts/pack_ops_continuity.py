#!/usr/bin/env python3
"""CLI for ops continuity pack/unpack — thin wrapper around adapters.ops_continuity.

  python scripts/pack_ops_continuity.py pack
  python scripts/pack_ops_continuity.py unpack ops_handoff_YYYY-MM-DD.zip

See adapters/ops_continuity.py for the continuity manifest (register new ops paths there).
Never commit the resulting zip. Pack audit/inputs and audit/traces for same-day
reconcile reproduction; never pack state/uploads or cache.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from adapters.ops_continuity import (  # noqa: E402
    CONTINUITY_MANIFEST,
    pack_continuity,
    unpack_continuity,
)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="Pack/unpack Momentum ops continuity (no HTS uploads/cache)"
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    pp = sub.add_parser("pack", help="Create ops_handoff_YYYY-MM-DD.zip")
    pp.add_argument("-o", "--output", type=Path, default=None)

    up = sub.add_parser("unpack", help="Restore from zip into this checkout")
    up.add_argument("zip", type=Path)
    up.add_argument(
        "--yes",
        action="store_true",
        help="Skip interactive confirm (UI / automation)",
    )

    sub.add_parser("list", help="Print continuity manifest + files present on disk")

    args = p.parse_args(argv)

    if args.cmd == "list":
        print("CONTINUITY_MANIFEST:")
        for rel in CONTINUITY_MANIFEST:
            present = (ROOT / rel).is_file()
            print(f"  {'OK' if present else '--'}  {rel}")
        from adapters.ops_continuity import list_include_relative

        print("resolved:")
        for rel in list_include_relative(ROOT):
            print(f"  + {rel}")
        return 0

    if args.cmd == "pack":
        try:
            result = pack_continuity(ROOT, dest=args.output)
        except ValueError as e:
            print(f"ERROR: {e}", file=sys.stderr)
            return 2
        assert result.path is not None
        print(f"packed {len(result.files)} files -> {result.path} ({result.size_bytes} bytes)")
        for n in result.files:
            print(f"  + {n}")
        print("Copy the zip privately to the other PC; do NOT push to public GitHub.")
        return 0

    if args.cmd == "unpack":
        if not args.yes:
            print(
                "This OVERWRITES local ops state (ledger, sessions, watchlists, "
                "universes, and audit inputs/traces when the ZIP contains them)."
            )
            ans = input("Type YES to continue: ").strip()
            if ans != "YES":
                print("aborted")
                return 1
        try:
            result = unpack_continuity(ROOT, args.zip)
        except ValueError as e:
            print(f"ERROR: {e}", file=sys.stderr)
            return 2
        print(f"unpacked {len(result.files)} files into {result.root}")
        for n in result.files:
            print(f"  <- {n}")
        print(
            "HTS CSVs are not in the ZIP. Re-upload 0621/0655/8570/9380 "
            "(and reservation files if needed) before re-running reconcile."
        )
        if not any(n.startswith("audit/") for n in result.files):
            print(
                "This ZIP has no audit inputs. Restore succeeded, but same-day "
                "re-reconcile may differ from the original snapshot."
            )
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
