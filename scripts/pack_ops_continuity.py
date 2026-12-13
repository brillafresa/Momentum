#!/usr/bin/env python3
"""Pack / unpack private ops continuity files (NOT for public GitHub).

Include (tomorrow's PC needs these to continue):
  state/portfolio_state.json
  state/sessions/*.json
  state/breadth_history.csv
  state/latest_meta.json
  state/daily_snapshots/*
  state/settings.json          (if present)
  symbol_names_cache.json      (overseas display names; repo root)

Exclude (never pack — raw HTS / PII dumps / caches):
  state/uploads/**
  audit/**
  cache/**
  venv/**, .env, secrets

Usage (from repo root):
  venv\\Scripts\\python.exe scripts\\pack_ops_continuity.py pack
  venv\\Scripts\\python.exe scripts\\pack_ops_continuity.py unpack ops_handoff_YYYY-MM-DD.zip
"""

from __future__ import annotations

import argparse
import sys
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Iterable, List
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / "state"

INCLUDE_FILES = (
    "portfolio_state.json",
    "breadth_history.csv",
    "latest_meta.json",
    "settings.json",
)
INCLUDE_GLOBS = (
    "sessions/*.json",
    "daily_snapshots/*",
)
# Repo-root caches that are gitignored but needed for cockpit labels.
ROOT_INCLUDE_FILES = ("symbol_names_cache.json",)

# Refuse if these appear inside a zip being unpacked into the wrong place
REFUSE_NAME_PARTS = (
    "/uploads/",
    "\\uploads\\",
    "/audit/",
    "\\audit\\",
    "/cache/",
    "\\cache\\",
)


def _kst_stamp() -> str:
    try:
        return datetime.now(tz=ZoneInfo("Asia/Seoul")).strftime("%Y-%m-%d")
    except Exception:
        return datetime.now().strftime("%Y-%m-%d")


def _iter_include_paths() -> List[Path]:
    out: List[Path] = []
    for name in INCLUDE_FILES:
        p = STATE / name
        if p.is_file():
            out.append(p)
    for pattern in INCLUDE_GLOBS:
        out.extend(sorted(STATE.glob(pattern)))
    for name in ROOT_INCLUDE_FILES:
        p = ROOT / name
        if p.is_file():
            out.append(p)
    # Drop anything under uploads even if a glob ever matches
    filtered = []
    for p in out:
        if not p.is_file():
            continue
        rel = p.relative_to(ROOT).as_posix()
        if "/uploads/" in f"/{rel}/":
            continue
        filtered.append(p)
    return filtered


def cmd_pack(dest: Path | None) -> Path:
    paths = _iter_include_paths()
    if not paths:
        raise SystemExit(
            "[pack_ops_continuity] nothing to pack under state/ "
            "(need portfolio_state / sessions / snapshots)."
        )
    missing_critical = not (STATE / "portfolio_state.json").is_file()
    if missing_critical:
        raise SystemExit(
            "[pack_ops_continuity] REFUSE: state/portfolio_state.json missing — "
            "tomorrow's ops cannot continue without the ledger."
        )

    out = dest or (ROOT / f"ops_handoff_{_kst_stamp()}.zip")
    if out.exists():
        out.unlink()

    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in paths:
            arc = p.relative_to(ROOT).as_posix()
            zf.write(p, arcname=arc)
            print(f"  + {arc}")

    print(f"[pack_ops_continuity] wrote {out} ({out.stat().st_size} bytes, {len(paths)} files)")
    print(
        "Copy this zip to the ops PC (USB/private channel). "
        "Do NOT commit it to the public GitHub repo."
    )
    return out


def _safe_members(names: Iterable[str]) -> List[str]:
    ok: List[str] = []
    for name in names:
        norm = name.replace("\\", "/")
        if norm.startswith("/") or ".." in norm.split("/"):
            raise SystemExit(f"[unpack] unsafe path in zip: {name}")
        lower = f"/{norm.lower()}/"
        for bad in REFUSE_NAME_PARTS:
            if bad.replace("\\", "/").lower() in lower:
                raise SystemExit(f"[unpack] refused path (uploads/audit/cache): {name}")
        if not (
            norm.startswith("state/")
            or norm in ROOT_INCLUDE_FILES
        ):
            raise SystemExit(
                f"[unpack] only state/* or {ROOT_INCLUDE_FILES} allowed, got: {name}"
            )
        ok.append(name)
    return ok


def cmd_unpack(zip_path: Path) -> None:
    if not zip_path.is_file():
        raise SystemExit(f"[unpack] not found: {zip_path}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        members = _safe_members(zf.namelist())
        for name in members:
            target = ROOT / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(name) as src, open(target, "wb") as dst:
                dst.write(src.read())
            print(f"  → {name}")
    print(f"[pack_ops_continuity] unpacked {len(members)} files into {ROOT}")


def cmd_list() -> None:
    paths = _iter_include_paths()
    print("Would include:")
    for p in paths:
        print(f"  {p.relative_to(ROOT).as_posix()}  ({p.stat().st_size} B)")
    print("Never include: state/uploads/**, audit/**, cache/**, ops_handoff*.zip")


def main(argv: List[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("pack", help="Create ops_handoff_YYYY-MM-DD.zip")
    sp.add_argument("-o", "--output", type=Path, default=None)

    su = sub.add_parser("unpack", help="Restore zip into ./state (ops PC)")
    su.add_argument("zip", type=Path)

    sub.add_parser("list", help="Show files that would be packed")

    args = p.parse_args(argv)
    if args.cmd == "pack":
        cmd_pack(args.output)
    elif args.cmd == "unpack":
        cmd_unpack(args.zip)
    elif args.cmd == "list":
        cmd_list()
    else:
        p.error("unknown command")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
