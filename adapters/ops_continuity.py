"""Bidirectional ops-data continuity pack / unpack (NOT for public GitHub).

Manifest rules (register new ops paths here when features add runtime state):

INCLUDE
  A) Gitignored runtime ledger (required for ops continuity)
     - state/portfolio_state.json          (positions / trailing locks)
     - state/sessions/*.json               (day checklist / plan / verify)
     - state/ops_performance/*.jsonl       (append-only ops performance ledger)
     - state/breadth_history.csv           (regime breadth series)
     - state/latest_meta.json              (last successful batch stamp)
     - state/daily_snapshots/*             (FMS parquet + regime JSON)
     - state/settings.json                 (cockpit overrides, if present)
     - symbol_names_cache.json             (overseas display names)
     - universe_last_updated.txt           (universe refresh stamp, if present)
  B) Deployed / git-tracked files that ops overwrites during normal use
     - watchlist_free.csv / watchlist_irp.csv
     - screened_universe.csv
     - korean_universe.csv / hongkong_universe.csv / korean_etf_univers.csv
       (only when present; ops or rebuild scripts may refresh them)

EXCLUDE (never pack or unpack)
  - state/uploads/**   (raw HTS CSVs — PII)
  - audit/**           (input archives / traces with account dumps)
  - cache/**           (price parquet cache — regenerable)
  - venv/, .env, secrets, ops_handoff*.zip itself as source

When adding a feature that creates durable local state, append the relative
path to CONTINUITY_MANIFEST or CONTINUITY_GLOBS (and a unit assertion in
test_pack_ops_continuity). Ops performance / session-like append-only series
belong under state/ (continuity) — not audit/ (handoff-excluded).
"""

from __future__ import annotations

import io
import zipfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable, List, Optional, Tuple
from zoneinfo import ZoneInfo

# ---- Manifest registry (extend when new ops state appears) ----

# Relative to repo ROOT. Optional files are skipped when missing.
CONTINUITY_MANIFEST: Tuple[str, ...] = (
    # A) gitignored runtime
    "state/portfolio_state.json",
    "state/breadth_history.csv",
    "state/latest_meta.json",
    "state/settings.json",
    "symbol_names_cache.json",
    "universe_last_updated.txt",
    # B) deployed but ops-mutated
    "watchlist_free.csv",
    "watchlist_irp.csv",
    "screened_universe.csv",
    "korean_universe.csv",
    "hongkong_universe.csv",
    "korean_etf_univers.csv",
)

CONTINUITY_GLOBS: Tuple[str, ...] = (
    "state/sessions/*.json",
    "state/daily_snapshots/*",
    "state/ops_performance/*.jsonl",
)

CRITICAL_RELATIVE = "state/portfolio_state.json"

REFUSE_NAME_PARTS = (
    "/uploads/",
    "/audit/",
    "/cache/",
    "/venv/",
    "/.env",
)

ALLOWED_ROOT_FILES = frozenset(
    p for p in CONTINUITY_MANIFEST if not p.startswith("state/")
)


@dataclass(frozen=True)
class PackResult:
    path: Optional[Path]
    files: Tuple[str, ...]
    size_bytes: int
    blob: Optional[bytes] = None


@dataclass(frozen=True)
class UnpackResult:
    files: Tuple[str, ...]
    root: Path


def _kst_stamp() -> str:
    try:
        return datetime.now(tz=ZoneInfo("Asia/Seoul")).strftime("%Y-%m-%d")
    except Exception:
        return datetime.now().strftime("%Y-%m-%d")


def iter_include_paths(root: Path) -> List[Path]:
    """Resolve continuity files under ``root`` (missing optional paths skipped)."""
    root = root.resolve()
    out: List[Path] = []
    for rel in CONTINUITY_MANIFEST:
        p = root / rel
        if p.is_file():
            out.append(p)
    for pattern in CONTINUITY_GLOBS:
        out.extend(sorted((root).glob(pattern)))
    refuse_segments = frozenset({"uploads", "audit", "cache", "venv"})
    filtered: List[Path] = []
    for p in out:
        if not p.is_file():
            continue
        rel = p.relative_to(root).as_posix()
        parts = set(rel.split("/"))
        if parts & refuse_segments:
            continue
        filtered.append(p)
    # de-dupe preserving order
    seen = set()
    unique: List[Path] = []
    for p in filtered:
        key = p.resolve()
        if key in seen:
            continue
        seen.add(key)
        unique.append(p)
    return unique


def list_include_relative(root: Path) -> List[str]:
    return [p.relative_to(root.resolve()).as_posix() for p in iter_include_paths(root)]


def pack_continuity(
    root: Path,
    *,
    dest: Optional[Path] = None,
    to_bytes: bool = False,
) -> PackResult:
    """Pack continuity files. Set ``to_bytes=True`` for UI download (no disk zip required)."""
    root = root.resolve()
    paths = iter_include_paths(root)
    if not paths:
        raise ValueError(
            "nothing to pack (need portfolio_state / sessions / snapshots under state/)"
        )
    critical = root / CRITICAL_RELATIVE
    if not critical.is_file():
        raise ValueError(
            f"REFUSE: {CRITICAL_RELATIVE} missing — ops cannot continue without the ledger"
        )

    buf = io.BytesIO()
    names: List[str] = []
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in paths:
            arc = p.relative_to(root).as_posix()
            zf.write(p, arcname=arc)
            names.append(arc)
    data = buf.getvalue()

    out_path: Optional[Path] = None
    if not to_bytes:
        out_path = dest or (root / f"ops_handoff_{_kst_stamp()}.zip")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if out_path.exists():
            out_path.unlink()
        out_path.write_bytes(data)

    return PackResult(
        path=out_path,
        files=tuple(names),
        size_bytes=len(data),
        blob=data,
    )


def _safe_members(names: Iterable[str]) -> List[str]:
    ok: List[str] = []
    for name in names:
        norm = name.replace("\\", "/").lstrip("./")
        if not norm or norm.endswith("/"):
            continue
        if norm.startswith("/") or ".." in norm.split("/"):
            raise ValueError(f"unsafe path in zip: {name}")
        lower = f"/{norm.lower()}/"
        for bad in REFUSE_NAME_PARTS:
            if bad.lower() in lower:
                raise ValueError(f"refused path (uploads/audit/cache/secrets): {name}")
        if norm.startswith("state/"):
            if "/uploads/" in f"/{norm}/":
                raise ValueError(f"refused uploads path: {name}")
            ok.append(norm)
            continue
        if norm in ALLOWED_ROOT_FILES:
            ok.append(norm)
            continue
        raise ValueError(
            f"path not in continuity allowlist: {name} "
            f"(register in adapters.ops_continuity.CONTINUITY_MANIFEST if intentional)"
        )
    return ok


def unpack_continuity(root: Path, zip_path: Path) -> UnpackResult:
    """Unpack a handoff zip into ``root`` (overwrites listed files)."""
    root = root.resolve()
    zip_path = Path(zip_path)
    if not zip_path.is_file():
        raise ValueError(f"not found: {zip_path}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        members = _safe_members(zf.namelist())
        for name in members:
            target = root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(name) as src, open(target, "wb") as dst:
                dst.write(src.read())
    return UnpackResult(files=tuple(members), root=root)


def unpack_continuity_bytes(root: Path, data: bytes) -> UnpackResult:
    """Unpack from in-memory zip bytes (Streamlit upload)."""
    root = root.resolve()
    buf = io.BytesIO(data)
    with zipfile.ZipFile(buf, "r") as zf:
        members = _safe_members(zf.namelist())
        for name in members:
            target = root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(name) as src, open(target, "wb") as dst:
                dst.write(src.read())
    return UnpackResult(files=tuple(members), root=root)
