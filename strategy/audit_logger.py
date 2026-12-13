"""Layer-1 immutable input archive + Layer-2 append-only JSONL traces."""

from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import asdict, is_dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Union

from strategy.models import DecisionResult, ExecutionPlan, HtsParseResult, PortfolioState, VerifyResult

PathLike = Union[str, Path]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _jsonable(obj: Any) -> Any:
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    if is_dataclass(obj):
        return asdict(obj)
    if hasattr(obj, "to_dict"):
        return obj.to_dict()
    if isinstance(obj, Mapping):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(x) for x in obj]
    return str(obj)


def next_run_id(audit_dir: PathLike, date: str) -> int:
    """Return max existing runN + 1 under audit/inputs/<date>/ (never overwrite)."""
    base = Path(audit_dir) / "inputs" / date
    if not base.exists():
        return 1
    max_n = 0
    for child in base.iterdir():
        if child.is_dir() and child.name.startswith("run"):
            try:
                max_n = max(max_n, int(child.name[3:]))
            except ValueError:
                continue
    return max_n + 1


def archive_inputs(
    audit_dir: PathLike,
    date: str,
    csv_paths: Mapping[str, PathLike],
    *,
    pre_state: Optional[PortfolioState] = None,
    post_state: Optional[PortfolioState] = None,
    run_id: Optional[int] = None,
) -> Path:
    """Layer-1: copy CSVs + SHA-256 manifest + pre/post portfolio_state.json."""
    root = Path(audit_dir)
    rid = int(run_id) if run_id is not None else next_run_id(root, date)
    run_dir = root / "inputs" / date / f"run{rid}"
    if run_dir.exists():
        # never overwrite — bump
        rid = next_run_id(root, date)
        run_dir = root / "inputs" / date / f"run{rid}"
    run_dir.mkdir(parents=True, exist_ok=False)

    manifest: Dict[str, Any] = {
        "date": date,
        "run": rid,
        "files": {},
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    for key, src in csv_paths.items():
        src_p = Path(src)
        if not src_p.exists():
            continue
        dest = run_dir / src_p.name
        shutil.copy2(src_p, dest)
        manifest["files"][key] = {
            "name": src_p.name,
            "sha256": _sha256_file(dest),
            "bytes": dest.stat().st_size,
        }

    if pre_state is not None:
        pre_path = run_dir / "portfolio_state_pre.json"
        pre_path.write_text(
            json.dumps(pre_state.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        manifest["files"]["portfolio_state_pre"] = {
            "name": pre_path.name,
            "sha256": _sha256_file(pre_path),
            "bytes": pre_path.stat().st_size,
        }
    if post_state is not None:
        post_path = run_dir / "portfolio_state_post.json"
        post_path.write_text(
            json.dumps(post_state.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        manifest["files"]["portfolio_state_post"] = {
            "name": post_path.name,
            "sha256": _sha256_file(post_path),
            "bytes": post_path.stat().st_size,
        }

    (run_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return run_dir


def trace_path(audit_dir: PathLike, date: str, run_id: int) -> Path:
    return Path(audit_dir) / "traces" / f"{date}_run{run_id}.jsonl"


def append_trace(
    audit_dir: PathLike,
    date: str,
    run_id: int,
    event: Mapping[str, Any],
) -> Path:
    """Layer-2: append one JSON object to traces/<date>_run<N>.jsonl."""
    path = trace_path(audit_dir, date, run_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(event)
    payload.setdefault("ts", datetime.now().isoformat(timespec="seconds"))
    payload.setdefault("date", date)
    payload.setdefault("run", run_id)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(_jsonable(payload), ensure_ascii=False) + "\n")
    return path


def write_decision_trace(
    audit_dir: PathLike,
    date: str,
    run_id: int,
    *,
    decision: Optional[DecisionResult] = None,
    plan: Optional[ExecutionPlan] = None,
    verify: Optional[VerifyResult] = None,
    extras: Optional[Mapping[str, Any]] = None,
) -> Path:
    """Convenience: emit a structured decision/plan/verify trace line."""
    event: Dict[str, Any] = {"event": "decision_cycle"}
    if decision is not None:
        event["diagnostics"] = decision.diagnostics
        event["reason_by_ticker"] = decision.reason_by_ticker
        event["intents"] = decision.intents
        event["dry_run"] = decision.dry_run
    if plan is not None:
        event["plan"] = plan
    if verify is not None:
        event["verify"] = verify
    if extras:
        event.update(dict(extras))
    return append_trace(audit_dir, date, run_id, event)
