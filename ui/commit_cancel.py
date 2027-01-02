"""Undo a same-day instruction commit using the audit pre-state snapshot.

Pure helpers (no Streamlit). The cockpit calls these after the operator
presses ``확정 취소``. Live ``state/`` and ``audit/`` paths are injected so
unit tests can use temporary directories.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, MutableMapping, Optional, Union

from strategy.audit_logger import trace_path
from strategy.hts_parser import parse_auto_orders
from strategy.models import AutoWatchOrder
from strategy.ops_performance import (
    append_ops_record,
    build_commit_cancel_record,
    iter_ledger_records,
)
from strategy.state_reconciler import load_portfolio_state
from ui.session_store import bump_plan_generation, save_session

PathLike = Union[str, Path]

MSG_CANCEL_BLOCKED_VERIFY = (
    "이행 검증 결과가 있어 확정을 취소할 수 없습니다."
)
MSG_CANCEL_BLOCKED_MISSING_PRE = (
    "확정 당시 원장 스냅샷이 없어 취소할 수 없습니다. "
    "audit가 없는 옛 운용 ZIP을 복원한 PC처럼 확정 당시 원장 스냅샷이 없으면 취소할 수 없습니다."
)
MSG_CANCEL_BLOCKED_NOT_COMMITTED = "확정된 지시서가 없어 취소할 수 없습니다."
MSG_CANCEL_BLOCKED_NO_RUN = "확정 run 번호가 없어 취소할 수 없습니다."


@dataclass(frozen=True)
class CommitCancelResult:
    """Outcome of ``cancel_committed_instruction``."""

    ok: bool
    reason: Optional[str]
    restored: bool
    session: dict


def portfolio_state_pre_path(audit_dir: PathLike, date: str, run_id: Any) -> Path:
    """``audit/inputs/<date>/run<run_id>/portfolio_state_pre.json``."""
    try:
        rid = int(run_id)
    except (TypeError, ValueError):
        rid = 0
    return Path(audit_dir) / "inputs" / str(date) / f"run{rid}" / "portfolio_state_pre.json"


def _ops_same_day_commit_state(state_dir: PathLike, date: str) -> tuple:
    """Return ``(last_valid_run_id, saw_today_commit_or_cancel)`` from ops JSONL."""
    last: Optional[int] = None
    saw = False
    month = str(date)[:7]
    for rec in iter_ledger_records(state_dir, month=month):
        if str(rec.get("date") or "") != str(date):
            continue
        event = rec.get("event")
        if event == "commit":
            saw = True
            try:
                last = int(rec.get("run_id") or 0) or None
            except (TypeError, ValueError):
                last = None
        elif event == "commit_cancel":
            saw = True
            try:
                cancelled = int(rec.get("cancelled_run_id") or rec.get("run_id") or 0)
            except (TypeError, ValueError):
                cancelled = 0
            if last is not None and cancelled == last:
                last = None
    return last, saw


def last_valid_same_day_commit_run_id(
    *,
    state_dir: Optional[PathLike],
    date: str,
    audit_dir: PathLike,
    committed: bool = False,
    run_id: Any = None,
) -> Optional[int]:
    """Last uncancelled same-day commit whose pre ledger can still be used.

    Ops ``commit`` / ``commit_cancel`` rows decide validity. A cancelled commit
    is not valid even though ``portfolio_state_pre.json`` remains on disk.
    When ops has no rows for ``date``, fall back to the latest audit run that
    still has a pre snapshot, then to the legacy ``committed`` + ``run_id`` pair.
    """
    if state_dir is not None:
        last, saw = _ops_same_day_commit_state(state_dir, date)
        if saw:
            if last is None:
                return None
            path = portfolio_state_pre_path(audit_dir, date, last)
            return last if path.is_file() else None
        base = Path(audit_dir) / "inputs" / str(date)
        if base.is_dir():
            latest = 0
            for child in base.iterdir():
                if not child.is_dir() or not child.name.startswith("run"):
                    continue
                try:
                    n = int(child.name[3:])
                except ValueError:
                    continue
                if (child / "portfolio_state_pre.json").is_file() and n > latest:
                    latest = n
            if latest:
                return latest
    if committed:
        try:
            rid = int(run_id)
        except (TypeError, ValueError):
            rid = 0
        if rid > 0 and portfolio_state_pre_path(audit_dir, date, rid).is_file():
            return rid
    return None


def resolve_same_day_reconcile_prior(
    *,
    committed: bool,
    run_id: Any,
    date: str,
    audit_dir: PathLike,
    live_state: Any,
    state_dir: Optional[PathLike] = None,
) -> tuple:
    """Start same-day re-reconcile from the last valid pre-commit ledger.

    Returns ``(prior_state, from_pre)``. ``from_pre`` is True when today's
    last uncancelled commit still has ``portfolio_state_pre.json``. Session
    ``committed`` is not the gate: a same-day re-reconcile clears it, and a
    later second re-reconcile must still start from that pre ledger.
    After commit-cancel with no later re-commit, or when no valid pre exists,
    the live ``portfolio_state.json`` is the starting point.
    """
    rid = last_valid_same_day_commit_run_id(
        state_dir=state_dir,
        date=date,
        audit_dir=audit_dir,
        committed=committed,
        run_id=run_id,
    )
    if rid:
        path = portfolio_state_pre_path(audit_dir, date, rid)
        if path.is_file():
            return load_portfolio_state(path), True
    return live_state, False


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    """Load JSON objects from a JSONL file; missing file → empty list."""
    if not path.is_file():
        return []
    rows: List[Dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rows.append(json.loads(line))
    return rows


def load_committed_execution_plan(
    *,
    audit_dir: PathLike,
    state_dir: Optional[PathLike],
    date: str,
    run_id: Any,
) -> Dict[str, Any]:
    """Last committed plan / reasons for trail-fill evidence.

    Prefers the audit decision trace (full plan + ``reason_by_ticker``).
    Falls back to the ops commit row ``instructions.reason_by_ticker``.
    """
    try:
        rid = int(run_id)
    except (TypeError, ValueError):
        rid = 0
    out: Dict[str, Any] = {"reason_by_ticker": {}, "emergency_sells": []}
    if rid > 0:
        for row in _read_jsonl(trace_path(audit_dir, date, rid)):
            if row.get("reason_by_ticker"):
                out["reason_by_ticker"] = dict(row.get("reason_by_ticker") or {})
            plan = row.get("plan")
            if isinstance(plan, Mapping) and plan.get("emergency_sells") is not None:
                out["emergency_sells"] = list(plan.get("emergency_sells") or [])
    if out["reason_by_ticker"] or out["emergency_sells"]:
        return out
    if state_dir is None or rid <= 0:
        return out
    month = str(date)[:7]
    for rec in iter_ledger_records(state_dir, month=month):
        if rec.get("event") != "commit":
            continue
        if str(rec.get("date") or "") != str(date):
            continue
        try:
            rec_rid = int(rec.get("run_id") or 0)
        except (TypeError, ValueError):
            rec_rid = 0
        if rec_rid != rid:
            continue
        reasons = ((rec.get("instructions") or {}).get("reason_by_ticker") or {})
        out["reason_by_ticker"] = dict(reasons)
    return out


def _archived_auto_csv(run_dir: Path, slot: str) -> Optional[Path]:
    """Find an archived 8570 or 9380 CSV in a commit run folder."""
    man = run_dir / "manifest.json"
    if man.is_file():
        try:
            files = (json.loads(man.read_text(encoding="utf-8")) or {}).get("files") or {}
        except (OSError, json.JSONDecodeError):
            files = {}
        name = (files.get(slot) or {}).get("name")
        if name:
            hit = run_dir / str(name)
            if hit.is_file():
                return hit
    needle = "8570" if slot == "8570" else "9380"
    for child in sorted(run_dir.iterdir()) if run_dir.is_dir() else []:
        if child.is_file() and needle in child.name:
            return child
    return None


def load_committed_auto_orders(
    *,
    audit_dir: PathLike,
    date: str,
    run_id: Any,
    name_map: Optional[Mapping[str, str]] = None,
) -> List[AutoWatchOrder]:
    """Parse 8570/9380 archived with the last valid same-day commit."""
    try:
        rid = int(run_id)
    except (TypeError, ValueError):
        rid = 0
    if rid <= 0:
        return []
    run_dir = Path(audit_dir) / "inputs" / str(date) / f"run{rid}"
    mapping = dict(name_map or {})
    out: List[AutoWatchOrder] = []
    kr = _archived_auto_csv(run_dir, "8570")
    us = _archived_auto_csv(run_dir, "9380")
    if kr is not None:
        out.extend(parse_auto_orders(kr, market="KR", name_map=mapping))
    if us is not None:
        out.extend(parse_auto_orders(us, market="US", name_map=mapping))
    return out


def same_day_trail_fill_inputs(
    *,
    audit_dir: PathLike,
    state_dir: Optional[PathLike],
    date: str,
    name_map: Optional[Mapping[str, str]] = None,
    committed: bool = False,
    run_id: Any = None,
) -> Dict[str, Any]:
    """Committed plan and prior watch orders for same-day trail confirmation."""
    rid = last_valid_same_day_commit_run_id(
        state_dir=state_dir,
        date=date,
        audit_dir=audit_dir,
        committed=committed,
        run_id=run_id,
    )
    if not rid:
        return {
            "run_id": None,
            "committed_plan": {"reason_by_ticker": {}, "emergency_sells": []},
            "prior_auto_orders": [],
        }
    return {
        "run_id": rid,
        "committed_plan": load_committed_execution_plan(
            audit_dir=audit_dir,
            state_dir=state_dir,
            date=date,
            run_id=rid,
        ),
        "prior_auto_orders": load_committed_auto_orders(
            audit_dir=audit_dir,
            date=date,
            run_id=rid,
            name_map=name_map,
        ),
    }


def verify_result_has_items(verify_result: Any) -> bool:
    """True when a 2nd-upload verify payload contains at least one item."""
    if verify_result is None:
        return False
    if isinstance(verify_result, Mapping):
        items = verify_result.get("items")
        return bool(items)
    items = getattr(verify_result, "items", None)
    return bool(items)


def commit_cancel_block_reason(
    *,
    committed: bool,
    run_id: Any,
    verify_result: Any,
    pre_state_path: PathLike,
) -> Optional[str]:
    """Operator-facing block note, or None when cancel is allowed."""
    if not committed:
        return MSG_CANCEL_BLOCKED_NOT_COMMITTED
    try:
        rid = int(run_id)
    except (TypeError, ValueError):
        rid = 0
    if rid <= 0:
        return MSG_CANCEL_BLOCKED_NO_RUN
    if verify_result_has_items(verify_result):
        return MSG_CANCEL_BLOCKED_VERIFY
    if not Path(pre_state_path).is_file():
        return MSG_CANCEL_BLOCKED_MISSING_PRE
    return None


def restore_portfolio_state_bytes(pre_state_path: PathLike, live_state_path: PathLike) -> bytes:
    """Copy ``portfolio_state_pre.json`` onto the live ledger exactly."""
    src = Path(pre_state_path)
    dest = Path(live_state_path)
    payload = src.read_bytes()
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(payload)
    return payload


def apply_commit_cancel_to_session(session: MutableMapping[str, Any]) -> MutableMapping[str, Any]:
    """Mark the day session uncommitted and start a new checklist round.

    Keeps ``rejected_tickers``. Sets ``verify_result`` to None, bumps
    ``plan_seq``, and clears ``checked_ids``. Callers must also drop leftover
    ``chk_*`` Streamlit widget keys.
    """
    session["committed"] = False
    session["verify_result"] = None
    bump_plan_generation(session)
    return session


def cancel_committed_instruction(
    *,
    state_dir: PathLike,
    audit_dir: PathLike,
    date: str,
    session: MutableMapping[str, Any],
    live_state_path: Optional[PathLike] = None,
) -> CommitCancelResult:
    """Restore the pre-commit ledger, append ``commit_cancel``, uncommit session.

    Does not delete ``audit/`` run files or the original commit ledger row.
    Does not recompute the dry-run preview; the cockpit does that after restore.
    """
    run_id = session.get("run_id")
    pre_path = portfolio_state_pre_path(audit_dir, date, run_id)
    reason = commit_cancel_block_reason(
        committed=bool(session.get("committed")),
        run_id=run_id,
        verify_result=session.get("verify_result"),
        pre_state_path=pre_path,
    )
    if reason is not None:
        return CommitCancelResult(
            ok=False,
            reason=reason,
            restored=False,
            session=dict(session),
        )

    live_path = Path(live_state_path) if live_state_path is not None else (
        Path(state_dir) / "portfolio_state.json"
    )
    # Fail closed on a corrupt snapshot before touching the live ledger.
    load_portfolio_state(pre_path)
    restore_portfolio_state_bytes(pre_path, live_path)
    append_ops_record(
        state_dir,
        build_commit_cancel_record(date=date, cancelled_run_id=int(run_id)),
    )
    apply_commit_cancel_to_session(session)
    save_session(state_dir, session)
    return CommitCancelResult(
        ok=True,
        reason=None,
        restored=True,
        session=dict(session),
    )
