"""Undo a same-day instruction commit using the audit pre-state snapshot.

Pure helpers (no Streamlit). The cockpit calls these after the operator
presses ``확정 취소``. Live ``state/`` and ``audit/`` paths are injected so
unit tests can use temporary directories.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, MutableMapping, Optional, Union

from strategy.ops_performance import append_ops_record, build_commit_cancel_record
from strategy.state_reconciler import load_portfolio_state
from ui.session_store import bump_plan_generation, save_session

PathLike = Union[str, Path]

MSG_CANCEL_BLOCKED_VERIFY = (
    "이행 검증 결과가 있어 확정을 취소할 수 없습니다."
)
MSG_CANCEL_BLOCKED_MISSING_PRE = (
    "확정 당시 원장 스냅샷이 없어 취소할 수 없습니다. "
    "운용데이터 복원 뒤처럼 audit 파일이 없는 PC에서는 취소할 수 없습니다."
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


def resolve_same_day_reconcile_prior(
    *,
    committed: bool,
    run_id: Any,
    date: str,
    audit_dir: PathLike,
    live_state: Any,
) -> tuple:
    """Start same-day re-reconcile from the pre-commit ledger when it exists.

    Returns ``(prior_state, from_pre)``. ``from_pre`` is True only when the
    session is committed and ``portfolio_state_pre.json`` can be loaded.
    Missing pre keeps the live committed ledger so ``last_trail_asof`` skip
    remains the safety net.
    """
    if committed:
        path = portfolio_state_pre_path(audit_dir, date, run_id)
        if path.is_file():
            return load_portfolio_state(path), True
    return live_state, False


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
