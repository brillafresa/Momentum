"""Commit-cancel helper: restore pre ledger, keep audit, append ops row."""

from __future__ import annotations

import json
from pathlib import Path

from strategy.audit_logger import archive_inputs
from strategy.models import PortfolioState, PositionState
from strategy.ops_performance import (
    append_ops_record,
    iter_ledger_records,
    pack_ops_performance_range,
)
from strategy.state_reconciler import load_portfolio_state, save_portfolio_state
from ui.commit_cancel import (
    MSG_CANCEL_BLOCKED_MISSING_PRE,
    MSG_CANCEL_BLOCKED_VERIFY,
    cancel_committed_instruction,
    commit_cancel_block_reason,
    portfolio_state_pre_path,
    resolve_same_day_reconcile_prior,
)
from ui.session_store import empty_session, save_session


def _pre_state() -> PortfolioState:
    return PortfolioState(
        asof="2026-12-25",
        positions={
            "AAA": PositionState(
                ticker="AAA",
                name="Alpha",
                market="US",
                slot_status="IN",
                shares=7,
                avg_price=10.0,
            )
        },
    )


def _post_state() -> PortfolioState:
    post = _pre_state().copy()
    post.positions["NEW"] = PositionState(
        ticker="NEW",
        name="New Co",
        market="KR",
        slot_status="IN",
        shares=0,
        entry_date="2026-12-25",
    )
    return post


def test_cancel_restores_pre_state_keeps_audit_and_session(tmp_path: Path):
    state_dir = tmp_path / "state"
    audit_dir = tmp_path / "audit"
    state_dir.mkdir()
    day = "2026-12-25"
    pre = _pre_state()
    post = _post_state()
    live = state_dir / "portfolio_state.json"
    save_portfolio_state(post, live)

    csv = tmp_path / "0621.csv"
    csv.write_text("a,b\n1,2\n", encoding="utf-8")
    run_dir = archive_inputs(
        audit_dir,
        day,
        {"0621": csv},
        pre_state=pre,
        post_state=post,
        run_id=1,
    )
    pre_path = run_dir / "portfolio_state_pre.json"
    pre_bytes = pre_path.read_bytes()
    audit_names_before = sorted(p.name for p in run_dir.iterdir())

    append_ops_record(
        state_dir,
        {
            "event": "commit",
            "date": day,
            "run_id": 1,
            "instructions": {"rejected_tickers": ["SKIP"]},
        },
    )

    sess = empty_session(day)
    sess["committed"] = True
    sess["run_id"] = 1
    sess["plan_seq"] = 2
    sess["checked_ids"] = ["sched_buy:BUY:NEW:3:NEW_ENTRY:None"]
    sess["rejected_tickers"] = ["SKIP"]
    sess["verify_result"] = None
    save_session(state_dir, sess)

    result = cancel_committed_instruction(
        state_dir=state_dir,
        audit_dir=audit_dir,
        date=day,
        session=sess,
        live_state_path=live,
    )
    assert result.ok is True
    assert live.read_bytes() == pre_bytes
    restored = load_portfolio_state(live)
    assert restored.positions["AAA"].shares == 7
    assert "NEW" not in restored.positions

    assert sorted(p.name for p in run_dir.iterdir()) == audit_names_before
    assert pre_path.is_file()
    assert (run_dir / "portfolio_state_post.json").is_file()
    assert (run_dir / "manifest.json").is_file()

    rows = iter_ledger_records(state_dir, month="2026-12")
    assert [r["event"] for r in rows] == ["commit", "commit_cancel"]
    assert rows[0]["run_id"] == 1
    assert rows[1]["event"] == "commit_cancel"
    assert rows[1]["cancelled_run_id"] == 1

    packed = pack_ops_performance_range(state_dir, day, day)
    assert packed.n_records == 2

    assert sess["committed"] is False
    assert sess["verify_result"] is None
    assert sess["plan_seq"] == 3
    assert sess["checked_ids"] == []
    assert sess["rejected_tickers"] == ["SKIP"]
    loaded = json.loads((state_dir / "sessions" / f"{day}.json").read_text(encoding="utf-8"))
    assert loaded["committed"] is False
    assert loaded["plan_seq"] == 3
    assert loaded["rejected_tickers"] == ["SKIP"]


def test_cancel_blocked_when_verify_result_has_items(tmp_path: Path):
    pre_path = tmp_path / "portfolio_state_pre.json"
    pre_path.write_text("{}", encoding="utf-8")
    reason = commit_cancel_block_reason(
        committed=True,
        run_id=1,
        verify_result={"items": [{"ticker": "AAA", "status": "MISSING"}]},
        pre_state_path=pre_path,
    )
    assert reason == MSG_CANCEL_BLOCKED_VERIFY

    state_dir = tmp_path / "state"
    audit_dir = tmp_path / "audit"
    day = "2026-12-25"
    live = state_dir / "portfolio_state.json"
    save_portfolio_state(_post_state(), live)
    archive_inputs(
        audit_dir,
        day,
        {},
        pre_state=_pre_state(),
        post_state=_post_state(),
        run_id=1,
    )
    sess = empty_session(day)
    sess["committed"] = True
    sess["run_id"] = 1
    sess["verify_result"] = {"items": [{"ticker": "AAA"}]}
    before = live.read_bytes()
    result = cancel_committed_instruction(
        state_dir=state_dir,
        audit_dir=audit_dir,
        date=day,
        session=sess,
        live_state_path=live,
    )
    assert result.ok is False
    assert result.reason == MSG_CANCEL_BLOCKED_VERIFY
    assert live.read_bytes() == before
    assert sess["committed"] is True


def test_cancel_blocked_when_pre_snapshot_missing(tmp_path: Path):
    missing = portfolio_state_pre_path(tmp_path / "audit", "2026-12-25", 1)
    reason = commit_cancel_block_reason(
        committed=True,
        run_id=1,
        verify_result=None,
        pre_state_path=missing,
    )
    assert reason == MSG_CANCEL_BLOCKED_MISSING_PRE

    state_dir = tmp_path / "state"
    live = state_dir / "portfolio_state.json"
    save_portfolio_state(_post_state(), live)
    sess = empty_session("2026-12-25")
    sess["committed"] = True
    sess["run_id"] = 1
    before = live.read_bytes()
    result = cancel_committed_instruction(
        state_dir=state_dir,
        audit_dir=tmp_path / "audit",
        date="2026-12-25",
        session=sess,
        live_state_path=live,
    )
    assert result.ok is False
    assert result.reason == MSG_CANCEL_BLOCKED_MISSING_PRE
    assert live.read_bytes() == before
    assert sess["committed"] is True


def test_resolve_same_day_prior_uses_pre_when_committed(tmp_path: Path):
    audit_dir = tmp_path / "audit"
    run_dir = audit_dir / "inputs" / "2026-12-25" / "run1"
    run_dir.mkdir(parents=True)
    pre = _pre_state()
    live = _post_state()
    save_portfolio_state(pre, run_dir / "portfolio_state_pre.json")
    prior, from_pre = resolve_same_day_reconcile_prior(
        committed=True,
        run_id=1,
        date="2026-12-25",
        audit_dir=audit_dir,
        live_state=live,
    )
    assert from_pre is True
    assert prior.positions["AAA"].shares == 7

    missing, used_live = resolve_same_day_reconcile_prior(
        committed=True,
        run_id=2,
        date="2026-12-25",
        audit_dir=audit_dir,
        live_state=live,
    )
    assert used_live is False
    assert missing is live
