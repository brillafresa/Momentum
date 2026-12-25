"""Append-only ops performance ledger — schema, wiring helpers, continuity path."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pandas as pd

from strategy.models import (
    DecisionResult,
    ExecutionPlan,
    OrderIntent,
    OrderUrgency,
    PortfolioState,
    PositionState,
    Side,
    VerifyItem,
    VerifyResult,
    VerifyStatus,
)
from strategy.ops_performance import (
    SCHEMA_VERSION,
    append_ops_record,
    build_commit_cancel_record,
    build_commit_record,
    build_verify_record,
    extract_fms_features,
    iter_ledger_records,
    ledger_path,
    list_ledger_months,
    pack_ops_performance_range,
    summarize_portfolio,
)


def _sample_decision() -> DecisionResult:
    pre = PortfolioState(
        asof="2026-12-15",
        positions={
            "AAPL": PositionState(
                ticker="AAPL",
                name="Apple",
                market="US",
                slot_status="IN",
                shares=10,
                avg_price=100.0,
                cost_basis_krw=1_300_000.0,
                entry_date="2026-11-01",
            ),
            "WEAK": PositionState(
                ticker="WEAK",
                name="Weak Co",
                market="US",
                slot_status="OUT",
                out_reason="SELL_FORCE",
                shares=5,
                liquidation_start_date="2026-12-15",
                liquidation_days_passed=0,
            ),
        },
    )
    post = pre.copy()
    post.positions["NEW"] = PositionState(
        ticker="NEW",
        name="New Co",
        market="KR",
        slot_status="IN",
        shares=0,
        entry_date="2026-12-15",
    )
    intents = [
        OrderIntent(
            ticker="WEAK",
            side=Side.SELL.value,
            qty=1,
            urgency=OrderUrgency.SCHEDULED.value,
            reason_code="FORCE_LIQ_G1",
            market="US",
        ),
        OrderIntent(
            ticker="NEW",
            side=Side.BUY.value,
            qty=3,
            urgency=OrderUrgency.SCHEDULED.value,
            reason_code="NEW_ENTRY",
            target_value_krw=500_000.0,
            market="KR",
        ),
    ]
    return DecisionResult(
        intents=intents,
        next_state=post,
        reason_by_ticker={
            "AAPL": "HOLD",
            "WEAK": "FORCE_LIQ_G1",
            "NEW": "NEW_ENTRY",
        },
        diagnostics={
            "equity_krw": 100_000_000.0,
            "available_cash_krw": 40_000_000.0,
            "gates": {"US": "NORMAL", "KR": "BRAKE_ZERO"},
            "effective_cap_krw": 4_000_000.0,
            "buy_capital_needed": 500_000.0,
            "new_buys": ["NEW"],
            "potential_buys": ["NEW", "SKIP"],
            "displaced_today": ["WEAK"],
            "hard_stopped": [],
            "noise_key_should_drop": {"huge": list(range(100))},
        },
        dry_run=False,
    )


def test_append_only_monthly_shard(tmp_path: Path):
    decision = _sample_decision()
    plan = ExecutionPlan(
        scheduled_sells=list(decision.intents[:1]),
        scheduled_buys=list(decision.intents[1:]),
    )
    rec = build_commit_record(
        date="2026-12-15",
        run_id=2,
        decision=decision,
        plan=plan,
        pre_state=decision.next_state,
        equity_krw=100_000_000.0,
        cash_krw=40_000_000.0,
        gates={"US": "NORMAL", "KR": "BRAKE_ZERO"},
        regime={"effective_gate": {"US": "NORMAL", "KR": "BRAKE_ZERO"}},
        batch_meta={"snapshot_date": "2026-12-12", "asof_kr": "2026-12-12"},
        rejected_tickers=["SKIP"],
        pre_holdings={"AAPL": 10, "WEAK": 5},
    )
    path = append_ops_record(tmp_path, rec)
    assert path == ledger_path(tmp_path, "2026-12-15")
    assert path.name == "2026-12.jsonl"

    append_ops_record(tmp_path, {**rec, "run_id": 3})
    lines = path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    row0 = json.loads(lines[0])
    assert row0["schema_version"] == SCHEMA_VERSION
    assert row0["event"] == "commit"
    assert row0["run_id"] == 2
    assert "ts" in row0
    assert row0["gates"]["KR"] == "BRAKE_ZERO"
    assert row0["instructions"]["reason_by_ticker"]["WEAK"] == "FORCE_LIQ_G1"
    assert row0["diagnostics"]["new_buys"] == ["NEW"]
    assert "noise_key_should_drop" not in row0["diagnostics"]
    assert row0["portfolio_post"]["n_slots_in"] >= 1
    assert row0["instructions"]["plan"]["counts"]["buy"] == 1
    assert row0["pre_holdings"]["AAPL"] == 10.0


def test_verify_record_status_counts(tmp_path: Path):
    vr = VerifyResult(
        items=[
            VerifyItem("AAPL", "sell", VerifyStatus.EXECUTED.value, "ok"),
            VerifyItem("NEW", "buy", VerifyStatus.MISSING.value, "not reserved"),
        ]
    )
    rec = build_verify_record(
        date="2026-12-15",
        run_id=2,
        verify=vr,
        plan=ExecutionPlan(),
        gates={"US": "NORMAL"},
    )
    path = append_ops_record(tmp_path, rec)
    row = json.loads(path.read_text(encoding="utf-8").strip())
    assert row["event"] == "verify"
    assert row["verify"]["status_counts"]["EXECUTED"] == 1
    assert row["verify"]["status_counts"]["MISSING"] == 1
    assert len(iter_ledger_records(tmp_path, month="2026-12")) == 1


def test_extract_fms_features_symbol_column():
    snap = pd.DataFrame(
        {
            "Symbol": ["AAPL", "NEW"],
            "FMS": [8.5, 3.2],
            "Tradeable": [True, False],
            "Filter_Status": ["OK", "CRIT_VOL"],
            "R_1M": [0.1, -0.2],
        }
    )
    feats = extract_fms_features(snap, ["AAPL", "NEW", "MISSING"])
    assert feats["AAPL"]["FMS"] == 8.5
    assert feats["AAPL"]["Tradeable"] is True
    assert feats["NEW"]["Tradeable"] is False
    assert "MISSING" not in feats


def test_summarize_portfolio_slot_counts():
    state = PortfolioState(
        positions={
            "IN1": PositionState(ticker="IN1", slot_status="IN", shares=1),
            "OUT1": PositionState(
                ticker="OUT1",
                slot_status="OUT",
                out_reason="SELL_TREND",
                shares=2,
            ),
        }
    )
    summary = summarize_portfolio(state, equity_krw=1.0, cash_krw=2.0)
    assert summary["n_slots_in"] == 1
    assert summary["n_slots_out"] == 1
    assert summary["equity_krw"] == 1.0


def test_pack_ops_performance_range_skips_empty_months(tmp_path: Path):
    import zipfile

    perf = tmp_path / "ops_performance"
    perf.mkdir()
    (perf / "2026-11.jsonl").write_text(
        json.dumps({"event": "commit", "date": "2026-11-30", "run_id": 1}) + "\n",
        encoding="utf-8",
    )
    (perf / "2026-12.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"event": "commit", "date": "2026-12-01", "run_id": 1}),
                json.dumps({"event": "verify", "date": "2026-12-15", "run_id": 1}),
                json.dumps({"event": "commit", "date": "2026-12-20", "run_id": 2}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    # January shard exists but all dates outside filter window for a Nov-only query
    (perf / "2027-01.jsonl").write_text(
        json.dumps({"event": "commit", "date": "2027-01-05", "run_id": 1}) + "\n",
        encoding="utf-8",
    )

    assert list_ledger_months(tmp_path) == ["2026-11", "2026-12", "2027-01"]

    # Missing month 2026-10 skipped; Nov+Dec filtered; Jan out of range
    exported = pack_ops_performance_range(tmp_path, "2026-11-15", "2026-12-15")
    assert exported.blob is not None
    # Nov-30, Dec-01, Dec-15 (Dec-20 excluded)
    assert exported.n_records == 3
    assert "ops_performance/2026-11.jsonl" in exported.files
    assert "ops_performance/2026-12.jsonl" in exported.files
    assert "ops_performance/2027-01.jsonl" not in exported.files

    with zipfile.ZipFile(io.BytesIO(exported.blob)) as zf:
        names = set(zf.namelist())
        assert names == set(exported.files)
        dec = zf.read("ops_performance/2026-12.jsonl").decode("utf-8")
        assert "2026-12-15" in dec
        assert "2026-12-20" not in dec

    # Empty range / no overlap → soft empty, no raise
    empty = pack_ops_performance_range(tmp_path, "2025-01-01", "2025-01-31")
    assert empty.blob is None
    assert empty.files == ()
    assert empty.n_records == 0

    inverted = pack_ops_performance_range(tmp_path, "2026-12-31", "2026-12-01")
    assert inverted.blob is None


def test_commit_cancel_record_does_not_break_readers(tmp_path: Path):
    rec = build_commit_cancel_record(date="2026-12-25", cancelled_run_id=4)
    path = append_ops_record(tmp_path, rec)
    rows = iter_ledger_records(tmp_path, month="2026-12")
    assert len(rows) == 1
    assert rows[0]["event"] == "commit_cancel"
    assert rows[0]["cancelled_run_id"] == 4
    exported = pack_ops_performance_range(tmp_path, "2026-12-25", "2026-12-25")
    assert exported.n_records == 1
    assert path.name == "2026-12.jsonl"
