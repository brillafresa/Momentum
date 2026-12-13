"""Tests for strategy.audit_logger layers 1–2."""

from __future__ import annotations

import json
from pathlib import Path

from strategy.audit_logger import (
    append_trace,
    archive_inputs,
    next_run_id,
    write_decision_trace,
)
from strategy.models import DecisionResult, ExecutionPlan, PortfolioState, PositionState


def test_immutable_run_ids(tmp_path: Path):
    audit = tmp_path / "audit"
    csv = tmp_path / "0621.csv"
    csv.write_text("a,b\n1,2\n", encoding="utf-8")
    d1 = archive_inputs(audit, "2026-12-13", {"0621": csv}, pre_state=PortfolioState(asof="d"))
    assert d1.name == "run1"
    assert (d1 / "manifest.json").exists()
    assert next_run_id(audit, "2026-12-13") == 2
    d2 = archive_inputs(audit, "2026-12-13", {"0621": csv})
    assert d2.name == "run2"
    # original untouched
    assert (d1 / "manifest.json").exists()
    man = json.loads((d1 / "manifest.json").read_text(encoding="utf-8"))
    assert "sha256" in man["files"]["0621"]
    assert len(man["files"]["0621"]["sha256"]) == 64


def test_jsonl_append_only_schema(tmp_path: Path):
    audit = tmp_path / "audit"
    p = append_trace(audit, "2026-12-13", 1, {"event": "start", "equity_krw": 1_000_000})
    append_trace(audit, "2026-12-13", 1, {"event": "end", "ok": True})
    lines = p.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    row0 = json.loads(lines[0])
    assert row0["event"] == "start"
    assert row0["date"] == "2026-12-13"
    assert row0["run"] == 1
    assert "ts" in row0
    row1 = json.loads(lines[1])
    assert row1["event"] == "end"


def test_write_decision_trace(tmp_path: Path):
    audit = tmp_path / "audit"
    decision = DecisionResult(
        intents=[],
        next_state=PortfolioState(positions={"A": PositionState(ticker="A")}),
        reason_by_ticker={"A": "HOLD"},
        diagnostics={"equity_krw": 123.0},
        dry_run=True,
    )
    path = write_decision_trace(
        audit,
        "2026-12-13",
        3,
        decision=decision,
        plan=ExecutionPlan(),
        extras={"regime": "NORMAL"},
    )
    assert path.name == "2026-12-13_run3.jsonl"
    row = json.loads(path.read_text(encoding="utf-8").strip())
    assert row["diagnostics"]["equity_krw"] == 123.0
    assert row["reason_by_ticker"]["A"] == "HOLD"
    assert row["regime"] == "NORMAL"
    assert "plan" in row
