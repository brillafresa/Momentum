"""Tests for strategy.audit_report."""

from __future__ import annotations

import json
from pathlib import Path

from strategy.audit_report import (
    aggregate_fulfillment,
    classify_parity_rows,
    estimate_fill_price,
    estimate_slippage_rows,
    slippage_bp,
    summarize_integrity,
)


def test_fulfillment_aggregation(tmp_path: Path):
    traces = tmp_path / "traces"
    traces.mkdir(parents=True)
    payload = {
        "verify": {
            "items": [
                {"ticker": "A", "status": "EXECUTED"},
                {"ticker": "B", "status": "RESERVED_OK"},
                {"ticker": "C", "status": "MISSING"},
                {"ticker": "D", "status": "QTY_MISMATCH"},
                {"ticker": "E", "status": "CANCELLED_OK"},
            ]
        }
    }
    (traces / "2026-12-13_run1.jsonl").write_text(
        json.dumps(payload) + "\n", encoding="utf-8"
    )
    stats = aggregate_fulfillment(tmp_path)
    assert stats.ok == 3 and stats.bad == 2
    assert stats.rate == 0.6


def test_slippage_bp_and_alert():
    fill = estimate_fill_price(10, 100.0, 15, 102.0)
    # (102*15 - 100*10) / 5 = (1530-1000)/5 = 106
    assert fill == 106.0
    bp = slippage_bp(100.0, 106.0, side="BUY")
    assert abs(bp - 600.0) < 1e-6
    rows = estimate_slippage_rows(
        [
            {
                "ticker": "AAA",
                "side": "BUY",
                "old_shares": 10,
                "old_avg": 100,
                "new_shares": 15,
                "new_avg": 102,
                "ref_px": 100,
                "date": "2026-12-13",
            }
        ]
    )
    assert len(rows) == 1
    assert rows[0].alert is True  # 600bp > 20


def test_slippage_under_threshold_no_alert():
    rows = estimate_slippage_rows(
        [
            {
                "ticker": "AAA",
                "side": "BUY",
                "old_shares": 0,
                "old_avg": 0,
                "new_shares": 1,
                "new_avg": 100.1,
                "ref_px": 100.0,
            }
        ]
    )
    assert rows[0].alert is False
    assert abs(rows[0].bp - 10.0) < 1e-6


def test_integrity_summary():
    integ = summarize_integrity(
        truncated_bars=3,
        regime_payloads=[
            {"index_gate": {"US": {"warning": True, "state": "NORMAL"}, "KR": {"warning": False}}}
        ],
        fractional_events=2,
        ignored_events=1,
    )
    assert integ.truncated_bars_total == 3
    assert len(integ.index_gate_warnings) == 1
    assert integ.fractional_events == 2


def test_parity_override_vs_drift():
    live = [
        {"ticker": "AAA", "action": "NEW_ENTRY", "qty": 10},
        {"ticker": "BBB", "action": "SELL_HARD", "qty": 5},
    ]
    btm = [
        {"ticker": "AAA", "action": "NEW_ENTRY", "qty": 8},
        {"ticker": "CCC", "action": "NEW_ENTRY", "qty": 1},
    ]
    report = classify_parity_rows(live, btm, rejected=["CCC"])
    buckets = {r.ticker: r.bucket for r in report.rows}
    assert buckets["AAA"] == "INTENDED_OVERRIDE"  # qty buy diff
    assert buckets["BBB"] == "ENGINE_DRIFT"  # live-only
    assert buckets["CCC"] == "INTENDED_OVERRIDE"  # rejected
    assert report.status == "ENGINE_DRIFT"

    pass_report = classify_parity_rows(
        [{"ticker": "A", "action": "SELL_HARD", "qty": 1}],
        [{"ticker": "A", "action": "SELL_HARD", "qty": 1}],
    )
    assert pass_report.status == "PARITY PASS"
