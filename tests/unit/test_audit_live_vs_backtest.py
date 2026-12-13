"""Mock parity classification for live-vs-backtest (no BTM required)."""

from __future__ import annotations

from strategy.audit_report import classify_parity_rows


def test_intended_override_human_reject():
    live = [{"ticker": "TOP", "action": "NEW_ENTRY", "qty": 1, "reason_code": "HUMAN_REJECTED"}]
    # live-only with reject set
    report = classify_parity_rows(
        [{"ticker": "NXT", "action": "NEW_ENTRY", "qty": 2}],
        [{"ticker": "TOP", "action": "NEW_ENTRY", "qty": 2}, {"ticker": "NXT", "action": "NEW_ENTRY", "qty": 2}],
        rejected=["TOP"],
    )
    by = {r.ticker: r.bucket for r in report.rows}
    assert by["TOP"] == "INTENDED_OVERRIDE"
    assert by.get("NXT") == "MATCH"
    assert report.status == "PARITY PASS"


def test_engine_drift_on_hard_stop_mismatch():
    report = classify_parity_rows(
        [{"ticker": "AAA", "action": "SELL_HARD", "qty": 10}],
        [{"ticker": "AAA", "action": "SELL_TREND", "qty": 10}],
    )
    # Different action keys → live-only + btm-only both DRIFT
    assert report.status == "ENGINE_DRIFT"
    assert any(r.bucket == "ENGINE_DRIFT" for r in report.rows)


def test_parity_skip():
    report = classify_parity_rows([], [], skipped=True)
    assert report.status == "PARITY_SKIP"
