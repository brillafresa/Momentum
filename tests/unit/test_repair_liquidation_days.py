"""Repair script: dry-run writes nothing; --apply backs up then writes."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

from strategy.models import PortfolioState, PositionState, SlotStatus
from strategy.state_reconciler import load_portfolio_state, save_portfolio_state

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "repair_liquidation_days.py"


def _load_mod():
    spec = importlib.util.spec_from_file_location("repair_liquidation_days", SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _write_ops(ops_dir: Path, records: list) -> None:
    ops_dir.mkdir(parents=True, exist_ok=True)
    path = ops_dir / "2026-12.jsonl"
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records),
        encoding="utf-8",
    )


def _commit(date: str, run_id: int, ticker: str, shares: int) -> dict:
    return {
        "event": "commit",
        "date": date,
        "run_id": run_id,
        "portfolio_pre": {
            "positions": [{"ticker": ticker, "shares": shares, "slot": "OUT"}]
        },
    }


def test_repair_dry_run_writes_nothing(tmp_path: Path, capsys):
    mod = _load_mod()
    state_path = tmp_path / "portfolio_state.json"
    ops_dir = tmp_path / "ops_performance"
    state = PortfolioState(
        asof="2026-12-25",
        positions={
            "JEPI": PositionState(
                ticker="JEPI",
                name="JEPI",
                market="US",
                slot_status=SlotStatus.OUT.value,
                out_reason="SELL_TREND",
                shares=105,
                liquidation_start_date="2026-12-15",
                liquidation_start_shares=185,
                liquidation_start_val_krw=13_414_415.0,
                liquidation_days_passed=22,
            )
        },
    )
    save_portfolio_state(state, state_path)
    before = state_path.read_bytes()
    # 185 → 175 → ... eight decrease days ending at 105
    shares = 185
    records = []
    dates = [
        "2026-12-16",
        "2026-12-17",
        "2026-12-18",
        "2026-12-19",
        "2026-12-22",
        "2026-12-23",
        "2026-12-24",
        "2026-12-25",
    ]
    records.append(_commit("2026-12-15", 1, "JEPI", 185))
    for i, day in enumerate(dates, start=1):
        shares = 185 - 10 * i
        records.append(_commit(day, 1, "JEPI", shares))
        records.append(_commit(day, 2, "JEPI", shares))  # same-day recommit
    _write_ops(ops_dir, records)
    rc = mod.main(
        ["--state", str(state_path), "--ops-dir", str(ops_dir), "--dry-run"]
    )
    assert rc == 0
    assert state_path.read_bytes() == before
    assert list(tmp_path.glob("*.bak")) == []
    out = capsys.readouterr().out
    assert "JEPI" in out
    assert "dry-run: wrote nothing" in out
    loaded = load_portfolio_state(state_path)
    assert loaded.positions["JEPI"].liquidation_days_passed == 22
    rows = mod.scan_out_positions(loaded, ops_dir)
    assert rows[0].estimated_days == 8
    assert rows[0].daily_slice == 10
    assert rows[0].sold_shares == 80
    assert rows[0].last_liq_asof_to_set is None
    assert rows[0].prior_fill_date == "2026-12-25"


def test_repair_apply_backs_up_and_writes(tmp_path: Path):
    mod = _load_mod()
    state_path = tmp_path / "portfolio_state.json"
    ops_dir = tmp_path / "ops_performance"
    state = PortfolioState(
        asof="2026-12-25",
        positions={
            "JEPI": PositionState(
                ticker="JEPI",
                name="JEPI",
                market="US",
                slot_status=SlotStatus.OUT.value,
                out_reason="SELL_TREND",
                shares=105,
                liquidation_start_date="2026-12-15",
                liquidation_start_shares=185,
                liquidation_start_val_krw=13_414_415.0,
                liquidation_days_passed=22,
            ),
            "STOK": PositionState(
                ticker="STOK",
                name="STOK",
                market="US",
                slot_status=SlotStatus.OUT.value,
                out_reason="SELL_TREND",
                shares=7,
                liquidation_start_date="2026-12-20",
                liquidation_start_shares=9,
                liquidation_start_val_krw=397_331.0,
                liquidation_days_passed=3,
            ),
        },
    )
    save_portfolio_state(state, state_path)
    _write_ops(
        ops_dir,
        [
            _commit("2026-12-15", 1, "JEPI", 185),
            _commit("2026-12-16", 1, "JEPI", 175),
            _commit("2026-12-20", 1, "STOK", 9),
            _commit("2026-12-21", 1, "STOK", 8),
            _commit("2026-12-22", 1, "STOK", 7),
        ],
    )
    rc = mod.main(
        [
            "--state",
            str(state_path),
            "--ops-dir",
            str(ops_dir),
            "--apply",
            "--set-last-asof",
            "2026-12-24",
        ]
    )
    assert rc == 0
    baks = list(tmp_path.glob("portfolio_state.json.*.bak"))
    assert len(baks) == 1
    original = load_portfolio_state(baks[0])
    assert original.positions["JEPI"].liquidation_days_passed == 22
    loaded = load_portfolio_state(state_path)
    # Large names use round((start-current)/daily_slice): (185-105)/10 = 8.
    assert loaded.positions["JEPI"].liquidation_days_passed == 8
    assert loaded.positions["JEPI"].last_liq_asof == "2026-12-24"
    assert loaded.positions["STOK"].liquidation_days_passed == 2
    assert loaded.positions["STOK"].last_liq_asof == "2026-12-24"


def test_small_name_clamps_ops_decrease_days(tmp_path: Path):
    mod = _load_mod()
    estimated, daily, share_days, warning = mod.estimate_days(
        start_val_krw=397_331.0,
        start_shares=9,
        current_shares=1,
        ops_decrease_days=25,
    )
    assert daily == 0
    assert share_days is None
    assert estimated == 19
    assert warning == ""
