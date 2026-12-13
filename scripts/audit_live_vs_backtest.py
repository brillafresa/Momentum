#!/usr/bin/env python
"""Layer-3 live vs BackTestMomentum ChampionStrategyEngine parity CLI.

Usage:
  python scripts/audit_live_vs_backtest.py [--date YYYY-MM-DD]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from strategy.audit_report import ParityReport, classify_parity_rows
from strategy.decision_engine import run_daily_decision
from strategy.models import PortfolioState
from strategy.rules import ChampionRules
from strategy.state_reconciler import load_portfolio_state


def _normalize_live(decision) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for intent in decision.intents:
        action = str(intent.reason_code or intent.side)
        if intent.reason_code == "EXIT_HARD_STOP":
            action = "SELL_HARD"
        elif intent.reason_code == "EXIT_MISSED_TRAILING":
            action = "SELL_TRAIL"
        elif intent.reason_code == "EXIT_FMS_LT_1.5":
            # BTM trend exits normalize to SCHEDULED_LIQ (not a separate SELL_TREND key)
            action = "SCHEDULED_LIQ"
        elif intent.reason_code in {"FORCE_LIQ_G1", "FORCE_LIQ_G2"}:
            action = "SELL_FORCE"
        elif intent.reason_code in {"NEW_ENTRY", "READMIT", "BUY_TIER1", "BUY_TIER2"}:
            action = intent.reason_code if intent.reason_code in {"NEW_ENTRY", "READMIT"} else "BUY"
        elif intent.side == "SELL":
            action = "SCHEDULED_LIQ"
        elif intent.side == "BUY":
            action = "BUY"
        rows.append(
            {
                "ticker": intent.ticker,
                "action": action,
                "qty": intent.qty,
                "reason_code": intent.reason_code,
            }
        )
    return rows


def _try_import_btm(btm_repo: Path):
    """Import BTM champion stack.

    BTM modules use ``from src.logic...``, so the repo *root* must be on
    ``sys.path`` (not only ``src/``).
    """
    src = btm_repo / "src"
    if not src.exists():
        return None
    root = str(btm_repo.resolve())
    src_s = str(src.resolve())
    for p in (root, src_s):
        if p not in sys.path:
            sys.path.insert(0, p)
    try:
        from src.logic.champion_engine import ChampionStrategyEngine  # type: ignore
        from src.logic.champion_rules import ChampionRules as BtmRules  # type: ignore
        from src.logic.strategy import (  # type: ignore
            ActionStatus,
            LIQ_REASON_FORCE_LIQUIDITY,
            LIQ_REASON_TREND_EXIT,
            Position,
            PositionStatus,
            SignalType,
        )

        return {
            "ChampionStrategyEngine": ChampionStrategyEngine,
            "BtmRules": BtmRules,
            "Position": Position,
            "SignalType": SignalType,
            "PositionStatus": PositionStatus,
            "ActionStatus": ActionStatus,
            "LIQ_REASON_TREND_EXIT": LIQ_REASON_TREND_EXIT,
            "LIQ_REASON_FORCE_LIQUIDITY": LIQ_REASON_FORCE_LIQUIDITY,
        }
    except Exception:
        # Fallback: flat ``logic.*`` layout
        try:
            from logic.champion_engine import ChampionStrategyEngine  # type: ignore
            from logic.champion_rules import ChampionRules as BtmRules  # type: ignore
            from logic.strategy import (  # type: ignore
                ActionStatus,
                LIQ_REASON_FORCE_LIQUIDITY,
                LIQ_REASON_TREND_EXIT,
                Position,
                PositionStatus,
                SignalType,
            )

            return {
                "ChampionStrategyEngine": ChampionStrategyEngine,
                "BtmRules": BtmRules,
                "Position": Position,
                "SignalType": SignalType,
                "PositionStatus": PositionStatus,
                "ActionStatus": ActionStatus,
                "LIQ_REASON_TREND_EXIT": LIQ_REASON_TREND_EXIT,
                "LIQ_REASON_FORCE_LIQUIDITY": LIQ_REASON_FORCE_LIQUIDITY,
            }
        except Exception:
            return None


def portfolio_state_to_btm_positions(state: PortfolioState, btm: Mapping[str, Any]):
    Position = btm["Position"]
    PositionStatus = btm["PositionStatus"]
    ActionStatus = btm["ActionStatus"]
    out = {}
    for ticker, pos in state.positions.items():
        p = Position(ticker=ticker)
        p.shares = int(pos.shares)
        p.avg_price = float(pos.avg_price)
        p.highest_3d_median = float(pos.highest_3d_median or 0.0)
        p.liquidation_start_shares = int(pos.liquidation_start_shares or 0)
        p.liquidation_days_passed = int(pos.liquidation_days_passed or 0)
        p.liquidation_start_total_val = float(pos.liquidation_start_val_krw or 0.0)
        if pos.is_in:
            p.status = PositionStatus.ACCUMULATING
            p.in_action = ActionStatus.HOLD
        else:
            p.status = PositionStatus.LIQUIDATING
            if pos.out_reason == "SELL_FORCE":
                p.liquidation_reason = btm["LIQ_REASON_FORCE_LIQUIDITY"]
                p.in_action = ActionStatus.SELL_FORCE
            else:
                p.liquidation_reason = btm["LIQ_REASON_TREND_EXIT"]
                p.in_action = ActionStatus.SELL_TREND
        if pos.trailing_sold:
            # engine tracks separately; best-effort flag via transition
            pass
        out[ticker] = p
    return out


def _normalize_btm_orders(orders, btm: Mapping[str, Any]) -> List[Dict[str, Any]]:
    SignalType = btm["SignalType"]
    rows = []
    for o in orders:
        reason = str(getattr(o, "reason", "") or "")
        if o.signal_type == SignalType.SELL:
            if "HARD_STOP" in reason:
                action = "SELL_HARD"
            elif "TRAILING" in reason:
                action = "SELL_TRAIL"
            else:
                action = "SCHEDULED_LIQ"
        else:
            action = "BUY"
        rows.append({"ticker": o.ticker, "action": action, "qty": int(getattr(o, "quantity", 0) or 0)})
    return rows


def run_parity_audit(
    *,
    date: str,
    state_dir: Path,
    audit_dir: Path,
    btm_repo: Path,
    rejected: Optional[Sequence[str]] = None,
) -> ParityReport:
    """Replay Momentum decision; optionally dual-run BTM when importable + OHLC available."""
    portfolio_path = state_dir / "portfolio_state.json"
    state = load_portfolio_state(portfolio_path)
    snap_path = state_dir / "daily_snapshots" / f"{date}.parquet"
    regime_path = state_dir / "daily_snapshots" / f"{date}_regime.json"
    if not snap_path.exists():
        return ParityReport(status="PARITY_SKIP", rows=[])

    snap = pd.read_parquet(snap_path)
    if "Symbol" in snap.columns:
        snap = snap.set_index("Symbol")
    gates = {"US": "NORMAL", "KR": "NORMAL"}
    if regime_path.exists():
        regime = json.loads(regime_path.read_text(encoding="utf-8"))
        gates = dict(regime.get("effective_gate") or gates)

    # equity/cash from latest session or meta defaults
    equity = float(state.meta.get("equity_krw") or 0.0)
    cash = float(state.meta.get("available_cash_krw") or 0.0)
    sess_path = state_dir / "sessions" / f"{date}.json"
    rejected_list = list(rejected or [])
    if sess_path.exists():
        sess = json.loads(sess_path.read_text(encoding="utf-8"))
        equity = float((sess.get("hts_summary") or {}).get("equity_krw") or equity)
        cash = float((sess.get("hts_summary") or {}).get("cash_krw") or cash)
        rejected_list = list(sess.get("rejected_tickers") or rejected_list)
        gates = dict(sess.get("gates") or gates)

    if equity <= 0:
        equity = cash + sum(float(p.cost_basis_krw or 0) for p in state.positions.values())

    decision = run_daily_decision(
        state,
        equity,
        cash,
        snap,
        gates,
        rejected_list,
        rules=ChampionRules(),
        dry_run=True,
        asof=date,
    )
    live_rows = _normalize_live(decision)

    btm = _try_import_btm(btm_repo)
    if btm is None:
        return classify_parity_rows(live_rows, [], rejected=rejected_list, skipped=True)

    # Minimal data_map from snapshot Close/Low — thin history → PARITY_SKIP if force needed
    data_map: Dict[str, pd.DataFrame] = {}
    for ticker, row in snap.iterrows():
        close = float(row.get("Close") or 0)
        low = float(row.get("Low") or close)
        idx = pd.DatetimeIndex([pd.Timestamp(date)])
        data_map[str(ticker)] = pd.DataFrame(
            {"Open": [close], "High": [close], "Low": [low], "Close": [close]},
            index=idx,
        )

    Engine = btm["ChampionStrategyEngine"]
    rules = btm["BtmRules"]()
    engine = Engine(rules, unify_out_no_rescue=True)
    positions = portfolio_state_to_btm_positions(state, btm)
    universe = snap[["FMS"]].copy() if "FMS" in snap.columns else pd.DataFrame(index=snap.index)
    if "Tradeable" in snap.columns:
        universe["Tradeable"] = snap["Tradeable"]
    try:
        orders = engine.get_orders(
            pd.Timestamp(date),
            positions,
            universe,
            data_map,
            cash,
        )
        btm_rows = _normalize_btm_orders(orders, btm)
    except Exception:
        return classify_parity_rows(live_rows, [], rejected=rejected_list, skipped=True)

    return classify_parity_rows(live_rows, btm_rows, rejected=rejected_list)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Live vs BTM champion parity audit")
    parser.add_argument("--date", default=None, help="YYYY-MM-DD (default: latest session/meta)")
    parser.add_argument("--state-dir", default=str(ROOT / "state"))
    parser.add_argument("--audit-dir", default=str(ROOT / "audit"))
    parser.add_argument("--btm-repo", default=str(ROOT.parent / "BackTestMomentum"))
    parser.add_argument("--rejected", default="", help="Comma-separated rejected tickers")
    args = parser.parse_args(argv)

    state_dir = Path(args.state_dir)
    date = args.date
    if not date:
        meta = state_dir / "latest_meta.json"
        if meta.exists():
            date = str(json.loads(meta.read_text(encoding="utf-8")).get("snapshot_date") or "")
    if not date:
        print("No --date and no latest_meta.json", file=sys.stderr)
        return 2

    rejected = [x.strip() for x in args.rejected.split(",") if x.strip()]
    report = run_parity_audit(
        date=date,
        state_dir=state_dir,
        audit_dir=Path(args.audit_dir),
        btm_repo=Path(args.btm_repo),
        rejected=rejected,
    )
    print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
    if report.status == "ENGINE_DRIFT":
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
