"""Pure v6.1.0 T2 champion strategy helpers (no network / UI imports)."""

from strategy.audit_logger import append_trace, archive_inputs, write_decision_trace
from strategy.audit_report import build_ops_dashboard, classify_parity_rows
from strategy.completed_bars import CompletedBarsResult, truncate_incomplete_bars
from strategy.decision_engine import run_daily_decision
from strategy.hts_parser import HtsPaths, load_name_symbol_map, parse_hts_bundle
from strategy.models import (
    BUY_PRICE_CAP_SLACK_KRW,
    DecisionResult,
    ExecutionPlan,
    HtsParseResult,
    OrderIntent,
    PortfolioState,
    PositionState,
    ReasonCode,
    VerifyResult,
)
from strategy.order_planner import build_execution_plan, round_krx_tick
from strategy.regime import (
    BreadthTrendResult,
    IndexGateResult,
    RegimeState,
    compute_breadth_snapshot,
    effective_market_gate,
    evaluate_breadth_trend,
    evaluate_index_gate,
)
from strategy.rules import ChampionRules
from strategy.state_reconciler import holdings_from_parse, reconcile_state
from strategy.verifier import verify_execution

__all__ = [
    "BUY_PRICE_CAP_SLACK_KRW",
    "BreadthTrendResult",
    "ChampionRules",
    "CompletedBarsResult",
    "DecisionResult",
    "ExecutionPlan",
    "HtsParseResult",
    "HtsPaths",
    "IndexGateResult",
    "OrderIntent",
    "PortfolioState",
    "PositionState",
    "ReasonCode",
    "RegimeState",
    "VerifyResult",
    "append_trace",
    "archive_inputs",
    "build_ops_dashboard",
    "build_execution_plan",
    "classify_parity_rows",
    "compute_breadth_snapshot",
    "effective_market_gate",
    "evaluate_breadth_trend",
    "evaluate_index_gate",
    "holdings_from_parse",
    "load_name_symbol_map",
    "parse_hts_bundle",
    "reconcile_state",
    "round_krx_tick",
    "run_daily_decision",
    "truncate_incomplete_bars",
    "verify_execution",
    "write_decision_trace",
]
