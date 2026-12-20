"""Champion rule constants (v2.0.0 geometry; v6.1.0 T2 uses the same numbers).

Pure configuration only — no I/O, no network, no UI.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass(frozen=True)
class ChampionRules:
    """Frozen champion rule set used by the live execution cockpit."""

    # (a) HK exclusion from buys and breadth denominator
    exclude_markets: Tuple[str, ...] = (".HK",)
    # (b) post-trailing rebuy block
    no_rebuy_after_trailing: bool = True
    # (g) per-position cost cap: max(floor, equity * pct)
    max_position_cost_krw: Optional[float] = 9_000_000.0
    dynamic_cap_equity_pct: Optional[float] = 0.045
    # (f) dynamic budget as equity fraction + floors (high tier, mid tier)
    dynamic_budget_equity_pct: Optional[Tuple[float, float]] = (0.0040, 0.0027)
    dynamic_budget_floor_krw: Tuple[float, float] = (900_000.0, 600_000.0)
    # (c) trailing geometry
    trail_activation_pct: float = 0.10
    trail_drop_pct: float = 0.07
    trail_sell_fraction: float = 0.40
    # Hard stop / slot / liquidation (BTM StrategyEngine class attrs)
    hard_stop_pct: float = 0.12
    max_positions: int = 25
    new_entry_rank_limit: int = 20
    liquidation_days: int = 20
    liquidation_small_threshold_krw: float = 1_000_000.0
    liquidation_small_daily_krw: float = 200_000.0
    # (d) breadth regime brake
    regime_brake_mode: str = "breadth_trend"
    breadth_ma_short: int = 5
    breadth_ma_long: int = 60
    min_breadth_ratio_floor: float = 0.030
    min_breadth_count: int = 15
    # (e) per-market index gate
    market_index_gate: bool = True
    index_gate_smas: Tuple[int, int] = (50, 100)
    us_index_ticker: str = "VOO"
    kr_index_ticker: str = "102110.KS"
    # Ignored tickers (prefix / bare code match handled by callers)
    default_ignored_tickers: Tuple[str, ...] = ("2563",)

    # FMS tier cuts (BTM StrategyEngine parity; used by breadth / budgets)
    fms_cut_accum_high: float = 7.5
    fms_cut_accum_mid: float = 4.5
    fms_cut_exit: float = 1.5
