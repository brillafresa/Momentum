"""v6.1.19 T2 daily decision engine (BTM Steps 1–5, no rescue).

Operates on ``PortfolioState`` + batch snapshot DataFrame. Never writes files.
Today's Low is checked only against the prior-session armed flag and HWM.
After that check, MED3 arming and T2 rearm update state for the next session.
After a confirmed trail, ``prev_hwm`` stores that day's fire HWM and rearm
requires a strict MED3 breakout. A completed bar already stored in ``last_trail_asof``
is not re-evaluated, even when a holiday advances market ``AsOf_Date``.
Open BUY reservations occupy IN slots. Force circulation runs at most once per
decision as-of unless a KR or US market as-of strictly advances.
When a SELL is issued against a live BUY reservation, the ticker is recorded in
``diagnostics["conflicting_buy_reservations"]`` without changing the SELL itself.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

from strategy.models import (
    BUY_PRICE_CAP_SLACK_KRW,
    MAX_FORCE_LIQ_PER_DAY,
    DecisionResult,
    OrderIntent,
    OrderUrgency,
    OutReason,
    PortfolioState,
    PositionState,
    ReasonCode,
    Side,
    SlotStatus,
)
from strategy.regime import RegimeState, effective_market_gate
from strategy.reservation_net import find_conflicting_buy_reservations, open_reservation_keys
from strategy.rules import ChampionRules
from strategy.trailing import (
    apply_confirmed_trail_fill,
    effective_post_entry_med3,
    refresh_trail_for_next_session,
    snapshot_bar_asof,
    snapshot_row_asof,
    trail_pre_session_armed,
    trail_session_already_evaluated,
)


def _finite(val: Any) -> Optional[float]:
    try:
        x = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(x):
        return None
    return x


def _coerce_tradeable(value: Any) -> bool:
    if value is None:
        return False
    try:
        if pd.isna(value):
            return False
    except (TypeError, ValueError):
        pass
    if isinstance(value, bool):
        return bool(value)
    if isinstance(value, (int, float)):
        if value != value:
            return False
        return bool(value)
    text = str(value).strip().lower()
    if text in {"", "nan", "none", "null"}:
        return False
    if text in {"1", "true", "t", "yes", "y"}:
        return True
    if text in {"0", "false", "f", "no", "n"}:
        return False
    return False


def _gate_name(g: Any) -> str:
    if isinstance(g, RegimeState):
        return g.name
    text = str(g or "NORMAL").upper()
    if text in {"NORMAL", "BRAKE_HALF", "BRAKE_ZERO", "HALF", "ZERO"}:
        if text == "HALF":
            return "BRAKE_HALF"
        if text == "ZERO":
            return "BRAKE_ZERO"
        return text
    return "NORMAL"


def _gate_scale(name: str) -> float:
    if name == "BRAKE_ZERO":
        return 0.0
    if name == "BRAKE_HALF":
        return 0.5
    return 1.0


def _is_excluded(ticker: str, rules: ChampionRules) -> bool:
    t = str(ticker).upper()
    return any(t.endswith(sfx.upper()) for sfx in (rules.exclude_markets or ()))


def _infer_market(ticker: str) -> str:
    t = str(ticker).upper()
    if t.endswith((".KS", ".KQ")):
        return "KR"
    if t.endswith(".HK"):
        return "HK"
    return "US"


def _row(snapshot: pd.DataFrame, ticker: str) -> Optional[pd.Series]:
    if snapshot is None or snapshot.empty:
        return None
    if ticker in snapshot.index:
        return snapshot.loc[ticker]
    if "Symbol" in snapshot.columns:
        hit = snapshot[snapshot["Symbol"].astype(str) == ticker]
        if not hit.empty:
            return hit.iloc[0]
    return None


def _close_krw(row: Optional[pd.Series], ticker: str) -> float:
    if row is None:
        return 0.0
    ck = _finite(row.get("Close_KRW"))
    if ck is not None and ck > 0:
        return ck
    close = _finite(row.get("Close")) or 0.0
    fx = _finite(row.get("FX_to_KRW"))
    if fx is not None and fx > 0:
        return close * fx
    if _infer_market(ticker) == "KR":
        return close
    return close


def _mark_krw(pos: PositionState, row: Optional[pd.Series]) -> float:
    return float(pos.shares) * _close_krw(row, pos.ticker)


def _effective_cap(equity: float, rules: ChampionRules) -> float:
    floor = float(rules.max_position_cost_krw or 9_000_000.0)
    pct = rules.dynamic_cap_equity_pct
    if pct is None:
        return floor
    return max(floor, float(equity) * float(pct))


def _base_tier_budget(
    fms: Optional[float],
    equity: float,
    gate_scale: float,
    rules: ChampionRules,
) -> float:
    if fms is None or fms < float(rules.fms_cut_exit):
        return 0.0
    high_floor, mid_floor = rules.dynamic_budget_floor_krw
    if rules.dynamic_budget_equity_pct is None:
        high_pct, mid_pct = 0.0, 0.0
    else:
        high_pct, mid_pct = rules.dynamic_budget_equity_pct
    if fms >= float(rules.fms_cut_accum_high):
        base = max(float(high_floor), equity * float(high_pct))
    elif fms >= float(rules.fms_cut_accum_mid):
        base = max(float(mid_floor), equity * float(mid_pct))
    else:
        return 0.0
    return base * float(gate_scale)


def _within_price_cap(close_krw: float, unclamped_tv: float) -> bool:
    if close_krw <= 0:
        return False
    return close_krw <= float(unclamped_tv) + float(BUY_PRICE_CAP_SLACK_KRW)


def _buy_qty(tv: float, close_krw: float, unclamped_tv: float) -> int:
    if close_krw <= 0:
        return 0
    qty = int(tv / close_krw)
    if qty >= 1:
        return qty
    # +90k one-share exception vs unclamped tier budget
    if _within_price_cap(close_krw, unclamped_tv):
        return 1
    return 0


def _trailing_sell_qty(shares: int, frac: float) -> int:
    if shares <= 0:
        return 0
    qty = max(1, int(math.ceil(shares * float(frac))))
    return min(shares, qty)


def _liq_daily_qty(
    pos: PositionState,
    rules: ChampionRules,
    *,
    days_passed: Optional[int] = None,
) -> int:
    start_val = float(pos.liquidation_start_val_krw or 0.0)
    start_shares = int(pos.liquidation_start_shares or pos.shares)
    if start_val <= float(rules.liquidation_small_threshold_krw):
        # residual < 200k → all; else value-target (planner uses target_value)
        return 0  # signal via target_value in intent
    days = int(rules.liquidation_days)
    daily = max(1, int(math.ceil(start_shares / float(days))))
    passed = int(pos.liquidation_days_passed) if days_passed is None else int(days_passed)
    if passed + 1 >= days:
        return int(pos.shares)
    return min(daily, int(pos.shares))


def _norm_asof(value: Any) -> str:
    """Return a comparable as-of stamp (YYYY-MM-DD prefix when present)."""
    text = str(value or "").strip()
    if len(text) >= 10 and text[4] in "-/.":
        return text[:10].replace("/", "-").replace(".", "-")
    return text


def _market_asof_for(
    pos: PositionState,
    ticker: str,
    market_asof: Optional[Mapping[str, Any]],
    asof: str,
) -> str:
    """Market as-of for liquidation pacing; falls back to the decision asof."""
    mkt = str(pos.market or _infer_market(ticker) or "").upper()
    if mkt not in {"KR", "US"}:
        mkt = _infer_market(ticker)
    if market_asof:
        raw = market_asof.get(mkt)
        if raw:
            return _norm_asof(raw)
    return _norm_asof(asof)


def _entry_placeholder(
    ticker: str,
    entry_date: str,
    market_asof: Optional[Mapping[str, Any]],
    cur_asof: str,
) -> PositionState:
    """IN placeholder for a new entry; closes up to ``entry_market_asof`` are pre-entry."""
    placeholder_pos = PositionState(
        ticker=ticker,
        market=_infer_market(ticker),
        slot_status=SlotStatus.IN.value,
        shares=0,
        avg_price=0.0,
        entry_date=entry_date,
        trailing_disarmed=False,
        post_entry_closes=[],
    )
    if market_asof is not None:
        placeholder_pos.entry_market_asof = (
            _market_asof_for(placeholder_pos, ticker, market_asof, cur_asof) or None
        )
    return placeholder_pos


def _meta_asof(meta: Mapping[str, Any], key: str) -> str:
    """Read a comparable as-of stamp from ledger meta; missing keys stay empty."""
    if not meta:
        return ""
    return _norm_asof(meta.get(key))


def _market_asof_pair(
    market_asof: Optional[Mapping[str, Any]],
    asof: str,
) -> Dict[str, str]:
    """KR/US market as-of stamps, falling back to the decision asof."""
    fallback = _norm_asof(asof)
    pair = {"KR": fallback, "US": fallback}
    if not market_asof:
        return pair
    for key in ("KR", "US"):
        raw = market_asof.get(key)
        if raw:
            pair[key] = _norm_asof(raw) or fallback
    return pair


def _last_market_asof_pair(meta: Mapping[str, Any], last_asof: str) -> Dict[str, str]:
    """Previous force-circulation market as-of; missing keys fall back to last asof."""
    fallback = _norm_asof(last_asof)
    raw = meta.get("force_circulation_last_market_asof") if meta else None
    pair = {"KR": fallback, "US": fallback}
    if isinstance(raw, Mapping):
        for key in ("KR", "US"):
            val = raw.get(key)
            if val:
                pair[key] = _norm_asof(val) or fallback
    return pair


def _force_circulation_skip_reason(
    *,
    cur_asof: str,
    meta: Mapping[str, Any],
    market_asof: Optional[Mapping[str, Any]],
) -> Optional[str]:
    """Return a skip reason when Step 4 must not run again.

    Empty ``cur_asof`` or a missing last force-circulation as-of does not block.
    ``cur_asof <= last`` blocks ``same_asof``. If the decision as-of advanced but
    neither KR nor US market as-of strictly increased, block ``stale_market_asof``.
    """
    cur = _norm_asof(cur_asof)
    last = _meta_asof(meta, "force_circulation_last_asof")
    if not cur or not last:
        return None
    if cur <= last:
        return "same_asof"
    current = _market_asof_pair(market_asof, cur)
    previous = _last_market_asof_pair(meta, last)
    kr_up = bool(current["KR"] and previous["KR"] and current["KR"] > previous["KR"])
    us_up = bool(current["US"] and previous["US"] and current["US"] > previous["US"])
    if not kr_up and not us_up:
        return "stale_market_asof"
    return None


def _restore_displaced_today(
    displaced_today: Set[str],
    *,
    meta: Mapping[str, Any],
    cur_asof: str,
    blocked: bool,
) -> None:
    """Keep same-day force-liquidated names out of READMIT."""
    cur = _norm_asof(cur_asof)
    displaced_asof = _meta_asof(meta, "force_displaced_asof")
    if not blocked and not (cur and displaced_asof and displaced_asof == cur):
        return
    raw = (meta or {}).get("force_displaced_tickers") or []
    if isinstance(raw, str):
        raw = [raw]
    for ticker in raw:
        text = str(ticker or "").strip()
        if text:
            displaced_today.add(text)


def _top20_rank(cand_fms: float, accum_fms: Mapping[str, float]) -> int:
    scores = sorted(list(accum_fms.values()) + [cand_fms], reverse=True)
    rank = 1
    for s in scores:
        if s > cand_fms:
            rank += 1
        else:
            break
    return rank


def run_daily_decision(
    state: PortfolioState,
    equity_krw: float,
    available_cash_krw: float,
    snapshot_df: pd.DataFrame,
    gates: Mapping[str, Any],
    rejected_tickers: Sequence[str],
    rules: Optional[ChampionRules] = None,
    *,
    dry_run: bool = True,
    asof: str = "",
    market_asof: Optional[Mapping[str, Any]] = None,
    reservation_market_asof: Optional[Mapping[str, Any]] = None,
    open_reservations: Optional[Sequence[Any]] = None,
) -> DecisionResult:
    """Run BTM Steps 1–5 and return intents + next_state (no disk I/O)."""
    rules = rules or ChampionRules()
    next_state = state.copy()
    if asof:
        next_state.asof = asof
    intents: List[OrderIntent] = []
    reason_by: Dict[str, str] = {}
    diagnostics: Dict[str, Any] = {
        "equity_krw": float(equity_krw),
        "available_cash_krw": float(available_cash_krw),
        "gates": {k: _gate_name(v) for k, v in dict(gates).items()},
    }

    rejected: Set[str] = {str(t) for t in rejected_tickers}
    blocked_from_buy: Set[str] = set()
    hard_stopped: Set[str] = set()
    trailing_fired: Set[str] = set()
    displaced_today: Set[str] = set()
    unclamped_tv: Dict[str, float] = {}
    cap = _effective_cap(float(equity_krw), rules)
    diagnostics["effective_cap_krw"] = cap

    cur_asof = _norm_asof(asof)
    res_market_asof = (
        reservation_market_asof if reservation_market_asof is not None else market_asof
    )
    reserved_sells: Set[str] = set()
    reserved_buys: Set[str] = set()
    if open_reservations:
        for ticker, side in open_reservation_keys(
            list(open_reservations),
            asof=cur_asof or None,
            market_asof=res_market_asof,
        ):
            if side == "SELL":
                reserved_sells.add(ticker)
            elif side == "BUY":
                reserved_buys.add(ticker)
    pending_entry_buys: List[str] = []
    for ticker in sorted(reserved_buys):
        if ticker in next_state.positions:
            continue
        if _is_excluded(ticker, rules):
            continue
        pending_entry_buys.append(ticker)
    pending_buy_set: Set[str] = set(pending_entry_buys)

    skip_reason = _force_circulation_skip_reason(
        cur_asof=cur_asof,
        meta=next_state.meta,
        market_asof=market_asof,
    )
    _restore_displaced_today(
        displaced_today,
        meta=next_state.meta,
        cur_asof=cur_asof,
        blocked=bool(skip_reason),
    )
    diagnostics["pending_entry_buys"] = list(pending_entry_buys)
    diagnostics["force_circulation_skipped_reason"] = skip_reason

    snap = snapshot_df
    if snap is not None and not snap.empty and snap.index.name is None and "Symbol" in snap.columns:
        # keep as-is; _row handles Symbol
        pass

    def gate_for(ticker: str) -> str:
        mkt = _infer_market(ticker)
        key = "KR" if mkt == "KR" else "US"
        return _gate_name(gates.get(key, gates.get(mkt, "NORMAL")))

    def fms_of(ticker: str) -> Optional[float]:
        row = _row(snap, ticker)
        if row is None:
            return None
        return _finite(row.get("FMS"))

    def tradeable_of(ticker: str) -> bool:
        row = _row(snap, ticker)
        if row is None:
            return False
        if "Tradeable" not in (row.index if hasattr(row, "index") else []):
            # series from loc may still have Tradeable
            try:
                return _coerce_tradeable(row["Tradeable"])
            except Exception:
                return True
        return _coerce_tradeable(row.get("Tradeable"))

    # ----- Step 1: hard stop + trailing -----
    for ticker, pos in list(next_state.positions.items()):
        if not pos.is_in and not pos.is_selling:
            continue
        if pos.shares <= 0:
            continue
        row = _row(snap, ticker)
        if row is None:
            continue
        close = _finite(row.get("Close"))
        low = _finite(row.get("Low"))
        med3 = _finite(row.get("MED3"))
        avg = float(pos.avg_price or 0.0)
        if avg <= 0 or close is None:
            continue

        hard_level = avg * (1.0 - float(rules.hard_stop_pct))
        if close <= hard_level:
            intents.append(
                OrderIntent(
                    ticker=ticker,
                    side=Side.SELL.value,
                    qty=int(pos.shares),
                    urgency=OrderUrgency.EMERGENCY.value,
                    reason_code=ReasonCode.EXIT_HARD_STOP.value,
                    market=pos.market or _infer_market(ticker),
                )
            )
            reason_by[ticker] = ReasonCode.EXIT_HARD_STOP.value
            hard_stopped.add(ticker)
            blocked_from_buy.add(ticker)
            # free IN slot same day
            del next_state.positions[ticker]
            continue

        # Trailing: fire on the prior-session armed flag and HWM only.
        # Prior-session armed means the ledger trailing_armed flag.
        # Today's MED3 arming / T2 rearm / HWM tracking wait until after this check.
        row_asof = snapshot_row_asof(row, pos, market_asof)
        bar_asof = snapshot_bar_asof(row)
        trail_asof = bar_asof or row_asof
        if trail_session_already_evaluated(pos, row_asof, bar_asof=bar_asof):
            # Same completed bar already committed: keep armed/HWM as-is.
            # Holiday AsOf advance with an unchanged Bar_Date is not a new bar.
            continue
        new_unarmed_no_close = (
            pos.post_entry_closes is not None
            and list(pos.post_entry_closes) == []
            and not trail_pre_session_armed(pos)
        )
        eff_med3 = med3
        if pos.post_entry_closes is not None:
            eff_med3 = effective_post_entry_med3(
                pos,
                med3,
                close=close,
                row_asof=trail_asof,
            )
        act_pct = float(rules.trail_activation_pct)
        drop_pct = float(rules.trail_drop_pct)
        # 직전 세션 무장 = 원장에 저장된 trailing_armed
        pre_armed = trail_pre_session_armed(pos)
        pre_hwm = float(pos.highest_3d_median or 0.0)
        if new_unarmed_no_close and eff_med3 is None:
            # New fill before the first completed close: skip fire and refresh.
            pos.trailing_armed = False
            continue
        fired_today = False
        if pre_armed and low is not None and pre_hwm > 0:
            fire_level = pre_hwm * (1.0 - drop_pct)
            if low <= fire_level + 1e-12:
                qty = _trailing_sell_qty(int(pos.shares), float(rules.trail_sell_fraction))
                intents.append(
                    OrderIntent(
                        ticker=ticker,
                        side=Side.SELL.value,
                        qty=qty,
                        urgency=OrderUrgency.EMERGENCY.value,
                        reason_code=ReasonCode.EXIT_MISSED_TRAILING.value,
                        market=pos.market or _infer_market(ticker),
                        note="trailing_stop",
                    )
                )
                reason_by[ticker] = ReasonCode.EXIT_MISSED_TRAILING.value
                blocked_from_buy.add(ticker)
                trailing_fired.add(ticker)
                fired_today = True
                if qty >= pos.shares:
                    hard_stopped.add(ticker)
                    del next_state.positions[ticker]
                    continue
                apply_confirmed_trail_fill(pos, pre_hwm, eff_med3)
                pos.shares = int(pos.shares) - qty
        # Next-session arming after the fire check. Same-day refill is not allowed.
        if ticker in next_state.positions and not fired_today:
            if eff_med3 is None:
                # Missing MED3: keep prior HWM and trailing_armed as-is.
                pass
            else:
                refresh_trail_for_next_session(
                    pos, med3=eff_med3, avg=avg, act_pct=act_pct
                )
        if ticker in next_state.positions and trail_asof:
            pos.last_trail_asof = trail_asof

    # ----- Step 2: trend exit + IN buy sizing -----
    buy_capital_needed = 0.0
    potential_buys: List[str] = []

    for ticker, pos in list(next_state.positions.items()):
        if ticker in hard_stopped or ticker in blocked_from_buy:
            continue
        if not pos.is_in:
            continue
        row = _row(snap, ticker)
        fms = fms_of(ticker)
        if fms is not None and fms < float(rules.fms_cut_exit):
            mark = _mark_krw(pos, row)
            pos.slot_status = SlotStatus.OUT.value
            pos.out_reason = OutReason.SELL_TREND.value
            pos.liquidation_start_date = next_state.asof or asof
            pos.liquidation_start_shares = int(pos.shares)
            pos.liquidation_start_val_krw = float(mark)
            pos.liquidation_days_passed = 0
            pos.last_liq_asof = None
            reason_by[ticker] = ReasonCode.EXIT_FMS_LT_1_5.value
            continue

        gname = gate_for(ticker)
        gscale = _gate_scale(gname)
        if pos.trailing_sold and rules.no_rebuy_after_trailing:
            reason_by[ticker] = ReasonCode.BLOCK_TRAILING_LOCK.value
            continue
        if not tradeable_of(ticker):
            reason_by.setdefault(ticker, ReasonCode.BLOCK_UNTRADEABLE.value)
            continue

        raw_tv = _base_tier_budget(fms, float(equity_krw), gscale, rules)
        if raw_tv <= 0:
            if gscale == 0.0:
                reason_by.setdefault(ticker, ReasonCode.BLOCK_REGIME.value)
            continue
        unclamped_tv[ticker] = raw_tv
        remaining = cap - float(pos.cost_basis_krw or 0.0)
        if remaining <= 0:
            reason_by[ticker] = ReasonCode.BLOCK_CAP.value
            continue
        tv = min(raw_tv, remaining)
        close_krw = _close_krw(row, ticker)
        if close_krw > remaining:
            reason_by[ticker] = ReasonCode.BLOCK_CAP.value
            continue
        if not _within_price_cap(close_krw, raw_tv):
            reason_by[ticker] = ReasonCode.BLOCK_PRICE_CAP.value
            continue
        qty = _buy_qty(tv, close_krw, raw_tv)
        if qty <= 0:
            reason_by[ticker] = ReasonCode.BLOCK_PRICE_CAP.value
            continue
        code = (
            ReasonCode.BUY_TIER1.value
            if (fms or 0) >= float(rules.fms_cut_accum_high)
            else ReasonCode.BUY_TIER2.value
        )
        potential_buys.append(ticker)
        buy_capital_needed += tv
        reason_by[ticker] = code
        # intents deferred to step 5

    # ----- Step 3: new entry / readmit -----
    new_buys: List[str] = []

    def accumulating_count() -> int:
        n = sum(
            1
            for t, p in next_state.positions.items()
            if p.is_in and t not in hard_stopped
        )
        return n + len(new_buys) + len(pending_entry_buys)

    def try_append_entries(exclude_extra: Optional[Set[str]] = None) -> None:
        nonlocal buy_capital_needed
        ban = (
            set(exclude_extra or ())
            | displaced_today
            | rejected
            | blocked_from_buy
            | hard_stopped
            | pending_buy_set
        )
        spots = int(rules.max_positions) - accumulating_count()
        if spots <= 0 or snap is None or snap.empty or "FMS" not in snap.columns:
            return
        # build accum fms map
        accum_fms: Dict[str, float] = {}
        for t, p in next_state.positions.items():
            if p.is_in and t not in hard_stopped:
                fv = fms_of(t)
                accum_fms[t] = float(fv) if fv is not None else float("-inf")
        for t in new_buys:
            fv = fms_of(t)
            accum_fms[t] = float(fv) if fv is not None else float("-inf")
        for t in pending_entry_buys:
            fv = fms_of(t)
            accum_fms[t] = float(fv) if fv is not None else float("-inf")

        ordered = snap.sort_values("FMS", ascending=False)
        for cand in ordered.index.tolist():
            if spots <= 0:
                break
            cand = str(cand)
            if cand in rejected:
                reason_by[cand] = ReasonCode.HUMAN_REJECTED.value
                continue
            if cand in ban or cand in accum_fms:
                continue
            if _is_excluded(cand, rules):
                continue
            # existing OUT selling → readmit path
            is_readmit = False
            if cand in next_state.positions:
                held = next_state.positions[cand]
                if held.is_selling:
                    is_readmit = True
                else:
                    continue

            fv = fms_of(cand)
            if fv is None or fv < float(rules.fms_cut_accum_mid):
                continue
            if not tradeable_of(cand):
                reason_by[cand] = ReasonCode.BLOCK_UNTRADEABLE.value
                continue
            if gate_for(cand) != "NORMAL":
                reason_by[cand] = ReasonCode.BLOCK_REGIME.value
                continue
            if _top20_rank(float(fv), accum_fms) > int(rules.new_entry_rank_limit):
                continue
            gscale = 1.0  # entry requires NORMAL
            raw_tv = _base_tier_budget(fv, float(equity_krw), gscale, rules)
            if raw_tv <= 0:
                continue
            unclamped_tv[cand] = raw_tv
            # new entry has zero cost
            cost = 0.0
            if is_readmit:
                cost = float(next_state.positions[cand].cost_basis_krw or 0.0)
            remaining = cap - cost
            if remaining <= 0:
                continue
            tv = min(raw_tv, remaining)
            row = _row(snap, cand)
            close_krw = _close_krw(row, cand)
            if close_krw > remaining or not _within_price_cap(close_krw, raw_tv):
                reason_by[cand] = ReasonCode.BLOCK_PRICE_CAP.value
                continue
            if is_readmit:
                held = next_state.positions[cand]
                held.slot_status = SlotStatus.IN.value
                held.out_reason = None
                held.liquidation_start_date = None
                held.liquidation_start_shares = 0
                held.liquidation_start_val_krw = 0.0
                held.liquidation_days_passed = 0
                held.last_liq_asof = None
                if cand not in potential_buys:
                    potential_buys.append(cand)
                reason_by[cand] = ReasonCode.READMIT.value
            else:
                new_buys.append(cand)
                reason_by[cand] = ReasonCode.NEW_ENTRY.value
            buy_capital_needed += tv
            accum_fms[cand] = float(fv)
            spots -= 1

    try_append_entries()

    # ----- Step 4: force circulation -----
    def projected_cash() -> float:
        cash = float(available_cash_krw)
        for t, p in next_state.positions.items():
            if t in hard_stopped:
                continue
            if not p.is_selling:
                continue
            row = _row(snap, t)
            curr = _mark_krw(p, row)
            start_val = float(p.liquidation_start_val_krw or curr)
            if start_val <= float(rules.liquidation_small_threshold_krw):
                small = float(rules.liquidation_small_daily_krw)
                cash += curr if curr < small else small
            else:
                dq = _liq_daily_qty(p, rules)
                px = _close_krw(row, t)
                cash += dq * px
        # emergency sells already removed from state; add their proceeds approx via intents
        for it in intents:
            if it.side == Side.SELL.value and it.urgency == OrderUrgency.EMERGENCY.value:
                row = _row(snap, it.ticker)
                px = _close_krw(row, it.ticker)
                cash += it.qty * px
        return cash

    def need_force() -> bool:
        return projected_cash() < buy_capital_needed or accumulating_count() >= int(
            rules.max_positions
        )

    if skip_reason:
        # Same-day or stale market as-of: keep today's displaced names, skip Step 4.
        pass
    elif need_force():
        cand_info = []
        for ticker, pos in next_state.positions.items():
            if not pos.is_in or ticker in hard_stopped or ticker in blocked_from_buy:
                continue
            row = _row(snap, ticker)
            if row is None:
                continue
            close = _finite(row.get("Close"))
            if close is None:
                continue
            ema50 = _finite(row.get("EMA50"))
            ema20 = _finite(row.get("EMA20"))
            r1m = _finite(row.get("R_1M"))
            if r1m is None:
                r1m = 0.0
            fv = fms_of(ticker)
            cand_info.append(
                {
                    "ticker": ticker,
                    "price": close,
                    "ema50": ema50,
                    "ema20": ema20,
                    "r1m": r1m,
                    "fms": fv if fv is not None else float("nan"),
                    "tradeable": tradeable_of(ticker),
                    "mark": _mark_krw(pos, row),
                }
            )

        liquidated = 0

        def force_liq(c: dict, code: str) -> None:
            nonlocal liquidated, buy_capital_needed
            tick = c["ticker"]
            p = next_state.positions.get(tick)
            if p is None or not p.is_in:
                return
            p.slot_status = SlotStatus.OUT.value
            p.out_reason = OutReason.SELL_FORCE.value
            p.liquidation_start_date = next_state.asof or asof
            p.liquidation_start_shares = int(p.shares)
            p.liquidation_start_val_krw = float(c["mark"])
            p.liquidation_days_passed = 0
            p.last_liq_asof = None
            displaced_today.add(tick)
            if tick in potential_buys:
                potential_buys.remove(tick)
                buy_capital_needed -= unclamped_tv.get(tick, 0.0)
            reason_by[tick] = code
            liquidated += 1

        # Group 1
        g1 = []
        for c in cand_info:
            if c["ema50"] is None or c["ema20"] is None:
                continue
            mid = (c["ema50"] + c["ema20"]) / 2.0
            if (not c["tradeable"]) and c["price"] > mid:
                continue
            if c["price"] < mid:
                g1.append(c)
        g1.sort(key=lambda x: x["r1m"])
        for c in g1:
            if not need_force() or liquidated >= MAX_FORCE_LIQ_PER_DAY:
                break
            force_liq(c, ReasonCode.FORCE_LIQ_G1.value)

        # Group 2
        if need_force() and liquidated < MAX_FORCE_LIQ_PER_DAY:
            accum = [
                t
                for t, p in next_state.positions.items()
                if p.is_in and t not in hard_stopped
            ]
            cohort = [
                float(v)
                for t in accum
                if (v := fms_of(t)) is not None
            ]
            median = float(np.median(cohort)) if cohort else float("-inf")
            g2 = []
            for t in sorted(accum):
                if t in blocked_from_buy:
                    continue
                fv = fms_of(t)
                if fv is None or fv >= median:
                    continue
                row = _row(snap, t)
                g2.append(
                    {
                        "ticker": t,
                        "price": _finite(row.get("Close")) if row is not None else 0.0,
                        "mark": _mark_krw(next_state.positions[t], row),
                    }
                )
            g2.sort(key=lambda x: (x["mark"], x["ticker"]))
            for c in g2:
                if not need_force() or liquidated >= MAX_FORCE_LIQ_PER_DAY:
                    break
                force_liq(c, ReasonCode.FORCE_LIQ_G2.value)

        # entry2 excluding displaced/rejected
        try_append_entries(exclude_extra=displaced_today | rejected)
        if liquidated > 0 and cur_asof:
            next_state.meta["force_circulation_last_asof"] = cur_asof
            next_state.meta["force_circulation_last_market_asof"] = _market_asof_pair(
                market_asof, cur_asof
            )
            next_state.meta["force_displaced_asof"] = cur_asof
            next_state.meta["force_displaced_tickers"] = sorted(displaced_today)

    # ----- Step 5: emit scheduled liq sells + buys -----
    for ticker, pos in list(next_state.positions.items()):
        if ticker in hard_stopped:
            continue
        if not pos.is_selling:
            continue
        mkt_asof = _market_asof_for(pos, ticker, market_asof, asof)
        last_asof = _norm_asof(pos.last_liq_asof)
        same_or_stale_asof = bool(mkt_asof and last_asof and mkt_asof <= last_asof)
        row = _row(snap, ticker)
        curr = _mark_krw(pos, row)
        start_val = float(pos.liquidation_start_val_krw or curr)
        qty = 0
        target_value = None
        if start_val <= float(rules.liquidation_small_threshold_krw):
            small = float(rules.liquidation_small_daily_krw)
            if curr < small:
                qty = int(pos.shares)
            else:
                qty = 0
                target_value = small
        else:
            days_for_qty = int(pos.liquidation_days_passed)
            if same_or_stale_asof:
                # Same-day recall must not jump from a counted slice to day-20 remainder.
                days_for_qty = max(0, days_for_qty - 1)
            qty = _liq_daily_qty(pos, rules, days_passed=days_for_qty)
        code = (
            ReasonCode.FORCE_LIQ_G1.value
            if pos.out_reason == OutReason.SELL_FORCE.value
            and reason_by.get(ticker, "").startswith("FORCE")
            else (
                ReasonCode.EXIT_FMS_LT_1_5.value
                if pos.out_reason == OutReason.SELL_TREND.value
                else ReasonCode.SCHEDULED_LIQ.value
            )
        )
        if reason_by.get(ticker) in {
            ReasonCode.FORCE_LIQ_G1.value,
            ReasonCode.FORCE_LIQ_G2.value,
            ReasonCode.EXIT_FMS_LT_1_5.value,
        }:
            code = reason_by[ticker]
        else:
            reason_by[ticker] = ReasonCode.SCHEDULED_LIQ.value
            code = ReasonCode.SCHEDULED_LIQ.value
        if qty > 0 or target_value is not None:
            intents.append(
                OrderIntent(
                    ticker=ticker,
                    side=Side.SELL.value,
                    qty=int(qty),
                    urgency=OrderUrgency.SCHEDULED.value,
                    reason_code=code,
                    target_value_krw=target_value,
                    market=pos.market or _infer_market(ticker),
                )
            )
            reserved_live = ticker in reserved_sells
            if reserved_live:
                # Live 0632/9453 SELL: keep days and last_liq_asof unchanged.
                pass
            elif same_or_stale_asof:
                # Market as-of did not advance past the last counted liquidation day.
                pass
            else:
                pos.liquidation_days_passed = int(pos.liquidation_days_passed) + 1
                if mkt_asof:
                    pos.last_liq_asof = mkt_asof

    # Unfilled placeholders carried over: move the pre-entry cutoff forward.
    if market_asof is not None:
        for ticker, pos in next_state.positions.items():
            if int(pos.shares or 0) > 0:
                continue
            current = _market_asof_for(pos, ticker, market_asof, cur_asof)
            previous = _norm_asof(pos.entry_market_asof)
            if current and (not previous or current > previous):
                pos.entry_market_asof = current
            if pos.post_entry_closes is None:
                pos.post_entry_closes = []

    seen_buy: Set[str] = set()
    for ticker in potential_buys + new_buys:
        if ticker in seen_buy or ticker in blocked_from_buy or ticker in hard_stopped:
            continue
        seen_buy.add(ticker)
        if ticker in next_state.positions and next_state.positions[ticker].is_selling:
            continue
        row = _row(snap, ticker)
        close_krw = _close_krw(row, ticker)
        raw_tv = unclamped_tv.get(ticker)
        if raw_tv is None:
            fv = fms_of(ticker)
            raw_tv = _base_tier_budget(fv, float(equity_krw), _gate_scale(gate_for(ticker)), rules)
            unclamped_tv[ticker] = raw_tv
        cost = float(next_state.positions[ticker].cost_basis_krw) if ticker in next_state.positions else 0.0
        remaining = cap - cost
        tv = min(raw_tv, remaining) if remaining > 0 else 0.0
        if tv <= 0:
            continue
        qty = _buy_qty(tv, close_krw, raw_tv)
        if qty <= 0:
            continue
        code = reason_by.get(ticker, ReasonCode.NEW_ENTRY.value)
        intents.append(
            OrderIntent(
                ticker=ticker,
                side=Side.BUY.value,
                qty=qty,
                urgency=OrderUrgency.SCHEDULED.value,
                reason_code=code,
                limit_price=close_krw if _infer_market(ticker) == "KR" else None,
                target_value_krw=tv,
                market=_infer_market(ticker),
            )
        )
        # seed new entries into next_state as IN placeholders (shares unchanged until fill)
        if ticker not in next_state.positions:
            next_state.positions[ticker] = _entry_placeholder(
                ticker, next_state.asof or asof, market_asof, cur_asof
            )

    # Unfilled reserved buys keep an IN placeholder so they occupy a slot overnight.
    for ticker in pending_entry_buys:
        if ticker not in next_state.positions:
            next_state.positions[ticker] = _entry_placeholder(
                ticker, next_state.asof or asof, market_asof, cur_asof
            )

    # HOLD defaults
    for ticker, pos in next_state.positions.items():
        if ticker not in reason_by and pos.is_in:
            reason_by[ticker] = ReasonCode.HOLD.value

    diagnostics["buy_capital_needed"] = buy_capital_needed
    diagnostics["new_buys"] = list(new_buys)
    diagnostics["potential_buys"] = list(potential_buys)
    diagnostics["displaced_today"] = sorted(displaced_today)
    diagnostics["hard_stopped"] = sorted(hard_stopped)
    diagnostics["pending_entry_buys"] = list(pending_entry_buys)
    diagnostics["force_circulation_skipped_reason"] = skip_reason
    sell_intents = [it for it in intents if str(it.side).upper() == Side.SELL.value]
    conflict_rows = find_conflicting_buy_reservations(
        sell_intents,
        list(open_reservations or []),
        asof=cur_asof or None,
        market_asof=res_market_asof,
    )
    seen_conflict: Set[str] = set()
    conflict_tickers: List[str] = []
    for row in conflict_rows:
        ticker = str(row.get("ticker") or "").strip()
        if ticker and ticker not in seen_conflict:
            seen_conflict.add(ticker)
            conflict_tickers.append(ticker)
    diagnostics["conflicting_buy_reservations"] = conflict_tickers

    return DecisionResult(
        intents=intents,
        next_state=next_state,
        reason_by_ticker=reason_by,
        diagnostics=diagnostics,
        dry_run=bool(dry_run),
    )
