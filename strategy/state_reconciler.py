"""Physical 0621 holdings ↔ portfolio ledger reconciliation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Union

import pandas as pd

from strategy.models import PortfolioState, PositionState, SlotStatus
from strategy.rules import ChampionRules
from strategy.trailing import (
    apply_confirmed_trail_fill,
    effective_post_entry_med3,
    is_trail_armed,
    refresh_trail_after_hold,
    snapshot_row_asof,
    t2_legacy_locked,
    track_hwm_from_med3,
    settle_unfilled_trail_lock,
    trail_can_fire,
    trail_pre_session_armed,
)

PathLike = Union[str, Path]


def default_state_path(state_dir: PathLike, filename: str = "portfolio_state.json") -> Path:
    return Path(state_dir) / filename


def load_portfolio_state(path: PathLike) -> PortfolioState:
    p = Path(path)
    if not p.exists():
        return PortfolioState()
    with p.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)
    return PortfolioState.from_dict(raw)


def save_portfolio_state(state: PortfolioState, path: PathLike) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as fh:
        json.dump(state.to_dict(), fh, ensure_ascii=False, indent=2)


def _snapshot_row(snapshot: Optional[pd.DataFrame], ticker: str) -> Optional[pd.Series]:
    if snapshot is None or snapshot.empty:
        return None
    if ticker in snapshot.index:
        return snapshot.loc[ticker]
    # Symbol column fallback
    if "Symbol" in snapshot.columns:
        hit = snapshot[snapshot["Symbol"].astype(str) == ticker]
        if not hit.empty:
            return hit.iloc[0]
    return None


def _finite(val: Any, default: float = 0.0) -> float:
    try:
        x = float(val)
    except (TypeError, ValueError):
        return default
    if x != x:  # NaN
        return default
    return x


def _med3_or_close(row: Optional[pd.Series], close_fallback: float) -> float:
    if row is None:
        return float(close_fallback)
    med = _finite(row.get("MED3") if hasattr(row, "get") else None, default=float("nan"))
    if med == med and med > 0:
        return med
    close = _finite(row.get("Close") if hasattr(row, "get") else None, default=float("nan"))
    if close == close and close > 0:
        return close
    return float(close_fallback)


def _infer_market(ticker: str) -> str:
    t = str(ticker).upper()
    if t.endswith((".KS", ".KQ")):
        return "KR"
    if t.endswith(".HK"):
        return "HK"
    return "US"


def _effective_med3(
    pos: PositionState,
    row: Optional[pd.Series],
    snapshot_med3: float,
    market_asof: Optional[Mapping[str, Any]],
) -> Optional[float]:
    """Snapshot MED3 for legacy holdings; post-entry MED3 for new fills."""
    if pos.post_entry_closes is None:
        return snapshot_med3
    close = row.get("Close") if row is not None else None
    return effective_post_entry_med3(
        pos,
        snapshot_med3,
        close=close,
        row_asof=snapshot_row_asof(row, pos, market_asof),
    )


def _intent_ticker_reason(raw: Any) -> tuple:
    """Return ``(ticker, reason_code)`` from an intent object or dict."""
    if raw is None:
        return "", ""
    if isinstance(raw, Mapping):
        return str(raw.get("ticker") or ""), str(raw.get("reason_code") or "")
    return str(getattr(raw, "ticker", "") or ""), str(getattr(raw, "reason_code", "") or "")


def committed_plan_has_missed_trailing(committed_plan: Any, ticker: str) -> bool:
    """True when the last committed instruction named ``EXIT_MISSED_TRAILING``."""
    if committed_plan is None or not ticker:
        return False
    want = str(ticker)
    reasons = None
    sells = None
    if isinstance(committed_plan, Mapping):
        reasons = committed_plan.get("reason_by_ticker")
        sells = committed_plan.get("emergency_sells")
        if reasons is None and sells is None and want in committed_plan:
            reasons = committed_plan
    else:
        reasons = getattr(committed_plan, "reason_by_ticker", None)
        sells = getattr(committed_plan, "emergency_sells", None)
    if isinstance(reasons, Mapping) and str(reasons.get(want) or "") == "EXIT_MISSED_TRAILING":
        return True
    for raw in list(sells or []):
        hit, reason = _intent_ticker_reason(raw)
        if hit == want and reason == "EXIT_MISSED_TRAILING":
            return True
    return False


def _watch_order_tickers(orders: Optional[Sequence[Any]]) -> set:
    """Tickers present on 8570/9380 watch-order rows or plain ticker strings."""
    out = set()
    for item in list(orders or []):
        if isinstance(item, Mapping):
            ticker = str(item.get("ticker") or "")
        elif hasattr(item, "ticker"):
            ticker = str(getattr(item, "ticker") or "")
        else:
            ticker = str(item or "")
        if ticker:
            out.add(ticker)
    return out


def watch_order_filled_and_gone(
    ticker: str,
    *,
    market: str,
    prior_auto_orders: Optional[Sequence[Any]],
    current_auto_orders: Optional[Sequence[Any]],
    current_watch_markets: Optional[Iterable[str]] = None,
) -> bool:
    """True when a prior 8570/9380 watch existed and the current file dropped it.

    ``current_watch_markets`` limits the check to KR/US files that were actually
    uploaded this round. A missing slot is not treated as a vanished watch.
    """
    if not ticker or prior_auto_orders is None or current_auto_orders is None:
        return False
    if current_watch_markets is not None:
        loaded = {str(m).upper() for m in current_watch_markets}
        mkt = str(market or _infer_market(ticker)).upper()
        if mkt not in loaded:
            return False
    prior = _watch_order_tickers(prior_auto_orders)
    current = _watch_order_tickers(current_auto_orders)
    return str(ticker) in prior and str(ticker) not in current


def share_drop_has_trail_fill_evidence(
    ticker: str,
    *,
    market: str = "",
    committed_plan: Any = None,
    prior_auto_orders: Optional[Sequence[Any]] = None,
    current_auto_orders: Optional[Sequence[Any]] = None,
    current_watch_markets: Optional[Iterable[str]] = None,
) -> bool:
    """Confirm a same-day share drop as a trail fill only with hard evidence."""
    if committed_plan_has_missed_trailing(committed_plan, ticker):
        return True
    return watch_order_filled_and_gone(
        ticker,
        market=market,
        prior_auto_orders=prior_auto_orders,
        current_auto_orders=current_auto_orders,
        current_watch_markets=current_watch_markets,
    )


def reconcile_state(
    *,
    on_share_holdings: Mapping[str, Mapping[str, Any]],
    prior_state: PortfolioState,
    snapshot: Optional[pd.DataFrame] = None,
    prior_snapshot: Optional[pd.DataFrame] = None,
    rules: Optional[ChampionRules] = None,
    asof: str = "",
    market_asof: Optional[Mapping[str, Any]] = None,
    defer_hwm_raise: bool = False,
    share_drop_confirms_trail: bool = False,
    committed_plan: Any = None,
    prior_auto_orders: Optional[Sequence[Any]] = None,
    current_auto_orders: Optional[Sequence[Any]] = None,
    current_watch_markets: Optional[Iterable[str]] = None,
) -> PortfolioState:
    """Sync ledger with physical on-share holdings.

    ``on_share_holdings`` maps ticker → {shares, avg_price, cost_basis_krw, name?, market?}.
    ``market_asof`` dates a snapshot row that has no ``AsOf_Date``.
    ``defer_hwm_raise`` leaves existing holdings' HWM and MED3 arming unchanged
    so the decision engine can check today's Low against the prior HWM.
    ``share_drop_confirms_trail`` allows a same-day 0621 share drop versus the
    pre-commit ledger to be read as a trailing fill only when
    ``committed_plan`` had ``EXIT_MISSED_TRAILING`` for that ticker, or the
    prior 8570/9380 watch existed and is gone from the current upload.
    Overnight P1-4 reconcile leaves this off so a partial sell is not read as
    a trail fill. Other share drops stay ordinary sells.

    Steps:
      1. Drop vanished tickers (clear trailing lock via deletion).
      2. Auto-init missing on-shares as IN. An empty prior ledger uses HWM=MED3
         else Close; a live ledger starts new fills on post-entry closes only.
      3. Sync shares/avg/cost. Unless ``defer_hwm_raise``, raise HWM from MED3
         and arm on today's MED3.
      4. Missed trailing: armed yesterday and prior Low <= HWM*0.93 →
         shares down ⇒ store prev_hwm, trailing_sold, HWM=MED3; unchanged ⇒ missed_trailing.
         Sold without prev_hwm stays locked and is never backfilled.
      5. Unfilled trail lock: if a committed missed-trail sell did not reduce
         broker shares, restore the pre-fill arm so a missing watch can REGISTER.
         A real share drop keeps the T2 wait. Same-day v6.1.20 fill evidence
         still gates a same-day share drop.
    """
    rules = rules or ChampionRules()
    act = float(rules.trail_activation_pct)
    drop = float(rules.trail_drop_pct)
    drop_mult = 1.0 - drop

    def _is_armed(hwm: float, avg: float) -> bool:
        return is_trail_armed(hwm, avg, act)

    next_state = PortfolioState(asof=asof or prior_state.asof, meta=dict(prior_state.meta))
    live = {str(k): dict(v) for k, v in on_share_holdings.items()}

    # 1) keep only tickers still held
    for ticker, prev in prior_state.positions.items():
        if ticker not in live:
            continue  # vanished → drop (clears trailing lock)
        next_state.positions[ticker] = PositionState.from_dict(prev.to_dict())

    # 2 + 3 + 4
    for ticker, raw in live.items():
        shares = int(round(float(raw.get("shares") or 0)))
        if shares <= 0:
            continue
        avg = float(raw.get("avg_price") or 0.0)
        cost = float(raw.get("cost_basis_krw") or (shares * avg))
        name = str(raw.get("name") or "")
        market = str(raw.get("market") or _infer_market(ticker))
        row = _snapshot_row(snapshot, ticker)
        med3 = _med3_or_close(row, close_fallback=float(raw.get("last_price") or avg or 0.0))

        if ticker not in next_state.positions:
            pos = PositionState(
                ticker=ticker,
                name=name,
                market=market,
                slot_status=SlotStatus.IN.value,
                shares=shares,
                avg_price=avg,
                cost_basis_krw=cost,
                highest_3d_median=med3,
                trailing_armed=_is_armed(med3, avg),
                trailing_sold=False,
                missed_trailing=False,
                entry_date=asof,
                prev_hwm=None,
                trailing_disarmed=False,
            )
            if prior_state.positions:
                pos.post_entry_closes = []
                eff_med3 = _effective_med3(pos, row, med3, market_asof)
                pos.highest_3d_median = float(eff_med3) if eff_med3 is not None else 0.0
                pos.trailing_armed = eff_med3 is not None and _is_armed(eff_med3, avg)
            next_state.positions[ticker] = pos
            continue

        pos = next_state.positions[ticker]
        prev_shares = int(pos.shares)
        prior_hwm = float(pos.highest_3d_median or 0.0)
        prior_row = _snapshot_row(prior_snapshot, ticker)
        if pos.post_entry_closes is not None:
            prior_basis = effective_post_entry_med3(pos, None) or 0.0
        else:
            prior_med3 = _finite(
                prior_row.get("MED3") if prior_row is not None else None,
                default=float("nan"),
            )
            prior_basis = prior_med3 if prior_med3 > 0 else prior_hwm
        if t2_legacy_locked(pos):
            was_armed = False
        elif pos.trailing_sold:
            was_armed = bool(pos.trailing_armed) and _is_armed(prior_basis, avg)
        else:
            was_armed = _is_armed(prior_basis, avg)

        # Missed trailing detection uses prior_snapshot Low vs prior HWM
        prior_low = _finite(
            prior_row.get("Low") if prior_row is not None else None, default=float("nan")
        )
        fired_level = prior_hwm * drop_mult if prior_hwm > 0 else float("nan")
        missed_condition = (
            was_armed
            and prior_low == prior_low
            and fired_level == fired_level
            and prior_low <= fired_level + 1e-12
        )

        # Sync physical fields
        pos.shares = shares
        pos.avg_price = avg
        pos.cost_basis_krw = cost
        if name:
            pos.name = name
        pos.market = market

        eff_med3 = _effective_med3(pos, row, med3, market_asof)

        confirmed_fill = False
        if (
            share_drop_confirms_trail
            and shares < prev_shares
            and trail_pre_session_armed(pos)
            and not t2_legacy_locked(pos)
            and share_drop_has_trail_fill_evidence(
                ticker,
                market=market,
                committed_plan=committed_plan,
                prior_auto_orders=prior_auto_orders,
                current_auto_orders=current_auto_orders,
                current_watch_markets=current_watch_markets,
            )
        ):
            apply_confirmed_trail_fill(
                pos, prior_hwm, eff_med3, shares_before=prev_shares
            )
            confirmed_fill = True
        elif missed_condition:
            if shares < prev_shares:
                apply_confirmed_trail_fill(
                    pos, prior_hwm, eff_med3, shares_before=prev_shares
                )
                confirmed_fill = True
            else:
                pos.missed_trailing = True

        if t2_legacy_locked(pos):
            # Do not invent prev_hwm from the current HWM.
            pos.trailing_armed = False
            pos.trailing_disarmed = True
        elif confirmed_fill:
            pos.trailing_armed = False
        elif defer_hwm_raise:
            # Keep prior HWM / arm state for the decision-engine Low check.
            pass
        elif pos.trailing_sold:
            trail_can_fire(pos, med3=eff_med3, avg=avg, act_pct=act)
            refresh_trail_after_hold(pos, med3=eff_med3, avg=avg, act_pct=act)
        else:
            track_hwm_from_med3(pos, eff_med3)
            pos.trailing_armed = eff_med3 is not None and _is_armed(eff_med3, avg)

        settle_unfilled_trail_lock(
            pos,
            shares,
            prior_shares=prev_shares,
            avg=avg,
            act_pct=act,
        )

        next_state.positions[ticker] = pos

    return next_state


def holdings_from_parse(holdings) -> Dict[str, Dict[str, Any]]:
    """Convert HtsHolding list to reconcile input mapping."""
    out: Dict[str, Dict[str, Any]] = {}
    for h in holdings:
        out[h.ticker] = {
            "shares": h.shares,
            "avg_price": h.avg_price,
            "cost_basis_krw": h.cost_basis_krw,
            "name": h.name,
            "market": h.market,
            "last_price": h.last_price,
        }
    return out
