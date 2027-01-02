"""T2 trailing rearm helpers (v6.1.0, MED3 arming v6.1.15, prior-HWM fire v6.1.16).

v6.1.19: today's Low is judged only against the prior-session armed flag and HWM.
MED3 arming, T2 rearm, and HWM tracking run after that check for the next session.

Pure; no I/O.
"""

from __future__ import annotations

import math
import statistics
from typing import Any, Dict, Mapping, Optional

from strategy.models import PositionState

POST_ENTRY_WINDOW = 3


def _finite_or_none(value: Any) -> Optional[float]:
    """Return a finite float, or None for missing / non-finite input."""
    if value is None:
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def _session_date(value: Any) -> str:
    """Normalize a date-like value to YYYY-MM-DD; missing or invalid stays empty."""
    if value is None:
        return ""
    text = str(value).strip()
    if len(text) >= 10 and text[:4].isdigit() and text[4] in "-/.":
        return text[:10].replace("/", "-").replace(".", "-")
    return ""


def is_trail_armed(hwm: float, avg: float, act_pct: float) -> bool:
    """Return True when ``hwm`` is at least ``avg * (1 + act_pct)``."""
    if avg <= 0 or hwm <= 0:
        return False
    return (float(hwm) / float(avg)) >= (1.0 + float(act_pct) - 1e-12)


def _med3_armed(med3: Optional[float], avg: float, act_pct: float) -> bool:
    """Arm on today's MED3 only; a missing MED3 never arms."""
    med = _finite_or_none(med3)
    if med is None:
        return False
    return is_trail_armed(med, avg, act_pct)


def t2_legacy_locked(pos: PositionState) -> bool:
    """Sold positions without ``prev_hwm`` stay locked until a full exit."""
    return bool(pos.trailing_sold) and pos.prev_hwm is None


def t2_rearm_ready(
    med3: Optional[float],
    prev_hwm: Optional[float],
    avg: float,
    act_pct: float,
) -> bool:
    """Rearm only if MED3 strictly exceeds ``prev_hwm`` and is still +10% vs avg.

    Equality with ``prev_hwm`` does not rearm. Missing ``prev_hwm`` never rearms.
    """
    if med3 is None or prev_hwm is None:
        return False
    med = float(med3)
    prev = float(prev_hwm)
    if not math.isfinite(med) or not math.isfinite(prev):
        return False
    if not (med > prev):
        return False
    return is_trail_armed(med, avg, act_pct)


def track_hwm_from_med3(pos: PositionState, med3: Optional[float]) -> None:
    """Raise HWM when MED3 is strictly higher. Used while T2 is disarmed."""
    if med3 is None:
        return
    med = float(med3)
    if not math.isfinite(med):
        return
    if med > float(pos.highest_3d_median or 0.0):
        pos.highest_3d_median = med


def _clear_trail_pending(pos: PositionState) -> None:
    """Drop the unfilled-trail undo snapshot after a fill or an undo."""
    pos.trail_pending_shares = None
    pos.trail_pending_hwm = None
    pos.trail_pending_prev_hwm = None
    pos.trail_pending_sold = None
    pos.trail_pending_armed = None
    pos.trail_pending_disarmed = None


def snapshot_unfilled_trail_lock(
    pos: PositionState,
    shares_before: Optional[int] = None,
) -> None:
    """Remember the pre-fill trail state so an unfilled sell can be undone.

    The first snapshot wins. ``shares_before`` is the quantity before the
    optimistic instruction-time reduction, or before a same-day share sync.
    """
    if pos.trail_pending_shares is not None:
        return
    before = shares_before if shares_before is not None else pos.shares
    pos.trail_pending_shares = int(before or 0)
    pos.trail_pending_hwm = float(pos.highest_3d_median or 0.0)
    pos.trail_pending_prev_hwm = pos.prev_hwm
    pos.trail_pending_sold = bool(pos.trailing_sold)
    pos.trail_pending_armed = bool(pos.trailing_armed)
    pos.trail_pending_disarmed = bool(pos.trailing_disarmed)


def undo_unfilled_trail_lock(pos: PositionState) -> bool:
    """Restore the pre-fill trail flags when the optimistic sell did not fill."""
    if pos.trail_pending_shares is None:
        return False
    if pos.trail_pending_hwm is not None:
        pos.highest_3d_median = float(pos.trail_pending_hwm)
    pos.prev_hwm = pos.trail_pending_prev_hwm
    pos.trailing_sold = bool(pos.trail_pending_sold)
    pos.trailing_armed = bool(pos.trail_pending_armed)
    pos.trailing_disarmed = bool(pos.trail_pending_disarmed)
    pos.missed_trailing = False
    _clear_trail_pending(pos)
    return True


def settle_unfilled_trail_lock(
    pos: PositionState,
    shares: int,
    *,
    prior_shares: int,
    avg: float,
    act_pct: float,
) -> str:
    """Confirm a trail fill on a share drop, or undo the lock if shares remain.

    A pending snapshot with broker shares still at the lock-time quantity means
    the missed-trail sell was not filled. A legacy ledger without that snapshot
    undoes the same lock only when 0621 shares rose back above the committed
    quantity. A real partial fill stays in T2 wait.
    """
    held = int(shares)
    pending = pos.trail_pending_shares
    if pending is not None:
        if held < int(pending):
            _clear_trail_pending(pos)
            return "confirmed"
        undo_unfilled_trail_lock(pos)
        return "undone"
    if (
        held > int(prior_shares)
        and bool(pos.trailing_disarmed)
        and pos.prev_hwm is not None
    ):
        fire_hwm = float(pos.prev_hwm)
        if math.isfinite(fire_hwm) and fire_hwm > 0:
            pos.highest_3d_median = fire_hwm
        pos.trailing_disarmed = False
        pos.trailing_armed = is_trail_armed(float(pos.highest_3d_median or 0.0), avg, act_pct)
        pos.missed_trailing = False
        return "undone"
    return ""


def apply_confirmed_trail_fill(
    pos: PositionState,
    trigger_hwm: float,
    med3: Optional[float],
    *,
    shares_before: Optional[int] = None,
) -> None:
    """Store the fire-day HWM, disarm, keep ``trailing_sold``.

    Reset HWM to MED3 when MED3 is finite. A missing MED3 keeps the prior HWM.
    Snapshot the pre-fill state so a later reconcile can undo the lock when
    shares did not drop.
    """
    snapshot_unfilled_trail_lock(pos, shares_before)
    pos.prev_hwm = float(trigger_hwm)
    pos.trailing_sold = True
    pos.trailing_armed = False
    pos.trailing_disarmed = True
    pos.missed_trailing = False
    if med3 is not None and math.isfinite(float(med3)):
        pos.highest_3d_median = float(med3)


def trail_can_fire(
    pos: PositionState,
    *,
    med3: Optional[float],
    avg: float,
    act_pct: float,
) -> bool:
    """Decide whether today's trail can fire. Does not raise HWM.

    Arming is re-evaluated on today's MED3, before the first fire and after a
    T2 breakout. A dip below +10% only clears ``trailing_armed``. T2 rearm is
    ``MED3 > prev_hwm`` and MED3 still +10% vs avg; the Low check uses the
    prior HWM. HWM tracking is left to ``refresh_trail_after_hold`` after that
    check. A sold position with no ``prev_hwm`` stays locked.
    """
    if t2_legacy_locked(pos):
        pos.trailing_armed = False
        pos.trailing_disarmed = True
        return False

    if pos.trailing_disarmed:
        if t2_rearm_ready(med3, pos.prev_hwm, avg, act_pct):
            pos.trailing_disarmed = False
            pos.trailing_armed = True
            return True
        pos.trailing_armed = False
        return False

    armed = _med3_armed(med3, avg, act_pct)
    pos.trailing_armed = armed
    return armed


def refresh_trail_after_hold(
    pos: PositionState,
    *,
    med3: Optional[float],
    avg: float,
    act_pct: float,
) -> None:
    """Post-fire-check HWM raise and MED3 arming. Skip same-day rearm after a fill.

    While T2 is still waiting for a breakout, HWM keeps tracking MED3. The Low
    check has already used the prior HWM. T2 rearm is left to
    ``refresh_trail_for_next_session`` so a same-day fill stays disarmed.
    """
    if t2_legacy_locked(pos):
        pos.trailing_armed = False
        return
    track_hwm_from_med3(pos, med3)
    if pos.trailing_disarmed:
        return
    pos.trailing_armed = _med3_armed(med3, avg, act_pct)


def trail_session_already_evaluated(
    pos: PositionState,
    row_asof: Any,
    *,
    bar_asof: Any = None,
) -> bool:
    """True when this completed bar was already committed on the ledger.

    ``bar_asof`` is the snapshot ``Bar_Date`` (last real completed bar). A
    holiday can advance market ``AsOf_Date`` while the bar stays put; that
    must not re-fire. Legacy ledgers that stored the market as-of still skip
    when ``last_trail_asof`` is on or after that unchanged bar.

    A missing evaluation date never skips: that would hide a real first
    evaluation.
    """
    bar = _session_date(bar_asof)
    market = _session_date(row_asof)
    identity = bar or market
    if not identity:
        return False
    last = _session_date(pos.last_trail_asof)
    if not last:
        return False
    if last == identity:
        return True
    if market and last == market:
        return True
    if bar and last >= bar:
        return True
    return False


def trail_pre_session_armed(pos: PositionState) -> bool:
    """Armed state carried into today's session.

    Prior-session armed means the ledger ``trailing_armed`` flag, not today's
    MED3. Does not look at today's MED3.
    """
    if t2_legacy_locked(pos):
        return False
    if bool(pos.trailing_disarmed):
        return False
    return bool(pos.trailing_armed)


def refresh_trail_for_next_session(
    pos: PositionState,
    *,
    med3: Optional[float],
    avg: float,
    act_pct: float,
) -> None:
    """Advance arming and HWM for the next session after today's Low check.

    T2 rearm uses today's MED3 versus ``prev_hwm`` and does not fire on today's
    Low. A sold position with no ``prev_hwm`` stays locked.
    """
    if t2_legacy_locked(pos):
        pos.trailing_armed = False
        pos.trailing_disarmed = True
        return
    if pos.trailing_disarmed:
        track_hwm_from_med3(pos, med3)
        if t2_rearm_ready(med3, pos.prev_hwm, avg, act_pct):
            pos.trailing_disarmed = False
            pos.trailing_armed = True
        else:
            pos.trailing_armed = False
        return
    track_hwm_from_med3(pos, med3)
    pos.trailing_armed = _med3_armed(med3, avg, act_pct)


def snapshot_row_asof(
    row: Any,
    pos: PositionState,
    market_asof: Optional[Mapping[str, Any]] = None,
) -> str:
    """Completed-session date of a snapshot row: ``AsOf_Date``, else its market as-of."""
    if row is None:
        return ""
    day = _session_date(row.get("AsOf_Date"))
    if day or not market_asof:
        return day
    mkt = str(pos.market or "").upper()
    if mkt not in {"KR", "US"}:
        mkt = "KR" if str(pos.ticker).upper().endswith((".KS", ".KQ")) else "US"
    return _session_date(market_asof.get(mkt))


def snapshot_bar_asof(row: Any) -> str:
    """Last real completed bar date on a snapshot row; empty when ``Bar_Date`` is absent."""
    if row is None:
        return ""
    return _session_date(row.get("Bar_Date"))


def record_post_entry_close(pos: PositionState, close: Any, row_asof: Any) -> bool:
    """Upsert one completed post-entry close and keep the latest three.

    Returns True when the close was stored. Unfilled placeholders (shares <= 0)
    and closes on or before ``entry_market_asof`` are ignored.
    """
    if pos.post_entry_closes is None or int(pos.shares or 0) <= 0:
        return False
    px = _finite_or_none(close)
    day = _session_date(row_asof)
    if px is None or px <= 0 or not day:
        return False
    entry = _session_date(pos.entry_market_asof)
    if entry and day <= entry:
        return False
    by_day: Dict[str, float] = {}
    for item in pos.post_entry_closes:
        key = _session_date(item.get("asof"))
        val = _finite_or_none(item.get("close"))
        if key and val is not None and val > 0:
            by_day[key] = val
    by_day[day] = px
    pos.post_entry_closes = [
        {"asof": key, "close": by_day[key]}
        for key in sorted(by_day)[-POST_ENTRY_WINDOW:]
    ]
    return True


def effective_post_entry_med3(
    pos: PositionState,
    snapshot_med3: Optional[float],
    *,
    close: Any = None,
    row_asof: Any = None,
) -> Optional[float]:
    """MED3 used for trailing.

    ``post_entry_closes is None`` keeps ``snapshot_med3``. Otherwise record the
    row's close and return the median of the stored post-entry closes, or None
    while none has completed.
    """
    if pos.post_entry_closes is None:
        return snapshot_med3
    record_post_entry_close(pos, close, row_asof)
    closes = []
    for item in sorted(pos.post_entry_closes, key=lambda x: _session_date(x.get("asof"))):
        val = _finite_or_none(item.get("close"))
        if val is not None and val > 0:
            closes.append(val)
    if not closes:
        return None
    return float(statistics.median(closes[-POST_ENTRY_WINDOW:]))
