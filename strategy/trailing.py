"""T2 trailing rearm helpers (v6.1.0). Pure; no I/O."""

from __future__ import annotations

import math
from typing import Optional

from strategy.models import PositionState


def is_trail_armed(hwm: float, avg: float, act_pct: float) -> bool:
    """Return True when ``hwm`` is at least ``avg * (1 + act_pct)``."""
    if avg <= 0 or hwm <= 0:
        return False
    return (float(hwm) / float(avg)) >= (1.0 + float(act_pct) - 1e-12)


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


def apply_confirmed_trail_fill(
    pos: PositionState,
    trigger_hwm: float,
    med3: Optional[float],
) -> None:
    """Store the fire-day HWM, disarm, keep ``trailing_sold``, reset HWM to MED3."""
    pos.prev_hwm = float(trigger_hwm)
    pos.trailing_sold = True
    pos.trailing_armed = False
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
    """Decide whether today's trail can fire, updating arm/HWM for T2 life.

    Before the first fire this keeps the Momentum HWM-vs-average arm rule and
    does not raise HWM before the Low check. After a T2 fill, HWM keeps tracking
    MED3 while disarmed. A sold position with no ``prev_hwm`` stays locked.
    """
    if t2_legacy_locked(pos):
        pos.trailing_armed = False
        return False

    hwm = float(pos.highest_3d_median or 0.0)
    if not pos.trailing_sold:
        armed = is_trail_armed(hwm, avg, act_pct)
        pos.trailing_armed = armed
        return armed

    if pos.trailing_armed:
        armed = is_trail_armed(hwm, avg, act_pct)
        pos.trailing_armed = armed
        return armed

    track_hwm_from_med3(pos, med3)
    armed = t2_rearm_ready(med3, pos.prev_hwm, avg, act_pct)
    pos.trailing_armed = armed
    return armed


def refresh_trail_after_hold(
    pos: PositionState,
    *,
    med3: Optional[float],
    avg: float,
    act_pct: float,
) -> None:
    """Post-fire-check HWM raise. Skip same-day rearm after a fill."""
    if t2_legacy_locked(pos):
        pos.trailing_armed = False
        return
    if pos.trailing_sold and not pos.trailing_armed:
        return
    if not pos.trailing_sold or pos.trailing_armed:
        track_hwm_from_med3(pos, med3)
        pos.trailing_armed = is_trail_armed(
            float(pos.highest_3d_median or 0.0), avg, act_pct
        )
