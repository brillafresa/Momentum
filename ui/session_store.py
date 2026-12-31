"""Day session persistence under ``state/sessions/<YYYY-MM-DD>.json``."""

from __future__ import annotations

import json
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Mapping, MutableMapping, Optional, Sequence, Union

PathLike = Union[str, Path]

DEFAULT_IGNORED = ["2563"]


def _kst_now_iso() -> str:
    try:
        from zoneinfo import ZoneInfo

        return datetime.now(tz=ZoneInfo("Asia/Seoul")).isoformat(timespec="seconds")
    except Exception:
        return datetime.now().isoformat(timespec="seconds")


def session_path(state_dir: PathLike, date: str) -> Path:
    return Path(state_dir) / "sessions" / f"{date}.json"


def settings_path(state_dir: PathLike) -> Path:
    return Path(state_dir) / "settings.json"


def empty_session(date: str) -> Dict[str, Any]:
    return {
        "date": date,
        "updated_at": _kst_now_iso(),
        "hts_summary": {
            "equity_krw": 0.0,
            "cash_krw": 0.0,
            "n_holdings": 0,
            "warnings": {},
            "ignored": [],
        },
        "rejected_tickers": [],
        "rejected_market_asof": None,
        "committed": False,
        "run_id": None,
        "gates": {"US": "NORMAL", "KR": "NORMAL"},
        "asof_kr": None,
        "asof_us": None,
        "execution_plan": None,
        "reason_by_ticker": {},
        "checked_ids": [],
        "plan_seq": 0,
        "verify_result": None,
        "pre_holdings": None,
        "pre_auto_rp_cash_krw": None,
        "settings_overrides": {"ignored_tickers": list(DEFAULT_IGNORED)},
    }


def load_session(state_dir: PathLike, date: str) -> Dict[str, Any]:
    path = session_path(state_dir, date)
    if not path.exists():
        return empty_session(date)
    with path.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)
    base = empty_session(date)
    if isinstance(raw, dict):
        base.update(raw)
        base["date"] = date
        # Old session JSON without plan_seq is generation 0.
        if "plan_seq" not in raw or raw.get("plan_seq") is None:
            base["plan_seq"] = 0
        else:
            try:
                base["plan_seq"] = int(raw.get("plan_seq") or 0)
            except (TypeError, ValueError):
                base["plan_seq"] = 0
        # Old session JSON without rejected_market_asof stays None.
        if "rejected_market_asof" not in raw:
            base["rejected_market_asof"] = None
        else:
            stored = raw.get("rejected_market_asof")
            if isinstance(stored, Mapping):
                base["rejected_market_asof"] = {
                    "KR": str(stored.get("KR") or "").strip() or None,
                    "US": str(stored.get("US") or "").strip() or None,
                }
            else:
                base["rejected_market_asof"] = None
    return base


def save_session(state_dir: PathLike, session: Mapping[str, Any]) -> Path:
    date = str(session.get("date") or "")
    if not date:
        raise ValueError("session requires 'date'")
    path = session_path(state_dir, date)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(session)
    payload["updated_at"] = _kst_now_iso()
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
    tmp.replace(path)
    return path


def load_settings(state_dir: PathLike) -> Dict[str, Any]:
    path = settings_path(state_dir)
    if not path.exists():
        return {"ignored_tickers": list(DEFAULT_IGNORED)}
    with path.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)
    if not isinstance(raw, dict):
        return {"ignored_tickers": list(DEFAULT_IGNORED)}
    ignored = raw.get("ignored_tickers")
    if not isinstance(ignored, list) or not ignored:
        ignored = list(DEFAULT_IGNORED)
    return {"ignored_tickers": [str(x) for x in ignored]}


def save_settings(state_dir: PathLike, settings: Mapping[str, Any]) -> Path:
    path = settings_path(state_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    ignored = settings.get("ignored_tickers") or DEFAULT_IGNORED
    payload = {"ignored_tickers": [str(x) for x in ignored]}
    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
    return path


def checklist_item_id(block: str, item: Mapping[str, Any]) -> str:
    """Stable id for checklist rows (intent, trailing auto diff, or cancel-buy)."""
    ticker = str(item.get("ticker") or "")
    side = str(item.get("side") or item.get("action") or "")
    qty = item.get("qty")
    if qty is None:
        qty = item.get("target_qty")
    reason = str(item.get("reason_code") or item.get("action") or "")
    trigger = item.get("limit_price")
    if trigger is None:
        trigger = item.get("target_trigger")
    reservation_id = str(item.get("reservation_id") or "").strip()
    if block == "cancel_buy":
        if not side:
            side = "BUY"
        if not reason:
            reason = reservation_id or "CANCEL_BUY"
    if block == "cancel_sell":
        if not side:
            side = "SELL"
        if not reason:
            reason = reservation_id or "CANCEL_SELL"
    if block == "rp_sell":
        if not side:
            side = "SELL"
        if not reason:
            reason = "RP_LIQUIDATE"
        if trigger is None:
            trigger = item.get("target_value_krw")
    item_id = f"{block}:{side}:{ticker}:{qty}:{reason}:{trigger}"
    if reservation_id:
        item_id = f"{item_id}:{reservation_id}"
    return item_id


def checklist_widget_key(plan_seq: Any, item_id: str) -> str:
    """Streamlit checkbox key scoped to the current plan generation."""
    try:
        seq = int(plan_seq or 0)
    except (TypeError, ValueError):
        seq = 0
    return f"chk_{seq}_{item_id}"


def bump_plan_generation(session: MutableMapping[str, Any]) -> MutableMapping[str, Any]:
    """Start a new checklist round: increment ``plan_seq`` and clear ``checked_ids``.

    Does not change ``checklist_item_id``. Callers must also drop leftover
    ``chk_*`` widget keys from Streamlit session state.
    """
    try:
        seq = int(session.get("plan_seq") or 0)
    except (TypeError, ValueError):
        seq = 0
    session["plan_seq"] = seq + 1
    session["checked_ids"] = []
    return session


_PLAN_CHECKLIST_BLOCKS: Sequence[tuple[str, str]] = (
    ("cancel_buy", "cancel_buy_reservations"),
    ("cancel_sell", "cancel_sell_reservations"),
    ("rp_sell", "rp_sells"),
    ("emergency", "emergency_sells"),
    ("sched_sell", "scheduled_sells"),
    ("sched_buy", "scheduled_buys"),
    ("trail", "trailing_auto_orders"),
)


def _plan_as_mapping(plan: Any) -> Dict[str, Any]:
    if plan is None:
        return {}
    if isinstance(plan, Mapping):
        return dict(plan)
    to_dict = getattr(plan, "to_dict", None)
    if callable(to_dict):
        raw = to_dict()
        if isinstance(raw, Mapping):
            return dict(raw)
    return {}


def checklist_ids_for_plan(plan: Any) -> List[str]:
    """Item ids present on an execution plan (object or ``to_dict`` mapping)."""
    data = _plan_as_mapping(plan)
    ids: List[str] = []
    for block, key in _PLAN_CHECKLIST_BLOCKS:
        for item in data.get(key) or []:
            if isinstance(item, Mapping):
                mapping = item
            else:
                mapping = getattr(item, "__dict__", {}) or {}
            ids.append(checklist_item_id(block, mapping))
    return ids


def retain_checked_ids_for_plan(
    session: MutableMapping[str, Any],
    plan: Any,
) -> MutableMapping[str, Any]:
    """Drop checklist ids that are no longer on ``plan``. Does not bump ``plan_seq``."""
    valid = set(checklist_ids_for_plan(plan))
    session["checked_ids"] = [
        str(x) for x in (session.get("checked_ids") or []) if str(x) in valid
    ]
    return session


def toggle_checked(session: MutableMapping[str, Any], item_id: str, checked: bool) -> Dict[str, Any]:
    """Return updated session with ``item_id`` added/removed from ``checked_ids``."""
    out = deepcopy(dict(session))
    ids: List[str] = [str(x) for x in (out.get("checked_ids") or [])]
    if checked:
        if item_id not in ids:
            ids.append(item_id)
    else:
        ids = [x for x in ids if x != item_id]
    out["checked_ids"] = ids
    return out


_ENTRY_REASON_CODES = {"NEW_ENTRY", "READMIT"}


def _plan_scheduled_buys(plan: Any) -> List[Any]:
    """``scheduled_buys`` rows from an ExecutionPlan, mapping, or None."""
    if plan is None:
        return []
    if isinstance(plan, Mapping):
        raw = plan.get("scheduled_buys") or []
    else:
        raw = getattr(plan, "scheduled_buys", None) or []
    return list(raw)


def _buy_ticker_and_reason(item: Any) -> tuple[str, str]:
    """Ticker and reason_code from a scheduled-buy intent or dict row."""
    if isinstance(item, Mapping):
        ticker = str(item.get("ticker") or "").strip()
        reason = str(item.get("reason_code") or "").strip()
        return ticker, reason
    ticker = str(getattr(item, "ticker", "") or "").strip()
    reason = str(getattr(item, "reason_code", "") or "").strip()
    return ticker, reason


def entry_candidates_from_decision(
    reason_by_ticker: Mapping[str, Any],
    diagnostics: Optional[Mapping[str, Any]] = None,
    plan: Any = None,
    rejected: Optional[Sequence[str]] = None,
) -> List[str]:
    """NEW_ENTRY/READMIT tickers for the review panel, aligned with the buy plan.

    Unions ``reason_by_ticker``, ``diagnostics['new_buys']``, and
    ``plan.scheduled_buys`` whose ``reason_code`` is NEW_ENTRY or READMIT.
    Duplicates keep first-seen order. Tickers already in ``rejected`` are
    omitted so a Skip cannot leave a rejected name in the accepted list.
    """
    rejected_set = {str(t).strip() for t in (rejected or []) if str(t).strip()}
    out: List[str] = []
    seen = set()

    def _add(raw: Any) -> None:
        """Append ``raw`` once when it is non-empty and not rejected."""
        ticker = str(raw or "").strip()
        if not ticker or ticker in seen or ticker in rejected_set:
            return
        seen.add(ticker)
        out.append(ticker)

    for t, code in (reason_by_ticker or {}).items():
        if str(code) in _ENTRY_REASON_CODES:
            _add(t)
    for t in (diagnostics or {}).get("new_buys") or []:
        _add(t)
    for item in _plan_scheduled_buys(plan):
        ticker, reason = _buy_ticker_and_reason(item)
        if reason in _ENTRY_REASON_CODES:
            _add(ticker)
    return out


def rejected_tickers_for_review_panel(
    rejected_tickers: Optional[Sequence[str]],
    candidates: Optional[Sequence[str]],
) -> List[str]:
    """Session rejects that are no longer NEW_ENTRY/READMIT after Skip.

    Order follows ``rejected_tickers``. Tickers still listed as accepted
    candidates stay in the top candidate list only.
    """
    cand_set = {str(t) for t in (candidates or []) if str(t).strip()}
    out: List[str] = []
    seen = set()
    for raw in rejected_tickers or []:
        ticker = str(raw).strip()
        if not ticker or ticker in seen or ticker in cand_set:
            continue
        seen.add(ticker)
        out.append(ticker)
    return out


def candidate_review_panel_visible(
    candidates: Optional[Sequence[str]],
    rejected_tickers: Optional[Sequence[str]],
) -> bool:
    """Show the review panel when accepted candidates or session rejects exist."""
    if any(str(t).strip() for t in (candidates or [])):
        return True
    return bool(rejected_tickers_for_review_panel(rejected_tickers, candidates))


def apply_skip_checkbox(
    rejected_tickers: Optional[Sequence[str]],
    ticker: str,
    skipped: bool,
) -> List[str]:
    """Add or remove ``ticker`` from the session reject list."""
    out = [str(t) for t in (rejected_tickers or []) if str(t).strip()]
    name = str(ticker).strip()
    if not name:
        return out
    if skipped and name not in out:
        out.append(name)
    if (not skipped) and name in out:
        out.remove(name)
    return out


def ticker_review_market(ticker: str) -> str:
    """KR for ``.KS``/``.KQ`` tickers; everything else is treated as US."""
    t = str(ticker or "").strip().upper()
    if t.endswith((".KS", ".KQ")):
        return "KR"
    return "US"


def _session_asof_date(value: Any) -> str:
    """Normalize a market as-of value to YYYY-MM-DD; missing stays empty."""
    text = str(value or "").strip()
    if len(text) >= 10 and text[:4].isdigit() and text[4] in "-/.":
        return text[:10].replace("/", "-").replace(".", "-")
    return ""


def snapshot_rejected_market_asof(
    market_asof: Optional[Mapping[str, Any]],
) -> Optional[Dict[str, str]]:
    """Copy KR/US completed-session dates used to date a Skip."""
    if not isinstance(market_asof, Mapping):
        return None
    kr = _session_asof_date(market_asof.get("KR"))
    us = _session_asof_date(market_asof.get("US"))
    if not kr and not us:
        return None
    return {"KR": kr, "US": us}


def release_rejected_tickers_for_asof(
    rejected_tickers: Optional[Sequence[str]],
    stored_market_asof: Optional[Mapping[str, Any]],
    current_market_asof: Optional[Mapping[str, Any]],
) -> List[str]:
    """Drop Skip rows whose market completed-session date has advanced.

    A missing stored as-of (old session JSON) leaves every Skip in place.
    The other market's Skip list is unchanged.
    """
    kept = [str(t).strip() for t in (rejected_tickers or []) if str(t).strip()]
    if not isinstance(stored_market_asof, Mapping):
        return kept
    current = current_market_asof if isinstance(current_market_asof, Mapping) else {}
    out: List[str] = []
    seen = set()
    for ticker in kept:
        if ticker in seen:
            continue
        seen.add(ticker)
        market = ticker_review_market(ticker)
        stored = _session_asof_date(stored_market_asof.get(market))
        now = _session_asof_date(current.get(market))
        if stored and now and now > stored:
            continue
        out.append(ticker)
    return out


def apply_rejected_asof_release(
    session: MutableMapping[str, Any],
    current_market_asof: Optional[Mapping[str, Any]],
) -> bool:
    """Clear advanced-market Skips on ``session``. Returns True when the list changed."""
    before = [str(t).strip() for t in (session.get("rejected_tickers") or []) if str(t).strip()]
    after = release_rejected_tickers_for_asof(
        before,
        session.get("rejected_market_asof"),
        current_market_asof,
    )
    if after == before:
        return False
    session["rejected_tickers"] = after
    snap = snapshot_rejected_market_asof(current_market_asof)
    if snap is not None:
        session["rejected_market_asof"] = snap
    return True
