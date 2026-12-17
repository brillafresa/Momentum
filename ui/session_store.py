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
        "committed": False,
        "run_id": None,
        "gates": {"US": "NORMAL", "KR": "NORMAL"},
        "asof_kr": None,
        "asof_us": None,
        "execution_plan": None,
        "reason_by_ticker": {},
        "checked_ids": [],
        "verify_result": None,
        "pre_holdings": None,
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
    """Stable id for checklist rows (intent or trailing auto diff)."""
    ticker = str(item.get("ticker") or "")
    side = str(item.get("side") or item.get("action") or "")
    qty = item.get("qty")
    if qty is None:
        qty = item.get("target_qty")
    reason = str(item.get("reason_code") or item.get("action") or "")
    trigger = item.get("limit_price")
    if trigger is None:
        trigger = item.get("target_trigger")
    return f"{block}:{side}:{ticker}:{qty}:{reason}:{trigger}"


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


def entry_candidates_from_decision(
    reason_by_ticker: Mapping[str, Any],
    diagnostics: Optional[Mapping[str, Any]] = None,
) -> List[str]:
    """Tickers that are NEW_ENTRY or READMIT (entry1/entry2 panel source)."""
    out: List[str] = []
    seen = set()
    for t, code in (reason_by_ticker or {}).items():
        if str(code) in {"NEW_ENTRY", "READMIT"} and t not in seen:
            out.append(str(t))
            seen.add(t)
    for t in (diagnostics or {}).get("new_buys") or []:
        if t not in seen:
            out.append(str(t))
            seen.add(t)
    return out
