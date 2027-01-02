"""Append-only ops performance ledger for later offline analysis (Gemini etc.).

Durable under ``state/ops_performance/YYYY-MM.jsonl`` (gitignored via ``state/``).
Packed by ops continuity together with same-day audit inputs/traces
(the handoff ZIP stays off public GitHub). HTS originals under
``state/uploads`` remain excluded.

Records are lean summaries: cash/slots, gates, instruction reasons, verify
outcomes, and FMS/Tradeable for decision-relevant tickers only. Raw HTS CSVs
and full snapshot parquets are intentionally omitted.
"""

from __future__ import annotations

import io
import json
import math
import zipfile
from dataclasses import asdict, dataclass, is_dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

from strategy.models import (
    DecisionResult,
    ExecutionPlan,
    PortfolioState,
    VerifyResult,
)

PathLike = Union[str, Path]

SCHEMA_VERSION = 1
LEDGER_SUBDIR = "ops_performance"


@dataclass(frozen=True)
class AnalysisExportResult:
    """ZIP bytes for a date-range export (empty when nothing matched)."""

    blob: Optional[bytes]
    files: Tuple[str, ...]
    n_records: int
    size_bytes: int
    date_from: str
    date_to: str

# Snapshot columns worth keeping for post-hoc strategy review (when present).
_FEATURE_COLS = (
    "FMS",
    "Tradeable",
    "Filter_Status",
    "R_1M",
    "R_3M",
    "dFMS",
    "Close_KRW",
)


def _kst_now_iso() -> str:
    try:
        from zoneinfo import ZoneInfo

        return datetime.now(tz=ZoneInfo("Asia/Seoul")).isoformat(timespec="seconds")
    except Exception:
        return datetime.now().isoformat(timespec="seconds")


def _jsonable(obj: Any) -> Any:
    if obj is None or isinstance(obj, (str, int, float, bool)):
        if isinstance(obj, float) and not math.isfinite(obj):
            return None
        return obj
    if is_dataclass(obj):
        return asdict(obj)
    if hasattr(obj, "to_dict"):
        return obj.to_dict()
    if isinstance(obj, Mapping):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(x) for x in obj]
    return str(obj)


def _finite(val: Any) -> Optional[float]:
    try:
        x = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(x):
        return None
    return x


def ledger_dir(state_dir: PathLike) -> Path:
    return Path(state_dir) / LEDGER_SUBDIR


def ledger_path(state_dir: PathLike, date: str) -> Path:
    """Monthly shard path: ``state/ops_performance/YYYY-MM.jsonl``."""
    month = str(date)[:7]
    if len(month) < 7:
        month = _kst_now_iso()[:7]
    return ledger_dir(state_dir) / f"{month}.jsonl"


def append_ops_record(state_dir: PathLike, record: Mapping[str, Any]) -> Path:
    """Append one JSON object (newline-delimited). Never overwrites prior lines."""
    date = str(record.get("date") or "")
    path = ledger_path(state_dir, date)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(record)
    payload.setdefault("schema_version", SCHEMA_VERSION)
    payload.setdefault("ts", _kst_now_iso())
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(_jsonable(payload), ensure_ascii=False) + "\n")
    return path


def summarize_portfolio(
    state: Optional[PortfolioState],
    *,
    equity_krw: Optional[float] = None,
    cash_krw: Optional[float] = None,
) -> Dict[str, Any]:
    """Compact portfolio/slots snapshot (no full meta dump)."""
    positions_out: List[Dict[str, Any]] = []
    n_in = 0
    n_out = 0
    if state is not None:
        for ticker, pos in sorted(state.positions.items(), key=lambda kv: kv[0]):
            if pos.shares <= 0 and not pos.is_in and not pos.is_selling:
                continue
            if pos.is_in:
                n_in += 1
            elif pos.is_selling or pos.slot_status == "OUT":
                n_out += 1
            positions_out.append(
                {
                    "ticker": ticker,
                    "name": pos.name or "",
                    "market": pos.market,
                    "slot": pos.slot_status,
                    "out_reason": pos.out_reason,
                    "shares": int(pos.shares),
                    "avg_price": _finite(pos.avg_price),
                    "cost_basis_krw": _finite(pos.cost_basis_krw),
                    "entry_date": pos.entry_date or None,
                    "trailing_armed": bool(pos.trailing_armed),
                    "trailing_sold": bool(pos.trailing_sold),
                    "missed_trailing": bool(pos.missed_trailing),
                    "liq_start": pos.liquidation_start_date,
                    "liq_days_passed": int(pos.liquidation_days_passed or 0),
                }
            )
    return {
        "asof": getattr(state, "asof", None) if state is not None else None,
        "equity_krw": _finite(equity_krw),
        "cash_krw": _finite(cash_krw),
        "n_slots_in": n_in,
        "n_slots_out": n_out,
        "n_listed": len(positions_out),
        "positions": positions_out,
    }


def _cancel_buy_field(row: Any, key: str, default: Any = None) -> Any:
    """Read a cancel-buy plan row field from a dict or object."""
    if isinstance(row, Mapping):
        return row.get(key, default)
    return getattr(row, key, default)


def summarize_plan(plan: Optional[ExecutionPlan]) -> Dict[str, Any]:
    """Lean instruction summary, including cancel-buy reservation rows."""
    if plan is None:
        return {
            "counts": {
                "cancel_buy": 0,
                "cancel_sell": 0,
                "rp_sell": 0,
                "emergency": 0,
                "sell": 0,
                "buy": 0,
                "trail": 0,
            },
            "orders": [],
        }
    orders: List[Dict[str, Any]] = []
    for row in list(getattr(plan, "cancel_buy_reservations", None) or []):
        reservation_id = str(_cancel_buy_field(row, "reservation_id", "") or "").strip()
        ticker = str(_cancel_buy_field(row, "ticker", "") or "")
        market = str(_cancel_buy_field(row, "market", "") or "")
        qty_raw = _cancel_buy_field(row, "qty", 0)
        try:
            qty = int(float(qty_raw or 0))
        except (TypeError, ValueError):
            qty = 0
        orders.append(
            {
                "block": "cancel_buy",
                "ticker": ticker,
                "side": "BUY",
                "qty": qty,
                "urgency": "CANCEL",
                "reason_code": reservation_id or "CANCEL_BUY",
                "limit_price": None,
                "target_value_krw": None,
                "market": market,
                "note": str(_cancel_buy_field(row, "sell_reason_code", "") or ""),
            }
        )
    for row in list(getattr(plan, "cancel_sell_reservations", None) or []):
        reservation_id = str(_cancel_buy_field(row, "reservation_id", "") or "").strip()
        ticker = str(_cancel_buy_field(row, "ticker", "") or "")
        market = str(_cancel_buy_field(row, "market", "") or "")
        qty_raw = _cancel_buy_field(row, "qty", 0)
        try:
            qty = int(float(qty_raw or 0))
        except (TypeError, ValueError):
            qty = 0
        orders.append(
            {
                "block": "cancel_sell",
                "ticker": ticker,
                "side": "SELL",
                "qty": qty,
                "urgency": "CANCEL",
                "reason_code": reservation_id
                or str(_cancel_buy_field(row, "reason_code", "") or "CANCEL_SELL"),
                "limit_price": None,
                "target_value_krw": None,
                "market": market,
                "note": str(_cancel_buy_field(row, "reason", "") or ""),
            }
        )
    for it in list(getattr(plan, "rp_sells", None) or []):
        orders.append(
            {
                "block": "rp_sell",
                "ticker": it.ticker,
                "side": it.side,
                "qty": int(it.qty),
                "urgency": it.urgency,
                "reason_code": it.reason_code,
                "limit_price": _finite(it.limit_price),
                "target_value_krw": _finite(it.target_value_krw),
                "market": it.market,
                "note": it.note or "",
            }
        )
    for block, items in (
        ("emergency", plan.emergency_sells),
        ("sell", plan.scheduled_sells),
        ("buy", plan.scheduled_buys),
    ):
        for it in items:
            orders.append(
                {
                    "block": block,
                    "ticker": it.ticker,
                    "side": it.side,
                    "qty": int(it.qty),
                    "urgency": it.urgency,
                    "reason_code": it.reason_code,
                    "limit_price": _finite(it.limit_price),
                    "target_value_krw": _finite(it.target_value_krw),
                    "market": it.market,
                    "note": it.note or "",
                }
            )
    for tr in plan.trailing_auto_orders:
        orders.append(
            {
                "block": "trail",
                "ticker": tr.ticker,
                "side": "SELL",
                "qty": int(tr.target_qty),
                "urgency": "AUTO",
                "reason_code": str(tr.action),
                "limit_price": _finite(tr.target_trigger),
                "target_value_krw": None,
                "market": tr.market,
                "note": "",
            }
        )
    cancel_rows = list(getattr(plan, "cancel_buy_reservations", None) or [])
    cancel_sell_rows = list(getattr(plan, "cancel_sell_reservations", None) or [])
    rp_rows = list(getattr(plan, "rp_sells", None) or [])
    return {
        "counts": {
            "cancel_buy": len(cancel_rows),
            "cancel_sell": len(cancel_sell_rows),
            "rp_sell": len(rp_rows),
            "emergency": len(plan.emergency_sells),
            "sell": len(plan.scheduled_sells),
            "buy": len(plan.scheduled_buys),
            "trail": len(plan.trailing_auto_orders),
        },
        "orders": orders,
    }


def extract_fms_features(
    snapshot: Any,
    tickers: Iterable[str],
) -> Dict[str, Dict[str, Any]]:
    """Pull lean FMS/Tradeable fields for ``tickers`` from a batch snapshot frame."""
    wanted = [str(t) for t in tickers if t]
    if not wanted or snapshot is None:
        return {}
    try:
        empty = getattr(snapshot, "empty", True)
        if empty:
            return {}
    except Exception:
        return {}

    out: Dict[str, Dict[str, Any]] = {}
    for ticker in wanted:
        row = None
        try:
            if ticker in snapshot.index:
                row = snapshot.loc[ticker]
            elif hasattr(snapshot, "columns") and "Symbol" in snapshot.columns:
                hit = snapshot[snapshot["Symbol"].astype(str) == ticker]
                if not getattr(hit, "empty", True):
                    row = hit.iloc[0]
        except Exception:
            row = None
        if row is None:
            continue
        feat: Dict[str, Any] = {"ticker": ticker}
        for col in _FEATURE_COLS:
            try:
                if col not in getattr(row, "index", []) and not (
                    hasattr(row, "__contains__") and col in row
                ):
                    continue
                val = row[col] if hasattr(row, "__getitem__") else None
            except Exception:
                continue
            if col in {"Tradeable"}:
                feat[col] = bool(val) if val is not None and val == val else False
            elif col == "Filter_Status":
                feat[col] = None if val is None else str(val)
            else:
                feat[col] = _finite(val)
        out[ticker] = feat
    return out


def _decision_tickers(
    decision: Optional[DecisionResult],
    plan: Optional[ExecutionPlan],
    pre_state: Optional[PortfolioState],
    post_state: Optional[PortfolioState],
    rejected: Sequence[str],
) -> List[str]:
    seen = set()
    ordered: List[str] = []

    def add(t: Any) -> None:
        s = str(t) if t is not None else ""
        if not s or s in seen:
            return
        seen.add(s)
        ordered.append(s)

    for state in (pre_state, post_state):
        if state is None:
            continue
        for t in state.positions:
            add(t)
    if decision is not None:
        for t in decision.reason_by_ticker:
            add(t)
        diag = decision.diagnostics or {}
        for key in ("new_buys", "potential_buys", "displaced_today", "hard_stopped"):
            for t in diag.get(key) or []:
                add(t)
        for t in diag.get("conflicting_buy_reservations") or []:
            if isinstance(t, Mapping):
                add(t.get("ticker"))
            else:
                add(getattr(t, "ticker", t))
        for intent in decision.intents or []:
            add(getattr(intent, "ticker", None))
    if plan is not None:
        for row in list(getattr(plan, "cancel_buy_reservations", None) or []):
            add(_cancel_buy_field(row, "ticker"))
        for row in list(getattr(plan, "cancel_sell_reservations", None) or []):
            add(_cancel_buy_field(row, "ticker"))
        for block in (
            list(getattr(plan, "rp_sells", None) or []),
            plan.emergency_sells,
            plan.scheduled_sells,
            plan.scheduled_buys,
            plan.trailing_auto_orders,
        ):
            for item in block:
                add(getattr(item, "ticker", None))
    for t in rejected:
        add(t)
    return ordered


def lean_diagnostics(diagnostics: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """Keep strategy-comparison keys; drop bulky nested dumps."""
    if not diagnostics:
        return {}
    keep = (
        "equity_krw",
        "available_cash_krw",
        "gates",
        "effective_cap_krw",
        "buy_capital_needed",
        "new_buys",
        "potential_buys",
        "displaced_today",
        "hard_stopped",
        "conflicting_buy_reservations",
        "pending_entry_buys",
        "force_circulation_skipped_reason",
    )
    out: Dict[str, Any] = {}
    for key in keep:
        if key in diagnostics:
            out[key] = _jsonable(diagnostics[key])
    return out


def lean_regime(regime: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    if not regime:
        return {}
    out: Dict[str, Any] = {}
    for key in (
        "effective_gate",
        "breadth_trend",
        "us_gate",
        "kr_gate",
        "asof",
        "snapshot_date",
    ):
        if key in regime:
            out[key] = _jsonable(regime[key])
    # common nested shapes
    eg = regime.get("effective_gate")
    if isinstance(eg, Mapping) and "effective_gate" not in out:
        out["effective_gate"] = _jsonable(eg)
    return out


def build_commit_record(
    *,
    date: str,
    run_id: int,
    decision: DecisionResult,
    plan: Optional[ExecutionPlan],
    pre_state: Optional[PortfolioState],
    post_state: Optional[PortfolioState] = None,
    equity_krw: Optional[float] = None,
    cash_krw: Optional[float] = None,
    gates: Optional[Mapping[str, Any]] = None,
    regime: Optional[Mapping[str, Any]] = None,
    batch_meta: Optional[Mapping[str, Any]] = None,
    rejected_tickers: Optional[Sequence[str]] = None,
    snapshot: Any = None,
    fms_by_ticker: Optional[Mapping[str, Mapping[str, Any]]] = None,
    extras: Optional[Mapping[str, Any]] = None,
    pre_holdings: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Build a commit-cycle ledger row (instruction finalization)."""
    post = post_state if post_state is not None else decision.next_state
    rejected = [str(t) for t in (rejected_tickers or [])]
    diag = decision.diagnostics or {}
    eq = equity_krw if equity_krw is not None else diag.get("equity_krw")
    cash = cash_krw if cash_krw is not None else diag.get("available_cash_krw")
    gate_map = dict(gates or {})
    if not gate_map and isinstance(diag.get("gates"), Mapping):
        gate_map = dict(diag["gates"])

    tickers = _decision_tickers(decision, plan, pre_state, post, rejected)
    features = dict(fms_by_ticker or {})
    if not features and snapshot is not None:
        features = extract_fms_features(snapshot, tickers)

    meta = dict(batch_meta or {})
    record: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "event": "commit",
        "date": str(date),
        "run_id": int(run_id),
        "batch_meta": {
            "snapshot_date": meta.get("snapshot_date") or meta.get("day"),
            "asof_kr": meta.get("asof_kr"),
            "asof_us": meta.get("asof_us"),
            "batch_ok": meta.get("ok", meta.get("batch_ok")),
        },
        "gates": _jsonable(gate_map),
        "regime": lean_regime(regime),
        "portfolio_pre": summarize_portfolio(pre_state, equity_krw=eq, cash_krw=cash),
        "portfolio_post": summarize_portfolio(post, equity_krw=eq, cash_krw=cash),
        "instructions": {
            "reason_by_ticker": dict(decision.reason_by_ticker or {}),
            "rejected_tickers": rejected,
            "plan": summarize_plan(plan),
            "intent_count": len(decision.intents or []),
        },
        "diagnostics": lean_diagnostics(diag),
        "fms_panel": [features[t] for t in tickers if t in features],
        "dry_run": bool(decision.dry_run),
    }
    if pre_holdings:
        record["pre_holdings"] = {
            str(k): float(v)
            for k, v in dict(pre_holdings).items()
            if str(k).strip()
        }
    if extras:
        record["extras"] = _jsonable(dict(extras))
    return record


def build_commit_cancel_record(
    *,
    date: str,
    cancelled_run_id: int,
    extras: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Build an append-only row that records a cancelled commit.

    The original ``event="commit"`` line stays in the ledger. Readers that
    iterate JSON objects (``iter_ledger_records``, ``pack_ops_performance_range``)
    ignore unknown events and do not require commit/verify-only schemas.
    """
    record: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "event": "commit_cancel",
        "date": str(date),
        "cancelled_run_id": int(cancelled_run_id),
        "run_id": int(cancelled_run_id),
    }
    if extras:
        record["extras"] = _jsonable(dict(extras))
    return record


def build_verify_record(
    *,
    date: str,
    run_id: int,
    verify: VerifyResult,
    plan: Optional[ExecutionPlan] = None,
    gates: Optional[Mapping[str, Any]] = None,
    batch_meta: Optional[Mapping[str, Any]] = None,
    extras: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Build a verify-cycle ledger row (2nd-upload outcomes)."""
    items = []
    counts: Dict[str, int] = {}
    for it in verify.items or []:
        status = str(it.status)
        counts[status] = counts.get(status, 0) + 1
        items.append(
            {
                "ticker": it.ticker,
                "category": it.category,
                "status": status,
                "detail": it.detail or "",
            }
        )
    meta = dict(batch_meta or {})
    record: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "event": "verify",
        "date": str(date),
        "run_id": int(run_id),
        "batch_meta": {
            "snapshot_date": meta.get("snapshot_date") or meta.get("day"),
            "asof_kr": meta.get("asof_kr"),
            "asof_us": meta.get("asof_us"),
        },
        "gates": _jsonable(dict(gates or {})),
        "plan_counts": summarize_plan(plan)["counts"],
        "verify": {
            "n_items": len(items),
            "status_counts": counts,
            "items": items,
        },
    }
    if extras:
        record["extras"] = _jsonable(dict(extras))
    return record


def iter_ledger_records(
    state_dir: PathLike,
    *,
    month: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Read ledger lines (tests / export helpers). Missing file → empty list."""
    root = ledger_dir(state_dir)
    if not root.is_dir():
        return []
    paths: List[Path]
    if month:
        paths = [root / f"{month}.jsonl"]
    else:
        paths = sorted(root.glob("*.jsonl"))
    rows: List[Dict[str, Any]] = []
    for path in paths:
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _normalize_day(value: Any) -> Optional[str]:
    """Accept ``YYYY-MM-DD`` or date-like; return canonical day string or None."""
    if value is None:
        return None
    if hasattr(value, "isoformat") and not isinstance(value, str):
        try:
            return value.isoformat()[:10]  # type: ignore[no-any-return]
        except Exception:
            return None
    text = str(value).strip()
    if len(text) >= 10 and text[4] == "-" and text[7] == "-":
        return text[:10]
    return None


def _months_spanning(date_from: str, date_to: str) -> List[str]:
    """Inclusive YYYY-MM list between two day stamps (empty if inverted/invalid)."""
    start = _normalize_day(date_from)
    end = _normalize_day(date_to)
    if not start or not end or start > end:
        return []
    y, m = int(start[:4]), int(start[5:7])
    y_end, m_end = int(end[:4]), int(end[5:7])
    out: List[str] = []
    while (y, m) <= (y_end, m_end):
        out.append(f"{y:04d}-{m:02d}")
        m += 1
        if m > 12:
            m = 1
            y += 1
    return out


def list_ledger_months(state_dir: PathLike) -> List[str]:
    """Sorted YYYY-MM shards that exist on disk (missing dir → [])."""
    root = ledger_dir(state_dir)
    if not root.is_dir():
        return []
    months: List[str] = []
    for path in sorted(root.glob("*.jsonl")):
        stem = path.stem
        if len(stem) == 7 and stem[4] == "-":
            months.append(stem)
    return months


def filter_records_in_range(
    records: Iterable[Mapping[str, Any]],
    date_from: str,
    date_to: str,
) -> List[Dict[str, Any]]:
    start = _normalize_day(date_from) or ""
    end = _normalize_day(date_to) or ""
    if not start or not end or start > end:
        return []
    out: List[Dict[str, Any]] = []
    for raw in records:
        day = _normalize_day(raw.get("date"))
        if day is None or day < start or day > end:
            continue
        out.append(dict(raw))
    return out


def pack_ops_performance_range(
    state_dir: PathLike,
    date_from: str,
    date_to: str,
) -> AnalysisExportResult:
    """Zip monthly JSONL shards filtered to ``[date_from, date_to]``.

    Missing months/files are skipped silently. No matching records → empty
    result (``blob is None``) without raising.
    """
    start = _normalize_day(date_from) or ""
    end = _normalize_day(date_to) or ""
    empty = AnalysisExportResult(
        blob=None,
        files=(),
        n_records=0,
        size_bytes=0,
        date_from=start,
        date_to=end,
    )
    if not start or not end or start > end:
        return empty

    root = ledger_dir(state_dir)
    members: List[Tuple[str, str]] = []  # (arcname, jsonl body)
    n_records = 0
    for month in _months_spanning(start, end):
        path = root / f"{month}.jsonl"
        if not path.is_file():
            continue
        try:
            raw_lines = path.read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        kept: List[str] = []
        for line in raw_lines:
            text = line.strip()
            if not text:
                continue
            try:
                row = json.loads(text)
            except json.JSONDecodeError:
                continue
            if not isinstance(row, dict):
                continue
            day = _normalize_day(row.get("date"))
            if day is None or day < start or day > end:
                continue
            kept.append(json.dumps(row, ensure_ascii=False))
        if not kept:
            continue
        body = "\n".join(kept) + "\n"
        members.append((f"{LEDGER_SUBDIR}/{month}.jsonl", body))
        n_records += len(kept)

    if not members:
        return empty

    buf = io.BytesIO()
    names: List[str] = []
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for arc, body in members:
            zf.writestr(arc, body.encode("utf-8"))
            names.append(arc)
    data = buf.getvalue()
    return AnalysisExportResult(
        blob=data,
        files=tuple(names),
        n_records=n_records,
        size_bytes=len(data),
        date_from=start,
        date_to=end,
    )
