"""Layer-4 ops health aggregators + pure parity classification (no BTM import)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union

PathLike = Union[str, Path]

OK_STATUSES = frozenset({"EXECUTED", "RESERVED_OK", "AUTO_ORDER_OK", "CANCELLED_OK"})
BAD_STATUSES = frozenset({"MISSING", "QTY_MISMATCH", "MISMATCH"})
SLIPPAGE_ALERT_BP = 20.0


@dataclass
class FulfillmentStats:
    ok: int = 0
    bad: int = 0
    other: int = 0
    by_date: Dict[str, Dict[str, int]] = field(default_factory=dict)

    @property
    def total(self) -> int:
        return self.ok + self.bad + self.other

    @property
    def rate(self) -> float:
        return (self.ok / self.total) if self.total else 0.0


@dataclass
class SlippageEstimate:
    ticker: str
    side: str
    ref_px: float
    fill_px: float
    bp: float
    alert: bool
    date: str = ""


@dataclass
class IntegritySummary:
    truncated_bars_total: int = 0
    index_gate_warnings: List[Dict[str, Any]] = field(default_factory=list)
    fractional_events: int = 0
    ignored_events: int = 0


@dataclass
class ParityRow:
    ticker: str
    bucket: str  # INTENDED_OVERRIDE | ENGINE_DRIFT | MATCH
    detail: str = ""
    live_action: Optional[str] = None
    btm_action: Optional[str] = None


@dataclass
class ParityReport:
    rows: List[ParityRow] = field(default_factory=list)
    status: str = "PARITY PASS"  # PARITY PASS | ENGINE_DRIFT | PARITY_SKIP

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status,
            "rows": [asdict(r) for r in self.rows],
            "n_drift": sum(1 for r in self.rows if r.bucket == "ENGINE_DRIFT"),
            "n_override": sum(1 for r in self.rows if r.bucket == "INTENDED_OVERRIDE"),
        }


def _iter_trace_lines(audit_dir: PathLike) -> Iterable[Tuple[str, Dict[str, Any]]]:
    traces = Path(audit_dir) / "traces"
    if not traces.exists():
        return
    for path in sorted(traces.glob("*.jsonl")):
        date = path.name.split("_run")[0]
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    yield date, json.loads(line)
                except json.JSONDecodeError:
                    continue


def aggregate_fulfillment(audit_dir: PathLike) -> FulfillmentStats:
    """Aggregate verify statuses from Layer-2 traces."""
    stats = FulfillmentStats()
    for date, event in _iter_trace_lines(audit_dir) or []:
        verify = event.get("verify") or {}
        items = verify.get("items") if isinstance(verify, dict) else None
        if not items:
            continue
        day = stats.by_date.setdefault(date, {"ok": 0, "bad": 0, "other": 0})
        for item in items:
            status = str((item or {}).get("status") or "")
            if status in OK_STATUSES:
                stats.ok += 1
                day["ok"] += 1
            elif status in BAD_STATUSES:
                stats.bad += 1
                day["bad"] += 1
            else:
                stats.other += 1
                day["other"] += 1
    return stats


def estimate_fill_price(
    old_shares: float,
    old_avg: float,
    new_shares: float,
    new_avg: float,
) -> Optional[float]:
    """Implied fill from avg/qty change: (new_avg*new_sh - old_avg*old_sh) / delta_sh."""
    delta = float(new_shares) - float(old_shares)
    if abs(delta) < 1e-12:
        return None
    numer = float(new_avg) * float(new_shares) - float(old_avg) * float(old_shares)
    return numer / delta


def slippage_bp(ref_px: float, fill_px: float, *, side: str = "BUY") -> float:
    """Buy: (fill/ref - 1)*1e4; Sell: (ref/fill - 1)*1e4 (adverse positive)."""
    if ref_px <= 0 or fill_px <= 0:
        return 0.0
    if str(side).upper() == "SELL":
        return (float(ref_px) / float(fill_px) - 1.0) * 1e4
    return (float(fill_px) / float(ref_px) - 1.0) * 1e4


def estimate_slippage_rows(
    trades: Sequence[Mapping[str, Any]],
    *,
    alert_bp: float = SLIPPAGE_ALERT_BP,
) -> List[SlippageEstimate]:
    """Compute slippage rows from trade dicts with old/new avg/shares + ref_px."""
    out: List[SlippageEstimate] = []
    for t in trades:
        fill = estimate_fill_price(
            float(t.get("old_shares") or 0),
            float(t.get("old_avg") or 0),
            float(t.get("new_shares") or 0),
            float(t.get("new_avg") or 0),
        )
        ref = float(t.get("ref_px") or 0)
        if fill is None or ref <= 0:
            continue
        side = str(t.get("side") or "BUY").upper()
        bp = slippage_bp(ref, fill, side=side)
        out.append(
            SlippageEstimate(
                ticker=str(t.get("ticker") or ""),
                side=side,
                ref_px=ref,
                fill_px=float(fill),
                bp=float(bp),
                alert=abs(bp) > float(alert_bp),
                date=str(t.get("date") or ""),
            )
        )
    return out


def summarize_integrity(
    *,
    truncated_bars: int = 0,
    regime_payloads: Optional[Sequence[Mapping[str, Any]]] = None,
    fractional_events: int = 0,
    ignored_events: int = 0,
) -> IntegritySummary:
    warnings: List[Dict[str, Any]] = []
    for payload in regime_payloads or []:
        ig = (payload or {}).get("index_gate") or {}
        for mkt, row in ig.items():
            if isinstance(row, dict) and row.get("warning"):
                warnings.append({"market": mkt, **row})
    return IntegritySummary(
        truncated_bars_total=int(truncated_bars),
        index_gate_warnings=warnings,
        fractional_events=int(fractional_events),
        ignored_events=int(ignored_events),
    )


def load_integrity_from_state(state_dir: PathLike, audit_dir: PathLike) -> IntegritySummary:
    """Best-effort integrity from latest_meta + regime JSON + traces."""
    state = Path(state_dir)
    truncated = 0
    regimes: List[Mapping[str, Any]] = []
    meta_path = state / "latest_meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        truncated = int(meta.get("truncated_bars") or 0)
        rj = meta.get("regime_json")
        if rj and Path(rj).exists():
            regimes.append(json.loads(Path(rj).read_text(encoding="utf-8")))
    snap_dir = state / "daily_snapshots"
    if snap_dir.exists():
        for path in snap_dir.glob("*_regime.json"):
            try:
                regimes.append(json.loads(path.read_text(encoding="utf-8")))
            except Exception:
                continue
    frac = 0
    ignored = 0
    for _, event in _iter_trace_lines(audit_dir) or []:
        extras = event.get("hts_warnings") or event.get("extras") or {}
        if isinstance(extras, dict):
            fh = extras.get("fractional_holdings") or []
            ig = extras.get("ignored_holdings") or extras.get("ignored") or []
            if isinstance(fh, list):
                frac += len(fh)
            if isinstance(ig, list):
                ignored += len(ig)
    return summarize_integrity(
        truncated_bars=truncated,
        regime_payloads=regimes,
        fractional_events=frac,
        ignored_events=ignored,
    )


def _action_key(row: Mapping[str, Any]) -> Tuple[str, str]:
    return (str(row.get("ticker") or ""), str(row.get("action") or "").upper())


def classify_parity_rows(
    live_actions: Sequence[Mapping[str, Any]],
    btm_actions: Sequence[Mapping[str, Any]],
    *,
    rejected: Optional[Sequence[str]] = None,
    tick_rounded: Optional[Set[str]] = None,
    skipped: bool = False,
) -> ParityReport:
    """Classify live vs BTM normalized action maps.

    Each action dict: ``{ticker, action, qty?}``.
    """
    if skipped:
        return ParityReport(status="PARITY_SKIP", rows=[])

    rejected_set = {str(t) for t in (rejected or [])}
    tick_set = set(tick_rounded or [])
    live_map = {_action_key(a): a for a in live_actions}
    btm_map = {_action_key(a): a for a in btm_actions}
    keys = sorted(set(live_map) | set(btm_map))
    rows: List[ParityRow] = []

    for key in keys:
        live = live_map.get(key)
        btm = btm_map.get(key)
        ticker, action = key
        if live and not btm:
            if ticker in rejected_set or str(live.get("reason_code") or "") == "HUMAN_REJECTED":
                rows.append(
                    ParityRow(
                        ticker,
                        "INTENDED_OVERRIDE",
                        "human reject / live-only",
                        live_action=action,
                    )
                )
            elif ticker in tick_set:
                rows.append(
                    ParityRow(
                        ticker,
                        "INTENDED_OVERRIDE",
                        "tick rounding live-only",
                        live_action=action,
                    )
                )
            else:
                rows.append(
                    ParityRow(
                        ticker,
                        "ENGINE_DRIFT",
                        "live-only action",
                        live_action=action,
                    )
                )
            continue
        if btm and not live:
            if ticker in rejected_set:
                rows.append(
                    ParityRow(
                        ticker,
                        "INTENDED_OVERRIDE",
                        "rejected on live",
                        btm_action=action,
                    )
                )
            else:
                rows.append(
                    ParityRow(
                        ticker,
                        "ENGINE_DRIFT",
                        "btm-only action",
                        btm_action=action,
                    )
                )
            continue
        # both present
        lq = live.get("qty") if live else None
        bq = btm.get("qty") if btm else None
        if lq is not None and bq is not None and int(lq) != int(bq):
            if ticker in tick_set or action in {"BUY", "NEW_ENTRY", "READMIT"}:
                # buy qty may differ when target_value matches (BTM defers sizing)
                if action in {"BUY", "NEW_ENTRY", "READMIT"}:
                    rows.append(
                        ParityRow(
                            ticker,
                            "INTENDED_OVERRIDE",
                            f"qty live={lq} btm={bq}",
                            live_action=action,
                            btm_action=action,
                        )
                    )
                else:
                    rows.append(
                        ParityRow(
                            ticker,
                            "ENGINE_DRIFT",
                            f"qty live={lq} btm={bq}",
                            live_action=action,
                            btm_action=action,
                        )
                    )
            else:
                rows.append(
                    ParityRow(
                        ticker,
                        "ENGINE_DRIFT",
                        f"qty live={lq} btm={bq}",
                        live_action=action,
                        btm_action=action,
                    )
                )
        else:
            rows.append(
                ParityRow(
                    ticker,
                    "MATCH",
                    "ok",
                    live_action=action,
                    btm_action=action,
                )
            )

    n_drift = sum(1 for r in rows if r.bucket == "ENGINE_DRIFT")
    status = "PARITY PASS" if n_drift == 0 else "ENGINE_DRIFT"
    return ParityReport(rows=rows, status=status)


def build_ops_dashboard(
    audit_dir: PathLike,
    state_dir: PathLike,
    *,
    slippage_trades: Optional[Sequence[Mapping[str, Any]]] = None,
) -> Dict[str, Any]:
    """Aggregate Layer-4 dashboard payload for Tab 3."""
    ful = aggregate_fulfillment(audit_dir)
    slips = estimate_slippage_rows(slippage_trades or [])
    integ = load_integrity_from_state(state_dir, audit_dir)
    return {
        "fulfillment": {
            "ok": ful.ok,
            "bad": ful.bad,
            "other": ful.other,
            "rate": ful.rate,
            "by_date": ful.by_date,
        },
        "slippage": [asdict(s) for s in slips],
        "slippage_alerts": [asdict(s) for s in slips if s.alert],
        "integrity": asdict(integ),
    }
