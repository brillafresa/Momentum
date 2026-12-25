#!/usr/bin/env python3
"""Repair OUT liquidation_days_passed after same-day recommit inflation.

Default is dry-run (writes nothing). ``--apply`` copies ``portfolio_state.json``
to a timestamped ``.bak`` then writes repaired days. ``last_liq_asof`` stays
None unless ``--set-last-asof`` is given; the dry-run table still prints the
prior fill date so a same-day re-reconcile is not confused with a new slice.

Does not import Streamlit. Safe to run against a copied ledger in tests.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from strategy.models import OutReason, PortfolioState, SlotStatus  # noqa: E402
from strategy.rules import ChampionRules  # noqa: E402
from strategy.state_reconciler import load_portfolio_state, save_portfolio_state  # noqa: E402

LARGE_THRESHOLD_KRW = 1_000_000.0
OUT_REASONS = {OutReason.SELL_TREND.value, OutReason.SELL_FORCE.value}


@dataclass
class RepairRow:
    """One OUT name in the repair table."""

    ticker: str
    name: str
    market: str
    start_date: str
    start_shares: int
    current_shares: int
    daily_slice: int
    sold_shares: int
    current_days: int
    estimated_days: int
    last_liq_asof_to_set: Optional[str]
    prior_fill_date: Optional[str]
    share_days: Optional[int]
    ops_decrease_days: Optional[int]
    warning: str = ""


def _kst_stamp() -> str:
    try:
        from zoneinfo import ZoneInfo

        return datetime.now(tz=ZoneInfo("Asia/Seoul")).strftime("%Y%m%dT%H%M%S")
    except Exception:
        return datetime.now().strftime("%Y%m%dT%H%M%S")


def _daily_slice(start_shares: int, days: int) -> int:
    if start_shares <= 0:
        return 0
    return max(1, int(math.ceil(start_shares / float(days))))


def _iter_jsonl(ops_dir: Path) -> Iterable[Dict[str, Any]]:
    if not ops_dir.is_dir():
        return
    for path in sorted(ops_dir.glob("*.jsonl")):
        try:
            text = path.read_text(encoding="utf-8")
        except OSError:
            continue
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(rec, dict):
                yield rec


def _position_shares(record: Mapping[str, Any], ticker: str) -> Optional[int]:
    """Prefer morning pre-commit holdings; fall back to post snapshot."""
    for key in ("portfolio_pre", "portfolio_post"):
        block = record.get(key) or {}
        for row in block.get("positions") or []:
            if str(row.get("ticker") or "") == ticker:
                try:
                    return int(row.get("shares") or 0)
                except (TypeError, ValueError):
                    return None
    pre_holdings = record.get("pre_holdings") or {}
    if ticker in pre_holdings:
        try:
            return int(float(pre_holdings[ticker]))
        except (TypeError, ValueError):
            return None
    return None


def share_history_from_ops(
    ops_dir: Path,
    ticker: str,
    *,
    start_date: str = "",
) -> List[Tuple[str, int]]:
    """Return ``[(date, shares)]`` using the last commit of each calendar date."""
    by_date: Dict[str, Tuple[int, int]] = {}
    for rec in _iter_jsonl(ops_dir):
        if str(rec.get("event") or "") != "commit":
            continue
        date = str(rec.get("date") or "")[:10]
        if not date:
            continue
        if start_date and date < start_date[:10]:
            continue
        shares = _position_shares(rec, ticker)
        if shares is None:
            continue
        run_id = int(rec.get("run_id") or 0)
        prev = by_date.get(date)
        if prev is None or run_id >= prev[0]:
            by_date[date] = (run_id, shares)
    return [(d, by_date[d][1]) for d in sorted(by_date)]


def ops_decrease_stats(history: Sequence[Tuple[str, int]]) -> Tuple[int, Optional[str]]:
    """Count dates whose shares fell versus the previous observed date."""
    decreases = 0
    prior_fill: Optional[str] = None
    prev: Optional[int] = None
    for date, shares in history:
        if prev is not None and shares < prev:
            decreases += 1
            prior_fill = date
        prev = shares
    return decreases, prior_fill


def estimate_days(
    *,
    start_val_krw: float,
    start_shares: int,
    current_shares: int,
    ops_decrease_days: Optional[int],
    rules: Optional[ChampionRules] = None,
) -> Tuple[int, int, Optional[int], str]:
    """Return ``(estimated_days, daily_slice, share_days, warning)``.

    Large names (start value > 1,000,000): ``round((start-current)/daily_qty)``,
    cross-checked against ops_performance decrease days.
    Small names: ops decrease days, clamped to ``0 <= days < 20``.
    """
    rules = rules or ChampionRules()
    sold = max(0, int(start_shares) - int(current_shares))
    warning = ""
    if float(start_val_krw or 0.0) > float(LARGE_THRESHOLD_KRW):
        daily = _daily_slice(int(start_shares), int(rules.liquidation_days))
        share_days = int(round(sold / float(daily))) if daily else 0
        estimated = share_days
        if ops_decrease_days is not None and ops_decrease_days != share_days:
            warning = (
                f"mismatch ops_decrease_days={ops_decrease_days} "
                f"share_days={share_days}"
            )
        return estimated, daily, share_days, warning
    daily = 0
    raw = 0 if ops_decrease_days is None else int(ops_decrease_days)
    estimated = max(0, min(int(rules.liquidation_days) - 1, raw))
    if ops_decrease_days is None:
        warning = "ops_performance decrease days unavailable; estimated 0"
    return estimated, daily, None, warning


def scan_out_positions(
    state: PortfolioState,
    ops_dir: Path,
    *,
    set_last_asof: Optional[str] = None,
    rules: Optional[ChampionRules] = None,
) -> List[RepairRow]:
    """Build repair rows for every OUT SELL_TREND / SELL_FORCE name."""
    rules = rules or ChampionRules()
    rows: List[RepairRow] = []
    for ticker, pos in sorted(state.positions.items(), key=lambda kv: kv[0]):
        if pos.slot_status != SlotStatus.OUT.value:
            continue
        if pos.out_reason not in OUT_REASONS:
            continue
        start_shares = int(pos.liquidation_start_shares or pos.shares or 0)
        current_shares = int(pos.shares or 0)
        start_date = str(pos.liquidation_start_date or "")
        history = share_history_from_ops(ops_dir, ticker, start_date=start_date)
        ops_days, prior_fill = ops_decrease_stats(history)
        if not history:
            ops_days_opt: Optional[int] = None
        else:
            ops_days_opt = ops_days
        estimated, daily, share_days, warning = estimate_days(
            start_val_krw=float(pos.liquidation_start_val_krw or 0.0),
            start_shares=start_shares,
            current_shares=current_shares,
            ops_decrease_days=ops_days_opt,
            rules=rules,
        )
        last_to_set = str(set_last_asof).strip() if set_last_asof else None
        rows.append(
            RepairRow(
                ticker=ticker,
                name=str(pos.name or ""),
                market=str(pos.market or ""),
                start_date=start_date,
                start_shares=start_shares,
                current_shares=current_shares,
                daily_slice=daily,
                sold_shares=max(0, start_shares - current_shares),
                current_days=int(pos.liquidation_days_passed or 0),
                estimated_days=int(estimated),
                last_liq_asof_to_set=last_to_set,
                prior_fill_date=prior_fill,
                share_days=share_days,
                ops_decrease_days=ops_days_opt,
                warning=warning,
            )
        )
    return rows


def format_table(rows: Sequence[RepairRow]) -> str:
    """Human-readable repair table."""
    headers = [
        "ticker",
        "name",
        "market",
        "start_date",
        "start_shares",
        "current_shares",
        "daily_slice",
        "sold_shares",
        "current_days",
        "estimated_days",
        "last_liq_asof_to_set",
        "prior_fill_date",
        "warning",
    ]
    lines = ["\t".join(headers)]
    for row in rows:
        lines.append(
            "\t".join(
                [
                    row.ticker,
                    row.name,
                    row.market,
                    row.start_date,
                    str(row.start_shares),
                    str(row.current_shares),
                    str(row.daily_slice),
                    str(row.sold_shares),
                    str(row.current_days),
                    str(row.estimated_days),
                    "" if row.last_liq_asof_to_set is None else row.last_liq_asof_to_set,
                    "" if row.prior_fill_date is None else row.prior_fill_date,
                    row.warning,
                ]
            )
        )
    return "\n".join(lines)


def apply_repair(
    state: PortfolioState,
    rows: Sequence[RepairRow],
) -> PortfolioState:
    """Return a copy with estimated days and chosen last_liq_asof written."""
    nxt = state.copy()
    by_ticker = {r.ticker: r for r in rows}
    for ticker, row in by_ticker.items():
        pos = nxt.positions.get(ticker)
        if pos is None:
            continue
        pos.liquidation_days_passed = int(row.estimated_days)
        pos.last_liq_asof = row.last_liq_asof_to_set
    return nxt


def backup_ledger(path: Path) -> Path:
    """Copy ledger to ``<name>.<timestamp>.bak`` beside the original."""
    bak = path.with_name(f"{path.name}.{_kst_stamp()}.bak")
    shutil.copy2(path, bak)
    return bak


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Repair inflated OUT liquidation_days_passed (default dry-run)."
    )
    p.add_argument(
        "--state",
        type=Path,
        default=ROOT / "state" / "portfolio_state.json",
        help="portfolio_state.json path",
    )
    p.add_argument(
        "--ops-dir",
        type=Path,
        default=ROOT / "state" / "ops_performance",
        help="ops_performance JSONL directory",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Print the repair table and write nothing (default when --apply is absent).",
    )
    p.add_argument(
        "--apply",
        action="store_true",
        help="Backup the ledger then write repaired days.",
    )
    p.add_argument(
        "--set-last-asof",
        default=None,
        help="Write this YYYY-MM-DD into last_liq_asof. Default leaves last_liq_asof as None.",
    )
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    apply = bool(args.apply) and not bool(args.dry_run)
    state_path = Path(args.state)
    if not state_path.is_file():
        print(f"missing ledger: {state_path}", file=sys.stderr)
        return 2
    state = load_portfolio_state(state_path)
    rows = scan_out_positions(
        state,
        Path(args.ops_dir),
        set_last_asof=args.set_last_asof,
    )
    print("last_liq_asof default: None")
    print(
        "prior_fill_date is the last ops_performance date whose shares decreased. "
        "Pass --set-last-asof DATE so a same-day re-reconcile does not treat an "
        "already-filled day as a new slice."
    )
    print(format_table(rows))
    for row in rows:
        if row.warning:
            print(f"WARN {row.ticker}: {row.warning}", file=sys.stderr)
        if row.prior_fill_date:
            print(
                f"NOTE {row.ticker}: prior fill date {row.prior_fill_date}",
                file=sys.stderr,
            )
    if not apply:
        print("dry-run: wrote nothing")
        return 0
    bak = backup_ledger(state_path)
    repaired = apply_repair(state, rows)
    save_portfolio_state(repaired, state_path)
    print(f"applied: backup {bak}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
