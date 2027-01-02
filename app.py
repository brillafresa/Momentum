# KRW Momentum Radar - v6.1.22
"""v6 execution cockpit — 4-tab Streamlit UI (upload · portfolio · audit · batch/continuity)."""

from __future__ import annotations

import json
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import pandas as pd
import streamlit as st

from adapters.ui_data_bundle import (
    DETAIL_ATOM_CACHE_KEY,
    DETAIL_INDEX_KEY,
    DETAIL_SELECT_KEY,
    build_detail_view_atom,
    detail_nav_symbol,
    fingerprint_price_panel,
    reconcile_detail_selection,
    symbols_for_detail_chart_scale,
)
from analysis_utils import build_prices_krw_from_symbols
from strategy.audit_logger import archive_inputs, next_run_id, write_decision_trace
from strategy.audit_report import build_ops_dashboard
from strategy.decision_engine import run_daily_decision
from strategy.hts_parser import HtsPaths, load_name_symbol_map, parse_hts_bundle
from strategy.hts_slot_validate import first_hts_upload_error
from strategy.models import ExecutionPlan, OrderUrgency, PortfolioState, Side, TrailingAutoDiff
from strategy.ops_performance import (
    append_ops_record,
    build_commit_record,
    build_verify_record,
    list_ledger_months,
    pack_ops_performance_range,
)
from strategy.completed_bars import last_completed_session_date
from strategy.order_planner import build_execution_plan, round_tick
from strategy.reservation_net import filter_intents_against_reservations
from strategy.rules import ChampionRules
from strategy.state_reconciler import (
    holdings_from_parse,
    load_portfolio_state,
    reconcile_state,
    save_portfolio_state,
)
from strategy.verifier import (
    holdings_qty_snapshot,
    resolve_verify_pre_parse,
    verify_execution,
)
from ui.charts import (
    DEFAULT_CHART_PERIOD,
    detail_option_labels,
    display_name_for_symbol,
    make_comparison_fig,
    make_detail_price_fig,
    make_drawdown_fig,
    shared_drawdown_range,
    shared_rebased_log_range,
    sort_symbols_by_fms,
)
from ui.checklist_order import sort_checklist_items
from ui.hts_upload_gate import (
    MSG_SECTION1_NO_UPLOADS,
    commit_not_ready_message,
    format_restore_status,
    missing_0621_0655_error,
    primary_balance_cash_present,
)
from ui.human_labels import format_gates_us_kr, format_slot_status, label_verify_status
from ui.ticker_names import (
    clean_display_name,
    ensure_symbol_names,
    load_symbol_names_cache,
    merge_ticker_names,
    names_from_hts_parse,
    names_from_name_to_symbol,
    names_from_portfolio,
    names_from_snapshot,
    names_from_universe_csv,
)
from ui.commit_cancel import (
    cancel_committed_instruction,
    commit_cancel_block_reason,
    portfolio_state_pre_path,
    resolve_same_day_reconcile_prior,
    same_day_trail_fill_inputs,
)
from ui.session_store import (
    apply_rejected_asof_release,
    apply_skip_checkbox,
    bump_plan_generation,
    candidate_review_panel_visible,
    checklist_ids_for_plan,
    checklist_item_id,
    checklist_widget_key,
    entry_candidates_from_decision,
    load_session,
    load_settings,
    rejected_tickers_for_review_panel,
    retain_checked_ids_for_plan,
    save_session,
    save_settings,
    snapshot_rejected_market_asof,
    toggle_checked,
)
from adapters.ops_continuity import pack_continuity, unpack_continuity_bytes

ROOT = Path(__file__).resolve().parent
STATE_DIR = ROOT / "state"
AUDIT_DIR = ROOT / "audit"
NAME_MAP_PATH = ROOT / "korean_universe.csv"
SYMBOL_NAMES_CACHE_PATH = ROOT / "symbol_names_cache.json"
SCREENED_UNIVERSE_PATH = ROOT / "screened_universe.csv"

st.set_page_config(page_title="KRW Momentum Radar v6.1.22", page_icon="⚡", layout="wide")
# Tighten Streamlit chrome — default block-container top padding leaves a large blank above the title.
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.0rem !important;
        padding-bottom: 1.0rem !important;
        padding-left: 1.5rem !important;
        padding-right: 1.5rem !important;
    }
    h1 {
        margin-top: 0 !important;
        margin-bottom: 0.35rem !important;
        padding-top: 0 !important;
        font-size: 1.55rem !important;
    }
    h2, h3 {
        margin-top: 0.55rem !important;
        margin-bottom: 0.3rem !important;
    }
    div[data-testid="stMetric"] {
        background: transparent;
        padding: 0.1rem 0.25rem !important;
    }
    div[data-testid="stMetric"] label { font-size: 0.78rem !important; }
    div[data-testid="stMetric"] [data-testid="stMetricValue"] { font-size: 1.05rem !important; }
    div[data-testid="stVerticalBlock"] > div { gap: 0.35rem !important; }
    .stTabs [data-baseweb="tab-panel"] { padding-top: 0.5rem !important; }
    div[data-testid="stCaptionContainer"] { margin-top: 0.1rem !important; }
    hr { margin: 0.4rem 0 !important; }
    </style>
    """,
    unsafe_allow_html=True,
)
st.title("⚡ KRW Momentum Radar v6.1.22")


def _on_detail_nav(sym: str, idx: int) -> None:
    """Set detail selectbox state in an ``on_click`` callback (before widgets)."""
    st.session_state[DETAIL_SELECT_KEY] = sym
    st.session_state[DETAIL_INDEX_KEY] = idx


def _today_kst() -> str:
    try:
        from zoneinfo import ZoneInfo

        return datetime.now(tz=ZoneInfo("Asia/Seoul")).strftime("%Y-%m-%d")
    except Exception:
        return datetime.now().strftime("%Y-%m-%d")


def _format_batch_run_at(raw: Any) -> str:
    """Compact KST stamp from ``latest_meta.run_at_kst`` (e.g. ``12-14 07:07``)."""
    text = str(raw or "").strip()
    if not text:
        return "—"
    try:
        # Accept ISO with offset; drop fractional seconds for display.
        cleaned = text.replace("Z", "+00:00")
        if "." in cleaned:
            head, rest = cleaned.split(".", 1)
            # keep timezone after fractional part if present
            tz = ""
            for sep in ("+", "-"):
                # timezone on the fractional side: 128572+09:00
                if sep in rest[1:] or (sep == "+" and "+" in rest):
                    idx = rest.rfind("+") if "+" in rest else rest.rfind("-")
                    if idx > 0:
                        tz = rest[idx:]
                        break
            cleaned = head + tz
        dt = datetime.fromisoformat(cleaned)
        return dt.strftime("%m-%d %H:%M")
    except Exception:
        return text[:16]


def _load_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _load_batch_context() -> Dict[str, Any]:
    meta = _load_json(STATE_DIR / "latest_meta.json")
    regime = {}
    rj = meta.get("regime_json")
    if rj:
        regime = _load_json(Path(rj))
    elif meta.get("snapshot_date"):
        regime = _load_json(
            STATE_DIR / "daily_snapshots" / f"{meta['snapshot_date']}_regime.json"
        )
    snap = pd.DataFrame()
    day = str(meta.get("snapshot_date") or "")
    pq = STATE_DIR / "daily_snapshots" / f"{day}.parquet"
    if pq.exists():
        snap = pd.read_parquet(pq)
        if "Symbol" in snap.columns:
            snap = snap.set_index("Symbol")
    # P1-1: snapshot MED3 includes today's completed close because the watch
    # order registered from this snapshot is for the next session.
    # Initial holdings keep the snapshot MED3 without an entry_date filter,
    # because their ledger entry_date is the cockpit init date. New fills
    # accumulate only completed post-entry closes in post_entry_closes to
    # match BTM. Trailing arming is re-checked daily on today's MED3 >=
    # avg * 1.10, so a pullback can produce a watch-order DELETE.
    return {"meta": meta, "regime": regime, "snapshot": snap, "day": day}


def _save_upload(uploaded, dest_dir: Path, name: str) -> Optional[Path]:
    if uploaded is None:
        return None
    dest_dir.mkdir(parents=True, exist_ok=True)
    path = dest_dir / name
    path.write_bytes(uploaded.getvalue())
    return path


def _plan_from_dict(raw: Optional[Dict[str, Any]]) -> Optional[ExecutionPlan]:
    if not raw:
        return None
    from strategy.models import OrderIntent

    def intents(key: str) -> List:
        return [OrderIntent(**x) for x in (raw.get(key) or [])]

    autos = [TrailingAutoDiff(**x) for x in (raw.get("trailing_auto_orders") or [])]
    def cancel_rows(key: str) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for item in raw.get(key) or []:
            if isinstance(item, Mapping):
                out.append(dict(item))
            elif item:
                out.append({"ticker": str(item)})
        return out

    return ExecutionPlan(
        emergency_sells=intents("emergency_sells"),
        scheduled_sells=intents("scheduled_sells"),
        scheduled_buys=intents("scheduled_buys"),
        trailing_auto_orders=autos,
        cancel_buy_reservations=cancel_rows("cancel_buy_reservations"),
        cancel_sell_reservations=cancel_rows("cancel_sell_reservations"),
        rp_sells=intents("rp_sells"),
    )


def _verify_table_rows(items: Any) -> List[Dict[str, str]]:
    """Map verify items (objects or saved dicts) to the operator table."""
    cat = {
        "sell": "매도",
        "buy": "매수",
        "auto": "감시",
        "cancel_buy": "예약매수취소",
        "cancel_sell": "예약매도취소",
        "rp_sell": "외화RP매도",
    }
    rows: List[Dict[str, str]] = []
    for item in items or []:
        if isinstance(item, Mapping):
            ticker = str(item.get("ticker") or "")
            category = str(item.get("category") or "")
            status = str(item.get("status") or "")
            detail = str(item.get("detail") or "")
        else:
            ticker = str(getattr(item, "ticker", "") or "")
            category = str(getattr(item, "category", "") or "")
            status = str(getattr(item, "status", "") or "")
            detail = str(getattr(item, "detail", "") or "")
        rows.append(
            {
                "종목": ticker,
                "구분": cat.get(category, category),
                "상태": label_verify_status(status),
                "내용": detail,
            }
        )
    return rows


def _upload_stage(day: str) -> Path:
    return STATE_DIR / "uploads" / day


def _loaded_watch_markets(paths: HtsPaths) -> tuple:
    """KR/US whose 8570/9380 files were actually present this round."""
    out = []
    if getattr(paths, "auto_kr_8570", None) is not None:
        out.append("KR")
    if getattr(paths, "auto_us_9380", None) is not None:
        out.append("US")
    return tuple(out)


def _same_day_reconcile_kwargs(
    *,
    day: str,
    session: Dict[str, Any],
    parsed: Any,
    watch_markets: Sequence[str],
) -> Dict[str, Any]:
    """Trail-fill evidence for a same-day re-reconcile from the pre ledger."""
    name_map = load_name_symbol_map(NAME_MAP_PATH)
    evidence = same_day_trail_fill_inputs(
        audit_dir=AUDIT_DIR,
        state_dir=STATE_DIR,
        date=day,
        name_map=name_map,
        committed=bool(session.get("committed")),
        run_id=session.get("run_id"),
    )
    return {
        "committed_plan": evidence.get("committed_plan"),
        "prior_auto_orders": evidence.get("prior_auto_orders") or [],
        "current_auto_orders": list(getattr(parsed, "auto_orders", None) or []),
        "current_watch_markets": tuple(watch_markets or ()),
    }


def _primary_upload_paths(day: str) -> HtsPaths:
    stage = _upload_stage(day)
    return HtsPaths(
        balance_0621=stage / "0621_balance.csv" if (stage / "0621_balance.csv").exists() else None,
        cash_0655=stage / "0655_cash.csv" if (stage / "0655_cash.csv").exists() else None,
        auto_kr_8570=stage / "8570_auto_kr.csv" if (stage / "8570_auto_kr.csv").exists() else None,
        auto_us_9380=stage / "9380_auto_us.csv" if (stage / "9380_auto_us.csv").exists() else None,
        reserve_kr_0632=stage / "0632_reserve_kr.csv"
        if (stage / "0632_reserve_kr.csv").exists()
        else None,
        reserve_us_9453=stage / "9453_reserve_us.csv"
        if (stage / "9453_reserve_us.csv").exists()
        else None,
    )


def _fallback_reserve_paths(day: str) -> tuple[Optional[Path], Optional[Path]]:
    """Prefer today's primary uploads; else latest verify dumps (incl. prior day)."""
    primary = _primary_upload_paths(day)
    kr = primary.reserve_kr_0632
    us = primary.reserve_us_9453
    if kr is not None and us is not None:
        return kr, us
    uploads = STATE_DIR / "uploads"
    # newest verify folders first
    verify_dirs = sorted(
        [p for p in uploads.glob("*_verify") if p.is_dir()],
        key=lambda p: p.name,
        reverse=True,
    )
    for folder in verify_dirs:
        kr_c = folder / "0632.csv"
        us_c = folder / "9453.csv"
        if kr is None and kr_c.exists():
            kr = kr_c
        if us is None and us_c.exists():
            us = us_c
        if kr is not None and us is not None:
            break
    return kr, us


def _build_plan(
    decision,
    parsed,
    *,
    asof: Optional[str] = None,
    market_asof: Optional[Mapping[str, Any]] = None,
    snapshot: Any = None,
) -> ExecutionPlan:
    """Build plan with open 0632/9453 reservations netted out."""
    day = asof or getattr(decision.next_state, "asof", None) or ""
    return build_execution_plan(
        decision.intents,
        decision.next_state,
        parsed.auto_orders,
        rules=ChampionRules(),
        open_reservations=list(getattr(parsed, "reservations", None) or []),
        asof=day or None,
        market_asof=market_asof,
        available_cash_krw=float(getattr(parsed, "available_cash_krw", 0.0) or 0.0),
        auto_rp_cash_krw=float(getattr(parsed, "auto_rp_cash_krw", 0.0) or 0.0),
        ignored_holdings=list(getattr(parsed, "ignored_holdings", None) or []),
        snapshot=snapshot,
        holdings=list(getattr(parsed, "holdings", None) or []),
    )


def _live_gates(regime_gates: Mapping[str, Any]) -> Dict[str, Any]:
    """Always use current batch regime gates for decisions (no sticky BRAKE)."""
    return dict(regime_gates or {})


def _sync_rejected_to_market_asof(
    session: Dict[str, Any],
    today: str,
    meta: Optional[Mapping[str, Any]] = None,
) -> bool:
    """Drop Skips whose KR or US completed-session date has advanced."""
    return apply_rejected_asof_release(session, _decision_market_asof(today, meta))


def _decision_market_asof(today: str, meta: Optional[Mapping[str, Any]] = None) -> Dict[str, str]:
    """KR/US as-of dates for liquidation day counting; fallback is calendar today."""
    src = dict(meta or {})
    if not src:
        src = _load_json(STATE_DIR / "latest_meta.json")
    kr = str(src.get("kr_asof_date") or "").strip() or today
    us = str(src.get("us_asof_date") or "").strip() or today
    return {"KR": kr, "US": us}


def _valid_session_date(raw: object) -> str:
    """Return YYYY-MM-DD when ``raw`` looks like a session date, else empty."""
    text = str(raw or "").strip()
    if len(text) >= 10 and text[4] in "-/.":
        return text[:10].replace("/", "-").replace(".", "-")
    return ""


def _reservation_market_asof(
    meta: Optional[Mapping[str, Any]] = None,
    *,
    now_kst: Optional[datetime] = None,
) -> Dict[str, str]:
    """KR/US closed-session dates used to expire 0632/9453 rows after the close.

    Never falls back to calendar today. Morning 08:30 with empty meta keeps
    today's reservation open because the last completed session is the prior day.
    """
    completed = {
        "KR": last_completed_session_date("KR", now_kst).isoformat(),
        "US": last_completed_session_date("US", now_kst).isoformat(),
    }
    src = dict(meta) if meta is not None else {}
    if meta is None or not src:
        src = _load_json(STATE_DIR / "latest_meta.json")
    out: Dict[str, str] = {}
    for market, meta_key in (("KR", "kr_asof_date"), ("US", "us_asof_date")):
        meta_day = _valid_session_date(src.get(meta_key))
        closed = completed[market]
        out[market] = max(meta_day, closed) if meta_day else closed
    return out


def _decision_open_reservations(parsed: Any) -> list:
    """0632/9453 rows used to freeze liquidation days while a SELL is reserved."""
    return list(getattr(parsed, "reservations", None) or [])


def _rehydrate_preview_from_disk(
    *,
    day: str,
    session: Dict[str, Any],
    snap: pd.DataFrame,
    gates: Dict[str, Any],
    settings: Dict[str, Any],
    preserve_committed_plan: bool = False,
) -> bool:
    """Restore preview_parse / decision after browser refresh (session_state wipe).

    Uses last saved uploads under ``state/uploads/<day>/``. Returns True when
    ``preview_parse`` is available afterwards. After commit, keep the committed
    execution plan so a later dry-run rebuild cannot rewrite the instruction sheet.
    """
    if st.session_state.get("preview_parse") is not None:
        return True
    paths = _primary_upload_paths(day)
    if paths.balance_0621 is None or paths.cash_0655 is None:
        return False
    if paths.reserve_kr_0632 is None or paths.reserve_us_9453 is None:
        fb_kr, fb_us = _fallback_reserve_paths(day)
        paths = HtsPaths(
            balance_0621=paths.balance_0621,
            cash_0655=paths.cash_0655,
            auto_kr_8570=paths.auto_kr_8570,
            auto_us_9380=paths.auto_us_9380,
            reserve_kr_0632=paths.reserve_kr_0632 or fb_kr,
            reserve_us_9453=paths.reserve_us_9453 or fb_us,
        )
    name_map = load_name_symbol_map(NAME_MAP_PATH)
    ignored = tuple(settings.get("ignored_tickers") or ["2563"])
    parsed = parse_hts_bundle(paths, name_map, ignored_tickers=ignored)
    live_prior = load_portfolio_state(STATE_DIR / "portfolio_state.json")
    prior, from_pre = resolve_same_day_reconcile_prior(
        committed=bool(session.get("committed")),
        run_id=session.get("run_id"),
        date=day,
        audit_dir=AUDIT_DIR,
        live_state=live_prior,
        state_dir=STATE_DIR,
    )
    # P1-4: prior_snapshot stays None. Connecting yesterday's snapshot can
    # misread a partial sell as a trailing fill; overnight fills are handled
    # by 0621 reconcile.
    meta = _load_json(STATE_DIR / "latest_meta.json")
    _sync_rejected_to_market_asof(session, day, meta)
    trail_kw = (
        _same_day_reconcile_kwargs(
            day=day,
            session=session,
            parsed=parsed,
            watch_markets=_loaded_watch_markets(paths),
        )
        if from_pre
        else {}
    )
    recon = reconcile_state(
        on_share_holdings=holdings_from_parse(parsed.holdings),
        prior_state=prior,
        snapshot=snap if not snap.empty else None,
        prior_snapshot=None,
        rules=ChampionRules(),
        asof=day,
        market_asof=_decision_market_asof(day, meta),
        defer_hwm_raise=True,
        share_drop_confirms_trail=from_pre,
        **trail_kw,
    )
    live_gates = _live_gates(gates)
    res_asof = _reservation_market_asof(meta)
    decision = run_daily_decision(
        recon,
        parsed.equity_krw,
        parsed.available_cash_krw,
        snap if not snap.empty else pd.DataFrame(),
        live_gates,
        session.get("rejected_tickers") or [],
        rules=ChampionRules(),
        dry_run=True,
        asof=day,
        market_asof=_decision_market_asof(day),
        reservation_market_asof=res_asof,
        open_reservations=_decision_open_reservations(parsed),
    )
    plan = _build_plan(decision, parsed, asof=day, market_asof=res_asof, snapshot=snap)
    st.session_state["preview_parse"] = parsed
    st.session_state["preview_decision"] = decision
    st.session_state["reconciled_state"] = recon
    if preserve_committed_plan:
        committed_plan = st.session_state.get("preview_plan") or _plan_from_dict(session.get("execution_plan"))
        st.session_state["preview_plan"] = (
            committed_plan if committed_plan is not None else plan
        )
        return True
    st.session_state["preview_plan"] = plan
    session["gates"] = live_gates
    # Keep disk session summary in sync if it was wiped / stale
    session["hts_summary"] = {
        "equity_krw": parsed.equity_krw,
        "cash_krw": parsed.available_cash_krw,
        "auto_rp_cash_krw": float(getattr(parsed, "auto_rp_cash_krw", 0.0) or 0.0),
        "n_holdings": len(parsed.holdings),
        "warnings": parsed.warnings,
        "ignored": parsed.ignored_holdings,
    }
    session["execution_plan"] = plan.to_dict()
    session["reason_by_ticker"] = decision.reason_by_ticker
    return True


def _rebuild_preview_after_commit_cancel(
    *,
    day: str,
    session: Dict[str, Any],
    snap: pd.DataFrame,
    gates: Dict[str, Any],
    settings: Dict[str, Any],
) -> bool:
    """Recompute the dry-run preview from the restored pre-commit ledger.

    Uses in-memory ``preview_parse`` when present. After a browser wipe, reloads
    the first HTS upload from ``state/uploads/<day>/``. Returns True when a
    preview plan was written.
    """
    parsed = st.session_state.get("preview_parse")
    if parsed is None:
        if not _rehydrate_preview_from_disk(
            day=day,
            session=session,
            snap=snap,
            gates=gates,
            settings=settings,
            preserve_committed_plan=False,
        ):
            return False
        return st.session_state.get("preview_parse") is not None

    live_prior = load_portfolio_state(STATE_DIR / "portfolio_state.json")
    prior, from_pre = resolve_same_day_reconcile_prior(
        committed=bool(session.get("committed")),
        run_id=session.get("run_id"),
        date=day,
        audit_dir=AUDIT_DIR,
        live_state=live_prior,
        state_dir=STATE_DIR,
    )
    meta = _load_json(STATE_DIR / "latest_meta.json")
    _sync_rejected_to_market_asof(session, day, meta)
    trail_kw = (
        _same_day_reconcile_kwargs(
            day=day,
            session=session,
            parsed=parsed,
            watch_markets=_loaded_watch_markets(_primary_upload_paths(day)),
        )
        if from_pre
        else {}
    )
    recon = reconcile_state(
        on_share_holdings=holdings_from_parse(parsed.holdings),
        prior_state=prior,
        snapshot=snap if not snap.empty else None,
        prior_snapshot=None,
        rules=ChampionRules(),
        asof=day,
        market_asof=_decision_market_asof(day, meta),
        defer_hwm_raise=True,
        share_drop_confirms_trail=from_pre,
        **trail_kw,
    )
    live_gates = _live_gates(gates)
    res_asof = _reservation_market_asof(meta)
    decision = run_daily_decision(
        recon,
        parsed.equity_krw,
        parsed.available_cash_krw,
        snap if not snap.empty else pd.DataFrame(),
        live_gates,
        session.get("rejected_tickers") or [],
        rules=ChampionRules(),
        dry_run=True,
        asof=day,
        market_asof=_decision_market_asof(day),
        reservation_market_asof=res_asof,
        open_reservations=_decision_open_reservations(parsed),
    )
    plan = _build_plan(decision, parsed, asof=day, market_asof=res_asof, snapshot=snap)
    st.session_state["preview_parse"] = parsed
    st.session_state["preview_decision"] = decision
    st.session_state["preview_plan"] = plan
    st.session_state["reconciled_state"] = recon
    session["gates"] = live_gates
    session["execution_plan"] = plan.to_dict()
    session["reason_by_ticker"] = decision.reason_by_ticker
    return True


# Reason copy must match engine qty semantics (never assert 전량/일부 wrongly).
# EXIT_HARD_STOP → always full. EXIT_MISSED_TRAILING → ~40% (min 1주; may be full if tiny).
# EXIT_FMS / FORCE_LIQ / SCHEDULED_LIQ → multi-day or value-slice; scope from qty vs held.
_REASON_BUY_KO = {
    "NEW_ENTRY": "신규 편입 후보로 매수합니다",
    "READMIT": "재편입 후보로 다시 매수합니다",
    "BUY_TIER1": "1순위 매수 구간으로 매수합니다",
    "BUY_TIER2": "2순위 매수 구간으로 매수합니다",
    "HUMAN_REJECTED": "사람이 후보를 거부해 매수하지 않습니다",
}


def _sell_scope_phrase(
    *,
    qty_i: int,
    held_i: Optional[int],
    value_slice: bool,
) -> str:
    """Tail clause for sell reasons: full / partial / value-slice / neutral."""
    if value_slice:
        return "당일 목표 금액만큼 매도합니다"
    if held_i is not None and held_i > 0 and qty_i > 0:
        if qty_i >= held_i:
            return "전량 매도합니다"
        return "일부 수량을 매도합니다"
    if qty_i > 0:
        return "지시 수량만큼 매도합니다"
    return "매도합니다"


def _reason_sentence(
    code: str,
    *,
    qty_i: int = 0,
    held_i: Optional[int] = None,
    value_slice: bool = False,
) -> str:
    """Korean reason clause aligned with actual sell/buy scope."""
    c = str(code or "").strip()
    if not c:
        return "전략 규칙에 따른 주문입니다"
    if c in _REASON_BUY_KO:
        return _REASON_BUY_KO[c]

    scope = _sell_scope_phrase(qty_i=qty_i, held_i=held_i, value_slice=value_slice)

    if c == "EXIT_HARD_STOP":
        # Engine always emits full shares.
        return "하드스톱(손절) 조건에 걸려 전량 매도합니다"
    if c == "EXIT_MISSED_TRAILING":
        # Engine: ceil(shares * trail_sell_fraction≈0.40), min 1.
        if held_i is not None and held_i > 0 and qty_i > 0 and qty_i >= held_i:
            return "트레일링 매도 시점을 놓쳐 전량 매도합니다(소량·트레일링 비중)"
        if held_i is not None and held_i > 0 and qty_i > 0 and qty_i < held_i:
            return "트레일링 매도 시점을 놓쳐 보유분의 일부(약 40%)를 매도합니다"
        return "트레일링 매도 시점을 놓쳐 보유분의 일부(약 40%)를 매도합니다"
    if c == "EXIT_FMS_LT_1.5":
        return f"모멘텀(FMS)이 약해져 추세 청산 일정으로 {scope}"
    if c == "FORCE_LIQ_G1":
        return f"강제 유동화 1단계로 {scope}"
    if c == "FORCE_LIQ_G2":
        return f"강제 유동화 2단계로 {scope}"
    if c == "SCHEDULED_LIQ":
        return f"예약 청산 일정에 따라 {scope}"
    if c.startswith("EXIT_"):
        return f"청산 사유({c})로 {scope}"
    if c.startswith("BUY") or c.endswith("_ENTRY"):
        return f"매수 사유({c})로 매수합니다"
    if c.startswith("FORCE_"):
        return f"강제 유동화({c})로 {scope}"
    return f"사유 코드 {c} 에 따른 주문입니다"


def _clean_display_name(name: str) -> str:
    """Strip fractional / noise suffixes from HTS names for checklist display."""
    return clean_display_name(name)


def _display_ticker(
    ticker: str,
    *,
    names: Optional[Mapping[str, str]] = None,
    data: Optional[Mapping[str, Any]] = None,
) -> str:
    """Return ``035760.KQ(CJ ENM)`` style dual label (code + name)."""
    code = str(ticker or "").strip() or "(종목미상)"
    raw_name = ""
    if data:
        raw_name = str(data.get("name") or data.get("Name") or "").strip()
    if not raw_name and names:
        raw_name = str(names.get(code) or "").strip()
    name = _clean_display_name(raw_name)
    if name and name != code:
        return f"{code}({name})"
    return code


def _build_ticker_name_lookup(
    *,
    snap: Optional[pd.DataFrame] = None,
    parsed: Any = None,
    portfolio: Any = None,
) -> Dict[str, str]:
    """Symbol → display name for checklist labels / sort keys.

    Later sources override earlier. Portfolio + HTS names beat English cache so
    overseas rows show Kairos 한글 종목명 even after commit (when preview_parse
    is gone). ``screened_universe.csv`` is Symbol-only today — cache/portfolio
    fill that gap.
    """
    kr_map: Dict[str, str] = {}
    try:
        kr_map = names_from_name_to_symbol(load_name_symbol_map(NAME_MAP_PATH))
    except Exception:
        kr_map = {}
    return merge_ticker_names(
        kr_map,
        names_from_universe_csv(SCREENED_UNIVERSE_PATH),
        load_symbol_names_cache(SYMBOL_NAMES_CACHE_PATH),
        names_from_snapshot(snap),
        names_from_portfolio(portfolio),
        names_from_hts_parse(parsed),
    )


def _has_distinct_display_name(symbol: str, names: Mapping[str, str]) -> bool:
    """True when ``names`` has a non-empty label that is not the ticker itself."""
    code = str(symbol or "").strip()
    nm = _clean_display_name(str((names or {}).get(code) or ""))
    return bool(code and nm and nm != code)


def _plan_scheduled_buy_tickers(plan: Any) -> List[str]:
    """Tickers on ``plan.scheduled_buys`` (dataclass or dict rows)."""
    out: List[str] = []
    if plan is None:
        return out
    for item in getattr(plan, "scheduled_buys", None) or []:
        if isinstance(item, Mapping):
            ticker = str(item.get("ticker") or "").strip()
        else:
            ticker = str(getattr(item, "ticker", "") or "").strip()
        if ticker:
            out.append(ticker)
    return out


def _plan_cancel_buy_tickers(plan: Any) -> List[str]:
    """Tickers on ``plan.cancel_buy_reservations`` (dataclass or dict rows)."""
    out: List[str] = []
    if plan is None:
        return out
    rows = getattr(plan, "cancel_buy_reservations", None)
    if rows is None and isinstance(plan, Mapping):
        rows = plan.get("cancel_buy_reservations")
    for item in rows or []:
        if isinstance(item, Mapping):
            ticker = str(item.get("ticker") or "").strip()
        else:
            ticker = str(getattr(item, "ticker", "") or item or "").strip()
        if ticker:
            out.append(ticker)
    return out


def _format_cancel_buy_reservation_warning(
    row: Mapping[str, Any],
    *,
    names: Optional[Mapping[str, str]] = None,
) -> str:
    """Operator warning: cancel the live BUY reservation before the SELL."""
    ticker = str(row.get("ticker") or "").strip()
    display = _display_ticker(ticker, names=names, data=row)
    qty_raw = row.get("qty", 0)
    try:
        qty_num = float(qty_raw or 0)
    except (TypeError, ValueError):
        qty_num = 0.0
    qty_s = str(int(qty_num)) if abs(qty_num - int(qty_num)) < 1e-9 else f"{qty_num:g}"
    market = str(row.get("market") or "").strip().upper()
    if market == "KR" or ticker.endswith((".KS", ".KQ")):
        screen = "0632 국내주식예약주문내역"
    else:
        screen = "9453 해외주식예약주문내역"
    return (
        f"⚠️ {screen}에서 {display} 예약매수 {qty_s}주를 "
        f"먼저 취소하세요 (매도 지시와 충돌)."
    )


def _cancel_buy_reservation_rows(
    plan: Any,
    session: Optional[Mapping[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Conflict rows from the live plan, or disk session if an old plan lacks the field."""
    rows_raw: Any = None
    missing_field = False
    if plan is None:
        missing_field = True
    elif isinstance(plan, Mapping):
        if "cancel_buy_reservations" not in plan:
            missing_field = True
        else:
            rows_raw = plan.get("cancel_buy_reservations")
    elif hasattr(plan, "cancel_buy_reservations"):
        rows_raw = getattr(plan, "cancel_buy_reservations")
    else:
        missing_field = True
    if missing_field:
        disk = _plan_from_dict((session or {}).get("execution_plan"))
        rows_raw = getattr(disk, "cancel_buy_reservations", None) if disk is not None else []
    out: List[Dict[str, Any]] = []
    for item in rows_raw or []:
        if isinstance(item, Mapping):
            row = dict(item)
        elif item:
            row = {"ticker": str(item)}
        else:
            continue
        row.setdefault("side", "BUY")
        if not row.get("reason_code"):
            row["reason_code"] = str(row.get("reservation_id") or "CANCEL_BUY")
        out.append(row)
    return out


def _rp_sell_rows(
    plan: Any,
    session: Optional[Mapping[str, Any]] = None,
) -> List[Any]:
    """RP sell intents from the live plan, or disk session if an old plan lacks the field."""
    missing_field = False
    rows_raw: Any = None
    if plan is None:
        missing_field = True
    elif isinstance(plan, Mapping):
        if "rp_sells" not in plan:
            missing_field = True
        else:
            rows_raw = plan.get("rp_sells")
    elif hasattr(plan, "rp_sells"):
        rows_raw = getattr(plan, "rp_sells")
    else:
        missing_field = True
    if missing_field:
        disk = _plan_from_dict((session or {}).get("execution_plan"))
        rows_raw = getattr(disk, "rp_sells", None) if disk is not None else []
    return list(rows_raw or [])


def _estimated_usd_from_note(note: Any) -> Optional[float]:
    """Parse ``estimated_usd=...`` from an RP sell note."""
    text = str(note or "").strip()
    prefix = "estimated_usd="
    if not text.startswith(prefix):
        return None
    try:
        value = float(text[len(prefix) :])
    except (TypeError, ValueError):
        return None
    if value != value or value <= 0:
        return None
    return value


def _format_rp_sell_checklist_label(data: Mapping[str, Any]) -> str:
    """Operator sentence: sell overnight auto foreign RP for buy cash."""
    code = str(data.get("ticker") or "").strip() or "USDRP838"
    try:
        sell_krw = float(data.get("target_value_krw") or 0.0)
    except (TypeError, ValueError):
        sell_krw = 0.0
    usd = _estimated_usd_from_note(data.get("note"))
    if usd is not None:
        amount = f"약 {sell_krw:,.0f}원(약 ${usd:,.2f})"
    else:
        amount = f"약 {sell_krw:,.0f}원"
    return (
        f"외화 자동매수형 RP({code})를 {amount} 매도하세요. "
        f"— 시장가 예약매수(10% 버퍼 포함) 예수금 확보"
    )


def _format_cancel_buy_checklist_label(
    row: Mapping[str, Any],
    *,
    names: Optional[Mapping[str, str]] = None,
) -> str:
    """Checklist sentence: cancel the conflicting BUY reservation, then check."""
    ticker = str(row.get("ticker") or "").strip()
    display = _display_ticker(ticker, names=names, data=row)
    qty_raw = row.get("qty", 0)
    try:
        qty_num = float(qty_raw or 0)
    except (TypeError, ValueError):
        qty_num = 0.0
    qty_s = str(int(qty_num)) if abs(qty_num - int(qty_num)) < 1e-9 else f"{qty_num:g}"
    market = str(row.get("market") or "").strip().upper()
    if market == "KR" or ticker.endswith((".KS", ".KQ")):
        screen = "0632 국내주식예약주문내역"
    else:
        screen = "9453 해외주식예약주문내역"
    return f"{screen}에서 {display} 예약매수 {qty_s}주를 취소하세요."


def _format_cancel_sell_checklist_label(
    row: Mapping[str, Any],
    *,
    names: Optional[Mapping[str, str]] = None,
) -> str:
    """Checklist sentence: cancel the wrong SELL reservation, then check."""
    ticker = str(row.get("ticker") or "").strip()
    display = _display_ticker(ticker, names=names, data=row)
    qty_raw = row.get("qty", 0)
    try:
        qty_num = float(qty_raw or 0)
    except (TypeError, ValueError):
        qty_num = 0.0
    qty_s = str(int(qty_num)) if abs(qty_num - int(qty_num)) < 1e-9 else f"{qty_num:g}"
    market = str(row.get("market") or "").strip().upper()
    if market == "KR" or ticker.endswith((".KS", ".KQ")):
        screen = "0632 국내주식예약주문내역"
    else:
        screen = "9453 해외주식예약주문내역"
    return f"{screen}에서 {display} 예약매도 {qty_s}주를 취소하세요."


def _cancel_sell_reservation_rows(
    plan: Any,
    session: Optional[Mapping[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Wrong-sell cancel rows from the live plan, or disk session if missing."""
    rows_raw: Any = None
    missing_field = False
    if plan is None:
        missing_field = True
    elif isinstance(plan, Mapping):
        if "cancel_sell_reservations" not in plan:
            missing_field = True
        else:
            rows_raw = plan.get("cancel_sell_reservations")
    elif hasattr(plan, "cancel_sell_reservations"):
        rows_raw = getattr(plan, "cancel_sell_reservations")
    else:
        missing_field = True
    if missing_field:
        disk = _plan_from_dict((session or {}).get("execution_plan"))
        rows_raw = getattr(disk, "cancel_sell_reservations", None) if disk is not None else []
    out: List[Dict[str, Any]] = []
    for item in rows_raw or []:
        if isinstance(item, Mapping):
            row = dict(item)
        elif item:
            row = {"ticker": str(item)}
        else:
            continue
        row.setdefault("side", "SELL")
        if not row.get("reason_code"):
            row["reason_code"] = str(row.get("reservation_id") or "CANCEL_SELL")
        out.append(row)
    return out


def _name_fill_symbols(
    candidates: Optional[Sequence[str]] = None,
    rejected: Optional[Sequence[str]] = None,
    plan: Any = None,
) -> List[str]:
    """Unique tickers that need display names: candidates, Skip rows, buys, conflicts."""
    out: List[str] = []
    seen: set[str] = set()
    for raw in (
        list(candidates or [])
        + list(rejected or [])
        + _plan_scheduled_buy_tickers(plan)
        + _plan_cancel_buy_tickers(plan)
    ):
        sym = str(raw or "").strip()
        if not sym or sym in seen:
            continue
        seen.add(sym)
        out.append(sym)
    return out


def _attempted_name_lookups() -> set[str]:
    """Session set of tickers already queried this Streamlit run (incl. F5 miss)."""
    raw = st.session_state.get("name_lookup_attempted")
    if isinstance(raw, set):
        return raw
    attempted = set(raw or [])
    st.session_state["name_lookup_attempted"] = attempted
    return attempted


@st.cache_data(ttl=21600, show_spinner=False)
def _cached_ensure_symbol_names(
    symbols: Tuple[str, ...],
    cache_path: str,
    existing_items: Tuple[Tuple[str, str], ...],
) -> Dict[str, str]:
    """Six-hour memo of missing-name fills so checkbox reruns skip Yahoo."""
    return ensure_symbol_names(
        symbols,
        cache_path,
        existing_names=dict(existing_items),
    )


def _streamlit_script_running() -> bool:
    """True only during a real Streamlit script run (not pytest ``import app``)."""
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx

        return get_script_run_ctx() is not None
    except Exception:
        return False


def _fill_missing_display_names(
    names: Dict[str, str],
    symbols: Sequence[str],
) -> Dict[str, str]:
    """Fetch and persist names only for tickers not already named or attempted."""
    if not _streamlit_script_running():
        return names
    attempted = _attempted_name_lookups()
    missing: List[str] = []
    for raw in symbols or []:
        sym = str(raw or "").strip()
        if not sym or _has_distinct_display_name(sym, names):
            continue
        if sym in attempted:
            continue
        missing.append(sym)
    if not missing:
        return names
    for sym in missing:
        attempted.add(sym)
    st.session_state["name_lookup_attempted"] = attempted
    existing_items = tuple(
        sorted(
            (str(k), str(v))
            for k, v in (names or {}).items()
            if str(k or "").strip() and str(v or "").strip()
        )
    )
    filled = _cached_ensure_symbol_names(
        tuple(missing),
        str(SYMBOL_NAMES_CACHE_PATH),
        existing_items,
    )
    return merge_ticker_names(names, filled)


def _format_price_plain(value: Any, *, market: str = "") -> str:
    """Format prices for operator checklist — never scientific notation.

    KR → integer with thousands separators (e.g. 198,500).
    US / other → fixed decimals, trailing zeros stripped (e.g. 648.43).
    """
    if value is None:
        return "—"
    try:
        num = float(value)
    except (TypeError, ValueError):
        return "—"
    if num != num:  # NaN
        return "—"
    mkt = (market or "").upper()
    if mkt == "KR" or abs(num) >= 1000:
        # Large KRW-style prices: whole won (or dollars ≥1000) with commas
        return f"{int(round(num)):,}"
    # US-style: up to 4 dp, no exponent
    text = f"{num:.4f}".rstrip("0").rstrip(".")
    if "." in text:
        whole, frac = text.split(".", 1)
        try:
            whole_i = int(whole)
            return f"{whole_i:,}.{frac}"
        except ValueError:
            return text
    try:
        return f"{int(text):,}"
    except ValueError:
        return text


def _format_checklist_label(
    block: str,
    data: Dict[str, Any],
    *,
    names: Optional[Mapping[str, str]] = None,
) -> str:
    """Human-readable Korean sentence for one checklist row."""
    ticker_raw = str(data.get("ticker") or "").strip() or "(종목미상)"
    ticker = _display_ticker(ticker_raw, names=names, data=data)
    market = str(data.get("market") or "").strip().upper()
    mkt = "국내" if market == "KR" else ("해외" if market == "US" else "")

    if block == "cancel_buy":
        return _format_cancel_buy_checklist_label(data, names=names)

    if block == "cancel_sell":
        return _format_cancel_sell_checklist_label(data, names=names)

    if block == "rp_sell":
        return _format_rp_sell_checklist_label(data)

    if block == "trail":
        action = str(data.get("action") or "").upper()
        qty = data.get("target_qty", data.get("qty", ""))
        trig = data.get("target_trigger")
        trig_s = _format_price_plain(trig, market=market)
        qty_s = f"{qty}" if qty is not None else "—"
        if action == "REGISTER":
            return (
                f"{ticker} 트레일링 감시매도를 "
                f"가격 {trig_s} · 수량 {qty_s}주로 새로 등록하세요."
            )
        if action == "MODIFY":
            return (
                f"{ticker} 기존 트레일링 감시매도를 "
                f"가격 {trig_s} · 수량 {qty_s}주로 정정하세요."
            )
        if action == "DELETE":
            return f"{ticker} 트레일링 감시매도 주문을 삭제하세요."
        return f"{ticker} 트레일링 감시주문: {action or '확인'} (가격 {trig_s}, 수량 {qty_s})"

    side = str(data.get("side") or "").upper()
    qty = data.get("qty", data.get("target_qty", 0))
    qty_i = int(qty) if qty is not None and str(qty).strip() != "" else 0
    where = f"{mkt} " if mkt else ""

    if block == "emergency":
        how = "지금 즉시 시장가로"
    elif block in {"sched_sell", "sched_buy"}:
        how = "예약(지정일) 시장가로"
    else:
        how = "시장가로"

    held_shares = data.get("held_shares")
    last_px = data.get("last_price")
    try:
        held_i: Optional[int] = (
            int(round(float(held_shares)))
            if held_shares is not None and float(held_shares) > 0
            else None
        )
    except (TypeError, ValueError):
        held_i = None

    def _share_phrase(sell_qty: int) -> str:
        if held_i is not None and sell_qty < held_i:
            return f"보유 {held_i}주 중 {sell_qty}주"
        if held_i is not None and sell_qty >= held_i:
            return f"보유 {held_i}주 전량({sell_qty}주)"
        return f"{sell_qty}주"

    if side == "SELL":
        tv = data.get("target_value_krw")
        value_slice = bool(qty_i <= 0 and tv)
        reason = _reason_sentence(
            str(data.get("reason_code") or ""),
            qty_i=qty_i,
            held_i=held_i,
            value_slice=value_slice,
        )
        if qty_i > 0:
            return (
                f"{ticker} {where}{_share_phrase(qty_i)}를 {how} 매도하세요. — {reason}"
            )
        if tv:
            # Small-lot daily slice (~target_value KRW): concrete share count when possible.
            sell_n: Optional[int] = None
            try:
                px = float(last_px) if last_px is not None else float("nan")
                if px == px and px > 0:
                    sell_n = max(1, int(float(tv) // px))
                    if held_i is not None:
                        sell_n = min(sell_n, held_i)
            except (TypeError, ValueError):
                sell_n = None
            if sell_n is not None and sell_n > 0:
                # Value-slice wording only when not clearing the whole book.
                still_slice = held_i is None or sell_n < held_i
                reason = _reason_sentence(
                    str(data.get("reason_code") or ""),
                    qty_i=sell_n,
                    held_i=held_i,
                    value_slice=still_slice,
                )
                return (
                    f"{ticker} {where}{_share_phrase(sell_n)}를 {how} 매도하세요. — {reason}"
                )
            tv_s = _format_price_plain(tv, market="KR")
            return (
                f"{ticker} {where}약 {tv_s}원 분량을 {how} 매도하세요. — {reason}"
            )
        # No qty and no value target — do not invent "전량"
        return (
            f"{ticker} {where}지시 수량을 확인한 뒤 {how} 매도하세요. — {reason}"
        )
    if side == "BUY":
        reason = _reason_sentence(str(data.get("reason_code") or ""))
        if qty_i > 0:
            return f"{ticker} {where}{qty_i}주를 {how} 매수하세요. — {reason}"
        tv = data.get("target_value_krw")
        if tv:
            tv_s = _format_price_plain(tv, market="KR")
            return f"{ticker} {where}약 {tv_s}원 예산으로 {how} 매수하세요. — {reason}"
        return f"{ticker} {where}계획 수량만큼 {how} 매수하세요. — {reason}"
    return f"{ticker}: {side or '주문'} · {_reason_sentence(str(data.get('reason_code') or ''))}"


def _holdings_lookup(parsed: Any) -> Dict[str, Dict[str, float]]:
    """ticker → {shares, last_price, eval_amount_krw} from HTS parse."""
    out: Dict[str, Dict[str, float]] = {}
    if parsed is None:
        return out
    for h in getattr(parsed, "holdings", []) or []:
        t = str(getattr(h, "ticker", "") or "").strip()
        if not t:
            continue
        out[t] = {
            "shares": float(getattr(h, "shares", 0) or 0),
            "last_price": float(getattr(h, "last_price", 0) or 0),
            "eval_amount_krw": float(getattr(h, "eval_amount_krw", 0) or 0),
        }
    return out


def _on_checklist_checkbox_change(item_id: str, widget_key: str) -> None:
    """Persist ``checked_ids`` in the widget callback, before the script reruns.

    Streamlit invokes ``on_change`` prior to the rerun, so disk session state
    already matches the checkbox when the next full render loads ``checked_ids``.
    """
    day = _today_kst()
    disk_session = load_session(STATE_DIR, day)
    new_val = bool(st.session_state.get(widget_key, False))
    disk_session = toggle_checked(disk_session, item_id, new_val)
    save_session(STATE_DIR, disk_session)


def _render_checklist_block(
    title: str,
    block: str,
    items: Sequence[Any],
    session: Dict[str, Any],
    checked: set,
    *,
    names: Optional[Mapping[str, str]] = None,
    holdings: Optional[Mapping[str, Mapping[str, float]]] = None,
) -> Dict[str, Any]:
    st.markdown(f"**{title}**")
    if not items:
        st.caption("—")
        return session
    # HTS 입력 편의: 그룹 내 국내→해외, 그 안 종목명 가나다/알파벳
    for item in sort_checklist_items(items, names=names):
        data = item.__dict__ if hasattr(item, "__dict__") else dict(item)
        iid = checklist_item_id(block, data)
        data = dict(data)
        t = str(data.get("ticker") or "").strip()
        if holdings and t in holdings:
            meta_h = holdings[t]
            data.setdefault("held_shares", meta_h.get("shares"))
            data.setdefault("last_price", meta_h.get("last_price"))
        raw_label = _format_checklist_label(block, data, names=names)
        is_on = iid in checked
        display = f"~~{raw_label}~~ ✅" if is_on else raw_label
        widget_key = checklist_widget_key(session.get("plan_seq", 0), iid)
        st.checkbox(
            display,
            value=is_on,
            key=widget_key,
            on_change=_on_checklist_checkbox_change,
            args=(iid, widget_key),
        )
    return session


def _clear_checklist_widget_keys() -> None:
    """Drop leftover ``chk_*`` Streamlit keys so a new plan cannot inherit checks."""
    for key in list(st.session_state.keys()):
        if str(key).startswith("chk_"):
            del st.session_state[key]


def _clear_stale_checklist_widget_keys(session: Dict[str, Any], plan: Any) -> None:
    """Keep current-round widget keys that are still on ``plan``; drop the rest."""
    seq = session.get("plan_seq", 0)
    valid = {checklist_widget_key(seq, iid) for iid in checklist_ids_for_plan(plan)}
    for key in list(st.session_state.keys()):
        ks = str(key)
        if ks.startswith("chk_") and ks not in valid:
            del st.session_state[key]


@st.cache_data(ttl=60 * 60 * 6, show_spinner=False)
def _cached_portfolio_prices_krw(
    period_key: str, symbols: Tuple[str, ...]
) -> pd.DataFrame:
    """Disk-backed KRW panel for portfolio charts (period+symbols cache key).

    Mirrors v5 ``@st.cache_data`` + price-cache path so ticker switches reuse the
    same panel instead of re-downloading on every selectbox change.
    """
    return build_prices_krw_from_symbols(period_key, list(symbols))


_CAND_REVIEW_PRICES_KEY = "cand_review_prices_krw"
_CAND_REVIEW_PERIOD_KEY = "cand_review_prices_period"


def _candidate_review_prices_krw(
    cand_period: str, candidates: Sequence[str]
) -> pd.DataFrame:
    """Batch-load candidate KRW prices and reuse them when Skip shrinks the set.

    First fetch uses ``_cached_portfolio_prices_krw(cand_period, tuple(sorted(...)))``.
    Later reruns slice the accumulated ``st.session_state`` panel so a Skip that
    drops a ticker does not re-download symbols already fetched this session.
    When Skip promotes a new ticker, only columns missing from the panel are
    fetched and merged so already loaded symbols are not downloaded again.
    """
    wanted = tuple(sorted({str(s).strip() for s in candidates if str(s).strip()}))
    if not wanted:
        return pd.DataFrame()
    panel = st.session_state.get(_CAND_REVIEW_PRICES_KEY)
    period = st.session_state.get(_CAND_REVIEW_PERIOD_KEY)
    have_panel = (
        period == cand_period
        and isinstance(panel, pd.DataFrame)
        and not panel.empty
    )
    if have_panel and all(sym in panel.columns for sym in wanted):
        return panel
    if have_panel:
        missing = tuple(sorted(sym for sym in wanted if sym not in panel.columns))
        fetched = _cached_portfolio_prices_krw(cand_period, missing)
        merged = pd.concat([panel, fetched], axis=1)
        merged = merged.loc[:, ~merged.columns.duplicated()]
    else:
        merged = _cached_portfolio_prices_krw(
            cand_period, tuple(sorted(candidates))
        )
    st.session_state[_CAND_REVIEW_PRICES_KEY] = merged
    st.session_state[_CAND_REVIEW_PERIOD_KEY] = cand_period
    return merged


# ---------- status bar ----------
ctx = _load_batch_context()
meta, regime = ctx["meta"], ctx["regime"]
gates = dict(regime.get("effective_gate") or {"US": "—", "KR": "—"})
today = _today_kst()
session = load_session(STATE_DIR, today)
settings = load_settings(STATE_DIR)

equity = float((session.get("hts_summary") or {}).get("equity_krw") or 0)
cash = float((session.get("hts_summary") or {}).get("cash_krw") or 0)
port = load_portfolio_state(STATE_DIR / "portfolio_state.json")
in_count = sum(1 for p in port.positions.values() if p.is_in)

c1, c2, c3, c4, c5, c6, c7 = st.columns([1.15, 1.15, 1.2, 1.15, 1.15, 0.95, 1.15])
c1.metric("KR 기준일", str(meta.get("kr_asof_date") or "—"))
c2.metric("US 기준일", str(meta.get("us_asof_date") or "—"))
c3.metric("게이트 US/KR", format_gates_us_kr(gates.get("US"), gates.get("KR")))
c4.metric("평가자산", f"{equity:,.0f}")
c5.metric("현금 D+2", f"{cash:,.0f}")
c6.metric("보유 슬롯", f"{in_count} / 25")
c7.metric("배치 완료", _format_batch_run_at(meta.get("run_at_kst")))

uploads_on_disk = primary_balance_cash_present(_upload_stage(today))

tab1, tab2, tab3, tab4 = st.tabs(
    ["오늘의 실행", "포트폴리오 현황", "이력 · 감사 · 설정", "배치 · 연속성"]
)

# ===================== Tab 1 =====================
with tab1:
    # Browser refresh clears st.session_state; rebuild preview from saved uploads.
    # After commit, still restore morning 0621/0655 so 2nd-upload verify has a 1차 baseline.
    if not session.get("committed"):
        if _sync_rejected_to_market_asof(session, today, meta) and _streamlit_script_running():
            save_session(STATE_DIR, session)
    if (session.get("hts_summary") or {}).get("n_holdings") or session.get("committed"):
        try:
            committed = bool(session.get("committed"))
            if _rehydrate_preview_from_disk(
                day=today,
                session=session,
                snap=ctx["snapshot"],
                gates=gates,
                settings=settings,
                preserve_committed_plan=committed,
            ):
                if not committed and _streamlit_script_running():
                    save_session(STATE_DIR, session)
        except Exception as exc:
            st.caption(f"미리보기 복원 생략: {exc}")

    st.subheader("1. HTS 1차 업로드 & 정합")
    st.caption(
        "0632·9453 미체결 예약을 함께 올리면, 이미 걸어 둔 주문은 지시서에서 자동 제외됩니다."
    )
    if not uploads_on_disk:
        st.info(MSG_SECTION1_NO_UPLOADS)
    up_cols = st.columns(6)
    u0621 = up_cols[0].file_uploader("0621 종합잔고", type=["csv"], key="u0621")
    u0655 = up_cols[1].file_uploader("0655 예수금", type=["csv"], key="u0655")
    u0632 = up_cols[2].file_uploader("0632 국내주식예약주문내역", type=["csv"], key="u0632")
    u9453 = up_cols[3].file_uploader("9453 해외주식예약주문내역", type=["csv"], key="u9453")
    u8570 = up_cols[4].file_uploader("8570 국내주식서버자동주문", type=["csv"], key="u8570")
    u9380 = up_cols[5].file_uploader("9380 해외주식서버자동주문", type=["csv"], key="u9380")

    if st.button("정합 및 지시 분석 실행", type="primary"):
        stage = _upload_stage(today)
        p0621 = _save_upload(u0621, stage, "0621_balance.csv")
        p0655 = _save_upload(u0655, stage, "0655_cash.csv")
        p0632 = _save_upload(u0632, stage, "0632_reserve_kr.csv")
        p9453 = _save_upload(u9453, stage, "9453_reserve_us.csv")
        p8570 = _save_upload(u8570, stage, "8570_auto_kr.csv")
        p9380 = _save_upload(u9380, stage, "9380_auto_us.csv")
        if p0621 is None or p0655 is None:
            # Allow re-run using last saved disk uploads (Streamlit clears file_uploader on refresh)
            disk = _primary_upload_paths(today)
            p0621 = p0621 or disk.balance_0621
            p0655 = p0655 or disk.cash_0655
            p0632 = p0632 or disk.reserve_kr_0632
            p9453 = p9453 or disk.reserve_us_9453
            p8570 = p8570 or disk.auto_kr_8570
            p9380 = p9380 or disk.auto_us_9380
        if p0632 is None or p9453 is None:
            fb_kr, fb_us = _fallback_reserve_paths(today)
            p0632 = p0632 or fb_kr
            p9453 = p9453 or fb_us
        if p0621 is None or p0655 is None:
            st.error(missing_0621_0655_error(uploads_on_disk=uploads_on_disk))
        else:
            slot_err = first_hts_upload_error(
                {
                    "0621": p0621,
                    "0655": p0655,
                    "0632": p0632,
                    "9453": p9453,
                    "8570": p8570,
                    "9380": p9380,
                }
            )
            if slot_err is not None:
                st.error(slot_err.message)
                st.stop()
            name_map = load_name_symbol_map(NAME_MAP_PATH)
            ignored = tuple(settings.get("ignored_tickers") or ["2563"])
            parsed = parse_hts_bundle(
                HtsPaths(
                    balance_0621=p0621,
                    cash_0655=p0655,
                    auto_kr_8570=p8570,
                    auto_us_9380=p9380,
                    reserve_kr_0632=p0632,
                    reserve_us_9453=p9453,
                ),
                name_map,
                ignored_tickers=ignored,
            )
            live_prior = load_portfolio_state(STATE_DIR / "portfolio_state.json")
            prior, from_pre = resolve_same_day_reconcile_prior(
                committed=bool(session.get("committed")),
                run_id=session.get("run_id"),
                date=today,
                audit_dir=AUDIT_DIR,
                live_state=live_prior,
                state_dir=STATE_DIR,
            )
            snap = ctx["snapshot"]
            # P1-4: prior_snapshot stays None. Connecting yesterday's snapshot
            # can misread a partial sell as a trailing fill; overnight fills
            # are handled by 0621 reconcile.
            prior_snap = None
            _sync_rejected_to_market_asof(session, today, meta)
            watch_paths = HtsPaths(
                auto_kr_8570=p8570,
                auto_us_9380=p9380,
            )
            trail_kw = (
                _same_day_reconcile_kwargs(
                    day=today,
                    session=session,
                    parsed=parsed,
                    watch_markets=_loaded_watch_markets(watch_paths),
                )
                if from_pre
                else {}
            )
            recon = reconcile_state(
                on_share_holdings=holdings_from_parse(parsed.holdings),
                prior_state=prior,
                snapshot=snap if not snap.empty else None,
                prior_snapshot=prior_snap,
                rules=ChampionRules(),
                asof=today,
                market_asof=_decision_market_asof(today, meta),
                defer_hwm_raise=True,
                share_drop_confirms_trail=from_pre,
                **trail_kw,
            )
            session_gates = _live_gates(gates)
            decision = run_daily_decision(
                recon,
                parsed.equity_krw,
                parsed.available_cash_krw,
                snap if not snap.empty else pd.DataFrame(),
                session_gates,
                session.get("rejected_tickers") or [],
                rules=ChampionRules(),
                dry_run=True,
                asof=today,
                market_asof=_decision_market_asof(today, meta),
                reservation_market_asof=_reservation_market_asof(meta),
                open_reservations=_decision_open_reservations(parsed),
            )
            res_asof = _reservation_market_asof(meta)
            plan = _build_plan(
                decision,
                parsed,
                asof=today,
                market_asof=res_asof,
                snapshot=snap if not snap.empty else None,
            )
            _kept, suppressed = filter_intents_against_reservations(
                decision.intents,
                parsed.reservations,
                asof=today,
                market_asof=res_asof,
            )
            session["hts_summary"] = {
                "equity_krw": parsed.equity_krw,
                "cash_krw": parsed.available_cash_krw,
                "auto_rp_cash_krw": float(getattr(parsed, "auto_rp_cash_krw", 0.0) or 0.0),
                "n_holdings": len(parsed.holdings),
                "warnings": parsed.warnings,
                "ignored": parsed.ignored_holdings,
            }
            session["gates"] = session_gates
            session["asof_kr"] = meta.get("kr_asof_date")
            session["asof_us"] = meta.get("us_asof_date")
            session["execution_plan"] = plan.to_dict()
            session["reason_by_ticker"] = decision.reason_by_ticker
            session["committed"] = False
            # New reconcile is a new checklist round, even if ticker/qty repeat.
            bump_plan_generation(session)
            _clear_checklist_widget_keys()
            st.session_state["preview_decision"] = decision
            st.session_state["preview_plan"] = plan
            st.session_state["preview_parse"] = parsed
            st.session_state["reconciled_state"] = recon
            save_session(STATE_DIR, session)
            msg = (
                f"정합 완료 · holdings={len(parsed.holdings)} · "
                f"평가자산={parsed.equity_krw:,.0f}"
            )
            if suppressed:
                msg += f" · 미체결예약으로 제외 {len(suppressed)}건"
            elif p0632 is None and p9453 is None:
                st.warning(
                    "0632·9453이 없어 미체결 예약을 걸러내지 못했습니다. "
                    "예약 파일을 올리고 다시 정합하세요."
                )
            st.success(msg)

    hs = session.get("hts_summary") or {}
    if hs.get("n_holdings"):
        cash_line = (
            f"보유 {hs.get('n_holdings')} · 평가자산 {hs.get('equity_krw', 0):,.0f} · "
            f"현금 {hs.get('cash_krw', 0):,.0f}"
        )
        auto_rp = float(hs.get("auto_rp_cash_krw") or 0.0)
        if auto_rp > 0:
            cash_line += f" (외화자동RP +{auto_rp:,.0f}원 포함)"
        st.write(cash_line)
        warns = hs.get("warnings") or {}
        if warns.get("fractional_holdings"):
            st.warning(f"소수점 보유: {warns['fractional_holdings']}")
        if hs.get("ignored"):
            st.info(f"제외/격리: {hs['ignored']}")
        preview = st.session_state.get("preview_decision")
        preview_diag = preview.diagnostics if preview is not None else {}
        pending_buys = list(preview_diag.get("pending_entry_buys") or [])
        if pending_buys:
            st.info(
                "미체결 매수 예약 "
                f"{len(pending_buys)}건이 IN 슬롯을 차지합니다: "
                + ", ".join(str(t) for t in pending_buys)
            )
        skip_reason = preview_diag.get("force_circulation_skipped_reason")
        if skip_reason == "same_asof":
            st.info("같은 날 이미 강제순환을 실행해 오늘은 다시 강제순환하지 않습니다.")
        elif skip_reason == "stale_market_asof":
            st.info("시장 기준일이 진행되지 않아 강제순환을 건너뜁니다.")

    # ----- stage 2 candidates -----
    decision = st.session_state.get("preview_decision")
    plan = st.session_state.get("preview_plan") or _plan_from_dict(session.get("execution_plan"))
    reason_by = session.get("reason_by_ticker") or (
        decision.reason_by_ticker if decision is not None else {}
    )
    diagnostics = decision.diagnostics if decision is not None else {}
    candidates = entry_candidates_from_decision(
        reason_by,
        diagnostics,
        plan,
        session.get("rejected_tickers") or [],
    )
    rejected_rows = rejected_tickers_for_review_panel(
        session.get("rejected_tickers") or [],
        candidates,
    )

    if candidate_review_panel_visible(candidates, session.get("rejected_tickers") or []):
        # Streamlit expanders always run their body, and opening one is a
        # client-only toggle, so collapsed charts still have to be built if
        # "펼쳐서 보기" is to show them. After commit we still wrap the panel
        # so the checklist is the default view; prices come from the 6h cache.
        review_locked = bool(session.get("committed"))
        if review_locked:
            cand_panel = st.expander(
                "2. 신규 · 재편입 후보 심사 (확정됨 — 펼쳐서 보기)",
                expanded=False,
            )
        else:
            st.subheader("2. 신규 · 재편입 후보 심사")
            cand_panel = st.container()
        with cand_panel:
            rejected = list(session.get("rejected_tickers") or [])
            cand_names = _build_ticker_name_lookup(
                snap=ctx["snapshot"],
                portfolio=port,
                parsed=st.session_state.get("preview_parse"),
            )
            cand_names = _fill_missing_display_names(
                cand_names,
                _name_fill_symbols(candidates, rejected_rows, plan),
            )
            cand_period = DEFAULT_CHART_PERIOD
            cand_prices = pd.DataFrame()
            chart_symbols = tuple(sorted(set(candidates) | set(rejected_rows)))
            try:
                cand_prices = _candidate_review_prices_krw(
                    cand_period, chart_symbols
                )
            except Exception as exc:
                st.caption(f"차트 생략: {exc}")
            for cand in candidates:
                row = None
                snap = ctx["snapshot"]
                if not snap.empty and cand in snap.index:
                    row = snap.loc[cand]
                fms = float(row["FMS"]) if row is not None and "FMS" in row.index else float("nan")
                pretty = display_name_for_symbol(cand, cand_names)
                raw_name = str(cand_names.get(cand) or "").strip() or cand
                cols = st.columns([3, 1])
                with cols[0]:
                    st.markdown(
                        f"**{pretty}** · FMS {fms:.2f}" if fms == fms else f"**{pretty}**"
                    )
                    st.caption(f"**{cand}** · {raw_name}")
                skip = cols[1].checkbox(
                    "거부(Skip)",
                    value=cand in rejected,
                    key=f"rej_{cand}",
                    disabled=review_locked,
                )
                if not review_locked:
                    rejected = apply_skip_checkbox(rejected, cand, skip)
                # charts if prices available — 3M window matches portfolio detail default
                try:
                    if not cand_prices.empty and cand in cand_prices.columns:
                        st.plotly_chart(
                            make_detail_price_fig(
                                cand_prices[cand],
                                hover_label=pretty,
                                period_key=cand_period,
                            ),
                            use_container_width=True,
                            config={"displayModeBar": False},
                        )
                        st.plotly_chart(
                            make_drawdown_fig(
                                cand_prices[cand],
                                hover_label=pretty,
                                period_key=cand_period,
                            ),
                            use_container_width=True,
                            config={"displayModeBar": False},
                        )
                    else:
                        st.caption(
                            f"차트 데이터를 불러오지 못했습니다 ({cand}) — 잠시 후 새로고침하거나 HTS/외부 차트로 확인하세요."
                        )
                except Exception as exc:
                    st.caption(f"차트 생략: {exc}")

            if not candidates and rejected_rows:
                st.caption("조건을 충족하는 추가 후순위 후보가 없습니다.")

            for rej in rejected_rows:
                pretty = display_name_for_symbol(rej, cand_names)
                raw_name = str(cand_names.get(rej) or "").strip() or rej
                cols = st.columns([3, 1])
                with cols[0]:
                    st.markdown(f"~~{pretty} · 거부됨~~")
                    st.caption(f"**{rej}** · {raw_name}")
                skip = cols[1].checkbox(
                    "거부(Skip)",
                    value=True,
                    key=f"rej_{rej}",
                    disabled=review_locked,
                )
                if not review_locked:
                    rejected = apply_skip_checkbox(rejected, rej, skip)
                with st.expander("차트 다시 보기", expanded=False):
                    try:
                        if not cand_prices.empty and rej in cand_prices.columns:
                            st.plotly_chart(
                                make_detail_price_fig(
                                    cand_prices[rej],
                                    hover_label=pretty,
                                    period_key=cand_period,
                                ),
                                use_container_width=True,
                                config={"displayModeBar": False},
                            )
                            st.plotly_chart(
                                make_drawdown_fig(
                                    cand_prices[rej],
                                    hover_label=pretty,
                                    period_key=cand_period,
                                ),
                                use_container_width=True,
                                config={"displayModeBar": False},
                            )
                        else:
                            st.caption(
                                f"차트 데이터를 불러오지 못했습니다 ({rej}) — 잠시 후 새로고침하거나 HTS/외부 차트로 확인하세요."
                            )
                    except Exception as exc:
                        st.caption(f"차트 생략: {exc}")

            if (not review_locked) and rejected != list(
                session.get("rejected_tickers") or []
            ):
                session["rejected_tickers"] = rejected
                session["rejected_market_asof"] = snapshot_rejected_market_asof(
                    _decision_market_asof(today, meta)
                )
                recon = st.session_state.get("reconciled_state") or port
                parsed = st.session_state.get("preview_parse")
                if parsed is not None and not ctx["snapshot"].empty:
                    live_gates = _live_gates(gates)
                    _sync_rejected_to_market_asof(session, today, meta)
                    rejected = list(session.get("rejected_tickers") or [])
                    decision = run_daily_decision(
                        recon,
                        parsed.equity_krw,
                        parsed.available_cash_krw,
                        ctx["snapshot"],
                        live_gates,
                        rejected,
                        rules=ChampionRules(),
                        dry_run=True,
                        asof=today,
                        market_asof=_decision_market_asof(today, meta),
                        reservation_market_asof=_reservation_market_asof(meta),
                        open_reservations=_decision_open_reservations(parsed),
                    )
                    plan = _build_plan(
                        decision,
                        parsed,
                        asof=today,
                        market_asof=_reservation_market_asof(meta),
                        snapshot=ctx["snapshot"],
                    )
                    session["gates"] = live_gates
                    # Same decision/plan for disk session and Streamlit preview so
                    # the review list, charts, and buy instructions stay aligned
                    # after Skip check/uncheck + st.rerun().
                    session["execution_plan"] = plan.to_dict()
                    session["reason_by_ticker"] = decision.reason_by_ticker
                    st.session_state["preview_decision"] = decision
                    st.session_state["preview_plan"] = plan
                    # Skip rebuilds the same-round plan. Keep remaining checks; drop
                    # only ids/widget keys that left the plan so leftover True keys
                    # cannot restore a vanished row if the same id returns later.
                    retain_checked_ids_for_plan(session, plan)
                    _clear_stale_checklist_widget_keys(session, plan)
                save_session(STATE_DIR, session)
                st.rerun()
    else:
        st.caption(
            "2. 신규·재편입 후보 없음 "
            f"(게이트 {format_gates_us_kr(gates.get('US'), gates.get('KR'))} "
            "— 후보 심사 패널은 생략됩니다)"
        )

    can_commit = st.session_state.get("preview_parse") is not None and not session.get("committed")
    st.subheader("2-b. 지시서 최종 확정")
    if session.get("committed"):
        st.success(f"이미 확정됨 · run{session.get('run_id')}")
        pre_path = portfolio_state_pre_path(AUDIT_DIR, today, session.get("run_id"))
        cancel_block = commit_cancel_block_reason(
            committed=True,
            run_id=session.get("run_id"),
            verify_result=session.get("verify_result"),
            pre_state_path=pre_path,
        )
        if cancel_block:
            st.button(
                "확정 취소 (다시 검토)",
                key="btn_cancel_commit",
                disabled=True,
            )
            st.caption(cancel_block)
        elif st.button("확정 취소 (다시 검토)", key="btn_cancel_commit"):
            result = cancel_committed_instruction(
                state_dir=STATE_DIR,
                audit_dir=AUDIT_DIR,
                date=today,
                session=session,
            )
            if not result.ok:
                st.error(result.reason or "확정 취소를 완료하지 못했습니다.")
            else:
                _clear_checklist_widget_keys()
                rebuilt = _rebuild_preview_after_commit_cancel(
                    day=today,
                    session=session,
                    snap=ctx["snapshot"],
                    gates=gates,
                    settings=settings,
                )
                save_session(STATE_DIR, session)
                if not rebuilt:
                    st.warning(
                        "확정은 취소했지만 미리보기를 다시 만들지 못했습니다. "
                        "오늘 저장된 0621·0655가 있으면 정합을 다시 실행하세요."
                    )
                st.rerun()
    else:
        gate_msg = commit_not_ready_message(
            has_preview=st.session_state.get("preview_parse") is not None,
            committed=bool(session.get("committed")),
            uploads_on_disk=uploads_on_disk,
        )
        if gate_msg:
            st.warning(gate_msg)
    if can_commit and st.button("지시서 최종 확정", type="primary", key="btn_commit_plan"):
        recon = st.session_state.get("reconciled_state") or port
        parsed = st.session_state.get("preview_parse")
        live_gates = _live_gates(gates)
        decision = run_daily_decision(
            recon,
            parsed.equity_krw,
            parsed.available_cash_krw,
            ctx["snapshot"],
            live_gates,
            session.get("rejected_tickers") or [],
            rules=ChampionRules(),
            dry_run=False,
            asof=today,
            market_asof=_decision_market_asof(today, meta),
            reservation_market_asof=_reservation_market_asof(meta),
            open_reservations=_decision_open_reservations(parsed),
        )
        plan = _build_plan(
            decision,
            parsed,
            asof=today,
            market_asof=_reservation_market_asof(meta),
            snapshot=ctx["snapshot"],
        )
        session["gates"] = live_gates
        save_portfolio_state(decision.next_state, STATE_DIR / "portfolio_state.json")
        run_id = next_run_id(AUDIT_DIR, today)
        stage = _upload_stage(today)
        csv_paths = {}
        for key, name in (
            ("0621", "0621_balance.csv"),
            ("0655", "0655_cash.csv"),
            ("0632", "0632_reserve_kr.csv"),
            ("9453", "9453_reserve_us.csv"),
            ("8570", "8570_auto_kr.csv"),
            ("9380", "9380_auto_us.csv"),
        ):
            p = stage / name
            if p.exists():
                csv_paths[key] = p
        archive_inputs(
            AUDIT_DIR,
            today,
            csv_paths,
            pre_state=recon if isinstance(recon, PortfolioState) else port,
            post_state=decision.next_state,
            run_id=run_id,
        )
        write_decision_trace(
            AUDIT_DIR,
            today,
            run_id,
            decision=decision,
            plan=plan,
            extras={
                "hts_warnings": parsed.warnings,
                "ignored": parsed.ignored_holdings,
                "regime": regime,
            },
        )
        append_ops_record(
            STATE_DIR,
            build_commit_record(
                date=today,
                run_id=run_id,
                decision=decision,
                plan=plan,
                pre_state=recon if isinstance(recon, PortfolioState) else port,
                post_state=decision.next_state,
                equity_krw=float(parsed.equity_krw),
                cash_krw=float(parsed.available_cash_krw),
                gates=session.get("gates") or gates,
                regime=regime,
                batch_meta={
                    **dict(meta or {}),
                    "snapshot_date": ctx.get("day") or meta.get("snapshot_date"),
                    "asof_kr": session.get("asof_kr")
                    or meta.get("kr_asof_date")
                    or meta.get("asof_kr"),
                    "asof_us": session.get("asof_us")
                    or meta.get("us_asof_date")
                    or meta.get("asof_us"),
                },
                rejected_tickers=session.get("rejected_tickers") or [],
                snapshot=ctx.get("snapshot"),
                pre_holdings=holdings_qty_snapshot(parsed),
            ),
        )
        session["committed"] = True
        session["run_id"] = run_id
        session["execution_plan"] = plan.to_dict()
        session["reason_by_ticker"] = decision.reason_by_ticker
        session["pre_holdings"] = holdings_qty_snapshot(parsed)
        session["pre_auto_rp_cash_krw"] = float(
            getattr(parsed, "auto_rp_cash_krw", 0.0) or 0.0
        )
        save_session(STATE_DIR, session)
        st.session_state["preview_plan"] = plan
        st.success(f"확정 · run{run_id}")
        st.rerun()

    st.subheader("3. 오늘의 실행 지시서")
    plan = st.session_state.get("preview_plan") or _plan_from_dict(session.get("execution_plan"))
    if plan is None:
        st.caption("확정/미리보기 지시서 없음")
    else:
        checked = set(session.get("checked_ids") or [])
        preview_parsed = st.session_state.get("preview_parse")
        ticker_names = _build_ticker_name_lookup(
            snap=ctx["snapshot"],
            parsed=preview_parsed,
            portfolio=port,
        )
        ticker_names = _fill_missing_display_names(
            ticker_names,
            _name_fill_symbols(
                candidates,
                session.get("rejected_tickers") or [],
                plan,
            ),
        )
        holdings_meta = _holdings_lookup(preview_parsed)
        cancel_rows = _cancel_buy_reservation_rows(plan, session)
        if cancel_rows:
            session = _render_checklist_block(
                "⛔ 예약매수 취소",
                "cancel_buy",
                cancel_rows,
                session,
                checked,
                names=ticker_names,
                holdings=holdings_meta,
            )
        cancel_sell_rows = _cancel_sell_reservation_rows(plan, session)
        if cancel_sell_rows:
            session = _render_checklist_block(
                "⛔ 예약매도 취소",
                "cancel_sell",
                cancel_sell_rows,
                session,
                checked,
                names=ticker_names,
                holdings=holdings_meta,
            )
        rp_rows = _rp_sell_rows(plan, session)
        if rp_rows:
            session = _render_checklist_block(
                "💵 외화 자동 RP 매도",
                "rp_sell",
                rp_rows,
                session,
                checked,
                names=ticker_names,
                holdings=holdings_meta,
            )
        session = _render_checklist_block(
            "🚨 긴급 시장가 매도",
            "emergency",
            plan.emergency_sells,
            session,
            checked,
            names=ticker_names,
            holdings=holdings_meta,
        )
        session = _render_checklist_block(
            "📤 예약 시장가 매도",
            "sched_sell",
            plan.scheduled_sells,
            session,
            checked,
            names=ticker_names,
            holdings=holdings_meta,
        )
        session = _render_checklist_block(
            "📥 예약 시장가 매수",
            "sched_buy",
            plan.scheduled_buys,
            session,
            checked,
            names=ticker_names,
            holdings=holdings_meta,
        )
        session = _render_checklist_block(
            "🛡️ 트레일링 감시주문",
            "trail",
            plan.trailing_auto_orders,
            session,
            checked,
            names=ticker_names,
            holdings=holdings_meta,
        )

    st.subheader("4. 이행 검증 (2차 업로드)")
    vcols = st.columns(5)
    v0621 = vcols[0].file_uploader("0621 종합잔고", type=["csv"], key="v0621")
    v0632 = vcols[1].file_uploader("0632 국내주식예약주문내역", type=["csv"], key="v0632")
    v9453 = vcols[2].file_uploader("9453 해외주식예약주문내역", type=["csv"], key="v9453")
    v8570 = vcols[3].file_uploader("8570 국내주식서버자동주문", type=["csv"], key="v8570")
    v9380 = vcols[4].file_uploader("9380 해외주식서버자동주문", type=["csv"], key="v9380")
    if st.button("이행 검증 실행"):
        if plan is None:
            st.error("확정 지시서 없음")
        else:
            stage = STATE_DIR / "uploads" / f"{today}_verify"
            name_map = load_name_symbol_map(NAME_MAP_PATH)
            paths = HtsPaths(
                balance_0621=_save_upload(v0621, stage, "0621.csv"),
                reserve_kr_0632=_save_upload(v0632, stage, "0632.csv"),
                reserve_us_9453=_save_upload(v9453, stage, "9453.csv"),
                auto_kr_8570=_save_upload(v8570, stage, "8570.csv"),
                auto_us_9380=_save_upload(v9380, stage, "9380.csv"),
            )
            pre = st.session_state.get("preview_parse")
            if pre is None:
                try:
                    _rehydrate_preview_from_disk(
                        day=today,
                        session=session,
                        snap=ctx["snapshot"],
                        gates=gates,
                        settings=settings,
                        preserve_committed_plan=bool(session.get("committed")),
                    )
                except Exception as exc:
                    st.caption(f"1차 잔고 복원 생략: {exc}")
                pre = st.session_state.get("preview_parse")
            pre = resolve_verify_pre_parse(pre, session.get("pre_holdings"))
            if paths.balance_0621 is None:
                st.error("0621 필요")
            elif pre is None:
                st.error(
                    "아침 1차 잔고가 없어 이행 검증을 중단합니다. "
                    "오늘 저장된 0621·0655가 있으면 페이지를 새로고침하세요. "
                    "연속성 복원 뒤라면 확정 때 저장된 보유 주수가 세션에 있어야 합니다."
                )
            else:
                slot_err = first_hts_upload_error(
                    {
                        "0621": paths.balance_0621,
                        "0632": paths.reserve_kr_0632,
                        "9453": paths.reserve_us_9453,
                        "8570": paths.auto_kr_8570,
                        "9380": paths.auto_us_9380,
                    }
                )
                if slot_err is not None:
                    st.error(slot_err.message)
                    st.stop()
                post = parse_hts_bundle(
                    paths,
                    name_map,
                    ignored_tickers=tuple(settings.get("ignored_tickers") or ["2563"]),
                )
                vr = verify_execution(
                    plan,
                    pre_parse=pre,
                    post_parse=post,
                    asof=today,
                    market_asof=_reservation_market_asof(meta),
                    pre_auto_rp_cash_krw=session.get("pre_auto_rp_cash_krw"),
                )
                session["verify_result"] = vr.to_dict()
                save_session(STATE_DIR, session)
                run_id = int(session.get("run_id") or next_run_id(AUDIT_DIR, today))
                write_decision_trace(
                    AUDIT_DIR, today, run_id, plan=plan, verify=vr, extras={"event": "verify"}
                )
                append_ops_record(
                    STATE_DIR,
                    build_verify_record(
                        date=today,
                        run_id=run_id,
                        verify=vr,
                        plan=plan,
                        gates=session.get("gates") or gates,
                        batch_meta={
                            **dict(meta or {}),
                            "snapshot_date": ctx.get("day") or meta.get("snapshot_date"),
                            "asof_kr": session.get("asof_kr")
                            or meta.get("kr_asof_date")
                            or meta.get("asof_kr"),
                            "asof_us": session.get("asof_us")
                            or meta.get("us_asof_date")
                            or meta.get("asof_us"),
                        },
                    ),
                )
                st.dataframe(
                    pd.DataFrame(_verify_table_rows(vr.items)),
                    use_container_width=True,
                )
    else:
        saved_verify = session.get("verify_result") or {}
        saved_items = (
            saved_verify.get("items") if isinstance(saved_verify, Mapping) else None
        )
        if saved_items:
            st.caption("마지막 이행 검증")
            st.dataframe(
                pd.DataFrame(_verify_table_rows(saved_items)),
                use_container_width=True,
            )

# ===================== Tab 2 =====================
with tab2:
    st.subheader("보유 비교 · 세부")
    held = [t for t, p in port.positions.items() if p.shares > 0]
    if not held:
        st.caption("보유 없음")
    else:
        period_options = ["1M", "3M", "6M", "1Y"]
        default_period_idx = (
            period_options.index(DEFAULT_CHART_PERIOD)
            if DEFAULT_CHART_PERIOD in period_options
            else 1
        )
        period = st.selectbox(
            "기간",
            period_options,
            index=default_period_idx,
            key="tab2_period",
        )
        ticker_names_tab2 = _build_ticker_name_lookup(
            snap=ctx["snapshot"],
            portfolio=port,
            parsed=st.session_state.get("preview_parse"),
        )
        snap = ctx["snapshot"]
        ordered_held = sort_symbols_by_fms(held, snap if not snap.empty else None)
        option_labels = detail_option_labels(ordered_held, ticker_names_tab2)

        held_key = tuple(ordered_held)
        try:
            prices = _cached_portfolio_prices_krw(period, held_key)
        except Exception as exc:
            prices = pd.DataFrame()
            st.warning(f"가격 로드 실패: {exc}")

        # Invalidate detail atoms when the price panel fingerprint changes.
        panel_fp = fingerprint_price_panel(prices) if not prices.empty else ("empty",)
        prev_fp = st.session_state.get("tab2_prices_fp")
        if prev_fp != panel_fp:
            st.session_state["tab2_prices_fp"] = panel_fp
            if DETAIL_ATOM_CACHE_KEY in st.session_state:
                del st.session_state[DETAIL_ATOM_CACHE_KEY]

        in_syms = [
            t
            for t in ordered_held
            if port.positions[t].is_in
            and t in (prices.columns if not prices.empty else [])
        ]
        if in_syms:
            st.plotly_chart(
                make_comparison_fig(
                    prices[in_syms],
                    period_key=period,
                    names=ticker_names_tab2,
                ),
                use_container_width=True,
                config={"displayModeBar": False},
            )

        default_sym = ordered_held[0]
        widget_sym = st.session_state.get(DETAIL_SELECT_KEY)
        if widget_sym not in ordered_held:
            widget_sym = st.session_state.get("tab2_detail")
        detail_sym, detail_idx = reconcile_detail_selection(
            ordered_held,
            widget_sym if isinstance(widget_sym, str) else None,
            default_sym,
        )
        st.session_state[DETAIL_INDEX_KEY] = detail_idx
        # Session-state only: do not also pass index= (Streamlit dual-init warning).
        st.session_state[DETAIL_SELECT_KEY] = detail_sym

        # Title above; select + ▲▼⏬ on one row (collapsed label keeps widgets aligned).
        st.markdown("**세부 종목**")
        nav1, nav2, nav3, nav4 = st.columns(
            [11, 1, 1, 1],
            vertical_alignment="bottom",
        )
        with nav1:
            pick = st.selectbox(
                "세부 종목",
                ordered_held,
                format_func=lambda s: option_labels.get(
                    s, display_name_for_symbol(s, ticker_names_tab2)
                ),
                key=DETAIL_SELECT_KEY,
                label_visibility="collapsed",
            )
            if pick in ordered_held:
                st.session_state[DETAIL_INDEX_KEY] = ordered_held.index(pick)
        # Nav must use on_click: mutating DETAIL_SELECT_KEY after selectbox
        # is instantiated raises StreamlitAPIException (v6.0.6 layout order).
        prev_sym, prev_idx = detail_nav_symbol(ordered_held, detail_idx, "prev")
        next_sym, next_idx = detail_nav_symbol(ordered_held, detail_idx, "next")
        end_sym, end_idx = detail_nav_symbol(ordered_held, detail_idx, "end")
        with nav2:
            st.button(
                "▲",
                disabled=detail_idx <= 0,
                key="tab2_detail_prev",
                help="이전 종목 (FMS 상위)",
                use_container_width=True,
                on_click=_on_detail_nav,
                args=(prev_sym, prev_idx),
            )
        with nav3:
            st.button(
                "▼",
                disabled=detail_idx >= len(ordered_held) - 1,
                key="tab2_detail_next",
                help="다음 종목 (FMS 하위)",
                use_container_width=True,
                on_click=_on_detail_nav,
                args=(next_sym, next_idx),
            )
        with nav4:
            st.button(
                "⏬",
                disabled=detail_idx >= len(ordered_held) - 1,
                key="tab2_detail_end",
                help="맨 끝으로 이동",
                use_container_width=True,
                on_click=_on_detail_nav,
                args=(end_sym, end_idx),
            )

        pos = port.positions[pick]
        snap_row = (
            snap.loc[pick]
            if (not snap.empty and pick in snap.index)
            else None
        )
        hwm = float(pos.highest_3d_median or 0)
        trig = (
            round_tick(
                hwm * (1.0 - ChampionRules().trail_drop_pct), pos.market or "US"
            )
            if hwm
            else 0
        )
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("슬롯", format_slot_status(pos.slot_status, pos.out_reason))
        m2.metric("주수/평단", f"{pos.shares} / {pos.avg_price:,.2f}")
        m3.metric("고점 / 감시가", f"{hwm:,.2f} / {trig:,.2f}")
        m4.metric("분할경과일", str(pos.liquidation_days_passed))

        atom_cache = st.session_state.setdefault(DETAIL_ATOM_CACHE_KEY, {})
        atom_key = (pick, period, panel_fp)
        atom = atom_cache.get(atom_key)
        if atom is None or not atom.is_consistent() or atom.symbol != pick:
            mom_for_atom = snap if not snap.empty else None
            atom = build_detail_view_atom(
                pick,
                prices,
                name_map=ticker_names_tab2,
                mom=mom_for_atom,
                period_key=period,
            )
            if atom is not None:
                atom_cache.clear()
                atom_cache[atom_key] = atom

        if atom is None or not atom.is_consistent() or atom.symbol != pick:
            if not prices.empty and pick in prices.columns:
                st.warning(
                    "세부 보기 데이터 불일치: 캐시를 비운 뒤 다시 시도해 주세요."
                )
        else:
            st.caption(f"**{atom.symbol}** · {atom.display_name}")
            hover_label = display_name_for_symbol(atom.symbol, ticker_names_tab2)
            scale_syms = symbols_for_detail_chart_scale(ordered_held, snap)
            scale_cols = [
                s
                for s in scale_syms
                if s in prices.columns
            ] or [c for c in ordered_held if c in prices.columns]
            if scale_cols:
                ylog = shared_rebased_log_range(prices[scale_cols], period)
                ydd = shared_drawdown_range(prices[scale_cols], period)
            else:
                ylog = shared_rebased_log_range(prices[[pick]], period)
                ydd = shared_drawdown_range(prices[[pick]], period)
            st.plotly_chart(
                make_detail_price_fig(
                    atom.series_krw,
                    hover_label=hover_label,
                    period_key=period,
                    y_log_range=ylog,
                ),
                use_container_width=True,
                config={"displayModeBar": False},
            )
            st.plotly_chart(
                make_drawdown_fig(
                    atom.series_krw,
                    hover_label=hover_label,
                    period_key=period,
                    y_range=ydd,
                ),
                use_container_width=True,
                config={"displayModeBar": False},
            )

# ===================== Tab 3 =====================
with tab3:
    st.subheader("운용 감사")
    dash = build_ops_dashboard(AUDIT_DIR, STATE_DIR)
    ful = dash["fulfillment"]
    a, b, c = st.columns(3)
    a.metric("이행률", f"{ful['rate']*100:.1f}% ({ful['ok']}/{ful['ok']+ful['bad']})")
    b.metric("슬리피지 경보", str(len(dash["slippage_alerts"])))
    c.metric("미완성봉(누적 meta)", str(dash["integrity"]["truncated_bars_total"]))
    if dash["integrity"]["index_gate_warnings"]:
        st.write("지수 게이트 경고", dash["integrity"]["index_gate_warnings"])

    if st.button("패리티 감사 실행"):
        try:
            from scripts.audit_live_vs_backtest import run_parity_audit

            report = run_parity_audit(
                date=ctx["day"] or today,
                state_dir=STATE_DIR,
                audit_dir=AUDIT_DIR,
                btm_repo=ROOT.parent / "BackTestMomentum",
                rejected=session.get("rejected_tickers") or [],
            )
            st.json(report.to_dict())
        except Exception as exc:
            st.warning(f"패리티 스킵/오류: {exc}")

    st.subheader("세션 이력")
    sess_dir = STATE_DIR / "sessions"
    dates = sorted([p.stem for p in sess_dir.glob("*.json")]) if sess_dir.exists() else []
    if dates:
        pick_d = st.selectbox("날짜", dates[::-1], key="hist_date")
        hist = load_session(STATE_DIR, pick_d)
        st.json(
            {
                "committed": hist.get("committed"),
                "checked_ids": hist.get("checked_ids"),
                "verify_result": hist.get("verify_result"),
                "rejected_tickers": hist.get("rejected_tickers"),
            }
        )

    st.subheader("설정")
    ign = st.text_input(
        "ignored_tickers (comma)",
        value=",".join(settings.get("ignored_tickers") or ["2563"]),
    )
    if st.button("설정 저장"):
        settings = {"ignored_tickers": [x.strip() for x in ign.split(",") if x.strip()]}
        save_settings(STATE_DIR, settings)
        st.success("저장됨")

    st.download_button(
        "portfolio_state.json 다운로드",
        data=json.dumps(port.to_dict(), ensure_ascii=False, indent=2),
        file_name="portfolio_state.json",
        mime="application/json",
    )

# ===================== Tab 4: batch force + ops continuity =====================
with tab4:
    st.subheader("배치 강제 실행")
    st.caption(
        "스케줄러 배치가 안 돌았거나 실패했을 때 사용합니다. "
        "유니버스 갱신은 건너뛰고 스냅샷·브레드스만 다시 만듭니다."
    )
    if st.button("배치 강제 실행", key="tab4_force_batch"):
        with st.spinner("daily batch…"):
            from run_daily_batch import run_daily_batch

            run_daily_batch(state_dir=STATE_DIR, skip_universe_update=True)
        st.session_state.pop("ops_status", None)
        st.success("배치 완료")
        st.rerun()

    st.subheader("운용 연속성 (핸드오프)")
    st.caption(
        "원장·세션·관심종목·같은 날 재정합에 쓰는 audit 입력을 ZIP으로 옮겨 PC를 이어갑니다. "
        "**HTS 원본 CSV(`state/uploads`)·cache는 포함되지 않습니다.** "
        "복원 직후 화면은 스냅샷 세션을 보여 줍니다. "
        "다시 정합하려면 「오늘의 실행」에서 0621·0655·8570·9380 등을 다시 올리세요. "
        "audit가 없는 옛 ZIP도 복원되지만, 같은 날 재정합 결과는 원본과 달라질 수 있습니다."
    )
    b_pack, b_up, b_go = st.columns([1.4, 2.2, 1.4])
    with b_pack:
        if st.button("운용데이터 스냅샷", key="tab4_ops_pack"):
            try:
                zname = f"ops_handoff_{today}.zip"
                result = pack_continuity(ROOT, dest=ROOT / zname)
                st.session_state["ops_pack_blob"] = result.blob
                st.session_state["ops_pack_name"] = zname
                st.session_state["ops_status"] = (
                    f"스냅샷 준비됨 · {len(result.files)}개 파일 · {result.size_bytes:,} bytes"
                )
            except Exception as exc:
                st.session_state["ops_status"] = f"스냅샷 실패: {exc}"
        if st.session_state.get("ops_pack_blob"):
            st.download_button(
                "ZIP 다운로드",
                data=st.session_state["ops_pack_blob"],
                file_name=st.session_state.get("ops_pack_name", f"ops_handoff_{today}.zip"),
                mime="application/zip",
                key="ops_pack_dl",
            )
    with b_up:
        ops_zip = st.file_uploader(
            "복원 ZIP",
            type=["zip"],
            key="ops_handoff_upload",
            help="USB·비공개로 받은 ops_handoff_*.zip (HTS uploads 제외; audit 입력은 포함)",
        )
        ops_confirm = st.checkbox("덮어쓰기 확인", key="ops_unpack_confirm")
    with b_go:
        if st.button("운용데이터 복원", key="tab4_ops_unpack"):
            if ops_zip is None:
                st.session_state["ops_status"] = "복원 실패: ZIP을 먼저 선택하세요"
            elif not ops_confirm:
                st.session_state["ops_status"] = "복원 실패: 덮어쓰기 확인에 체크하세요"
            else:
                try:
                    result = unpack_continuity_bytes(ROOT, ops_zip.getvalue())
                    st.session_state["ops_status"] = format_restore_status(len(result.files))
                    st.session_state.pop("ops_pack_blob", None)
                    st.session_state.pop("ops_pack_name", None)
                    st.rerun()
                except Exception as exc:
                    st.session_state["ops_status"] = f"복원 실패: {exc}"

    ops_status = st.session_state.get("ops_status")
    if ops_status:
        sc1, sc2 = st.columns([5, 1])
        if "복원 완료" in str(ops_status):
            sc1.info(ops_status)
        else:
            sc1.caption(ops_status)
        if sc2.button("상태 지우기", key="ops_status_clear"):
            st.session_state.pop("ops_status", None)
            st.rerun()

    st.subheader("운용 성과 분석 다운로드")
    st.caption(
        "기간을 고르면 `state/ops_performance` JSONL을 ZIP으로 받습니다 "
        "(Gemini 등 외부 분석용). 데이터 없는 달은 조용히 건너뜁니다."
    )
    _months = list_ledger_months(STATE_DIR)
    _default_end = datetime.strptime(today, "%Y-%m-%d").date()
    if _months:
        _default_start = datetime.strptime(f"{_months[0]}-01", "%Y-%m-%d").date()
    else:
        _default_start = _default_end.replace(day=1)
    a1, a2, a3 = st.columns([1.4, 1.4, 1.6])
    with a1:
        analysis_from = st.date_input(
            "시작일",
            value=_default_start,
            key="tab4_analysis_from",
        )
    with a2:
        analysis_to = st.date_input(
            "종료일",
            value=_default_end,
            key="tab4_analysis_to",
        )
    with a3:
        if st.button("분석 ZIP 준비", key="tab4_analysis_pack"):
            exported = pack_ops_performance_range(
                STATE_DIR,
                str(analysis_from),
                str(analysis_to),
            )
            if exported.blob:
                zname = f"ops_performance_{exported.date_from}_{exported.date_to}.zip"
                st.session_state["ops_analysis_blob"] = exported.blob
                st.session_state["ops_analysis_name"] = zname
                st.session_state["ops_analysis_status"] = (
                    f"준비됨 · {len(exported.files)}개 파일 · "
                    f"{exported.n_records}건 · {exported.size_bytes:,} bytes"
                )
            else:
                st.session_state.pop("ops_analysis_blob", None)
                st.session_state.pop("ops_analysis_name", None)
                st.session_state["ops_analysis_status"] = (
                    "해당 기간에 기록된 성과 원장이 없습니다"
                )
        if st.session_state.get("ops_analysis_blob"):
            st.download_button(
                "분석 ZIP 다운로드",
                data=st.session_state["ops_analysis_blob"],
                file_name=st.session_state.get(
                    "ops_analysis_name",
                    f"ops_performance_{today}.zip",
                ),
                mime="application/zip",
                key="ops_analysis_dl",
            )
    analysis_status = st.session_state.get("ops_analysis_status")
    if analysis_status:
        st.caption(analysis_status)
