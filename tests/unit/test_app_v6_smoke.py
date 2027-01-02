"""Smoke: app.py syntax + ui.charts figs; legacy Radar sections removed."""

from __future__ import annotations

import ast
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def test_app_py_parses_and_no_legacy_sections():
    src = (ROOT / "app.py").read_text(encoding="utf-8")
    ast.parse(src)
    # legacy radar chrome removed
    assert "가속 보드" not in src
    assert "수익률–변동성" not in src and "수익률-변동성" not in src
    assert "make_motion_scatter" not in src
    assert "오늘의 실행" in src
    assert "포트폴리오 현황" in src
    assert "이력 · 감사 · 설정" in src
    assert "배치 · 연속성" in src
    assert "v6.1.23" in src
    for stale in (
        "v6.1.22",
        "v6.1.21",
        "v6.1.20",
        "v6.1.19",
        "v6.1.18",
        "v6.1.17",
        "v6.1.16",
        "v6.1.15",
        "v6.1.13",
        "v6.1.12",
        "v6.1.11",
        "v6.1.10",
        "v6.1.9",
        "v6.1.8",
        "v6.1.7",
        "v6.1.6",
        "v6.1.5",
        "v6.1.4",
        "v6.1.3",
        "v6.1.2",
    ):
        assert re.search(rf"{re.escape(stale)}(?!\d)", src) is None
    recon_calls = src.split("recon = reconcile_state(")[1:]
    assert len(recon_calls) == 3
    for call in recon_calls:
        chunk = call.split("live_gates")[0].split("session_gates")[0]
        assert "market_asof=_decision_market_asof(" in chunk
        assert "defer_hwm_raise=True" in chunk
    assert "market_asof" in src
    assert "_decision_market_asof" in src
    assert "_reservation_market_asof" in src
    assert "외화자동RP" in src
    assert "auto_rp_cash_krw" in src
    assert "prior_snapshot" in src
    assert "P1-1" in src
    assert "P1-4" in src
    assert "label_visibility=\"collapsed\"" in src or "label_visibility='collapsed'" in src
    assert "vertical_alignment=\"bottom\"" in src or "vertical_alignment='bottom'" in src
    # Detail nav must mutate selectbox key via on_click (before widgets), not after.
    assert "on_click=_on_detail_nav" in src
    assert "detail_nav_symbol" in src
    assert "st.session_state[DETAIL_SELECT_KEY] = ordered_held[" not in src
    # Session-state only for detail_selectbox — no index= dual-init warning.
    assert "key=DETAIL_SELECT_KEY" in src
    assert "index=detail_idx" not in src
    assert "block-container" in src
    assert "padding-top: 1.0rem" in src
    assert "format_gates_us_kr" in src
    assert "format_slot_status" in src
    assert "_format_batch_run_at" in src
    assert "배치 완료" in src
    assert "commit_not_ready_message" in src
    assert "format_restore_status" in src
    assert "primary_balance_cash_present" in src
    # batch / ops handoff live on tab 4 — not crowding the status metrics row
    assert "배치 · 연속성" in src and "tab4" in src
    assert "tab4_force_batch" in src and "tab4_ops_pack" in src
    assert "0632 국내주식예약주문내역" in src
    assert "open_reservations" in src or "_build_plan" in src
    assert "filter_intents_against_reservations" in src
    assert "append_ops_record" in src
    assert "build_commit_record" in src
    assert "build_verify_record" in src
    assert "pack_ops_performance_range" in src
    assert "tab4_analysis_pack" in src
    assert "운용 성과 분석 다운로드" in src
    # refresh must not hide commit — rehydrate + labeled commit section
    assert "_rehydrate_preview_from_disk" in src
    assert "preserve_committed_plan" in src
    assert "resolve_verify_pre_parse" in src
    assert "same_day_trail_fill_inputs" in src
    assert "state_dir=STATE_DIR" in src
    assert "pre_holdings" in src
    assert "pre = post" not in src
    assert "아침 1차 잔고가 없어 이행 검증을 중단합니다" in src
    assert "checked_ids" in src
    assert "plan_seq" in src
    assert "bump_plan_generation" in src
    assert "checklist_widget_key" in src
    assert 'key=f"chk_{iid}"' not in src
    assert "verify_execution(" in src
    assert "checked_ids" not in src.split("verify_execution(")[1][:400]
    assert '"cancel_buy": "예약매수취소"' in src or "'cancel_buy': '예약매수취소'" in src
    assert "마지막 이행 검증" in src
    assert "_verify_table_rows" in src
    assert "지시서 최종 확정" in src
    assert "2-b. 지시서 최종 확정" in src
    assert "확정 취소 (다시 검토)" in src
    assert "cancel_committed_instruction" in src
    assert "거부됨" in src
    assert "차트 다시 보기" in src
    assert "_format_checklist_label" in src
    assert "sort_checklist_items" in src
    assert "names_from_portfolio" in src
    assert "load_symbol_names_cache" in src
    assert "ensure_symbol_names" in src
    assert "name_lookup_attempted" in src
    assert "_fill_missing_display_names" in src
    assert "_streamlit_script_running" in src
    assert "ttl=21600" in src
    assert "매도하세요" in src
    # 2nd-upload labels include Kairos screen names (from export filenames)
    assert "0632 국내주식예약주문내역" in src
    assert "9453 해외주식예약주문내역" in src
    assert "8570 국내주식서버자동주문" in src
    assert "9380 해외주식서버자동주문" in src
    assert "first_hts_upload_error" in src
    assert "_live_gates" in src
    # portfolio tab: v5-style detail labels / cache / default 3M
    assert "_cached_portfolio_prices_krw" in src
    assert "DEFAULT_CHART_PERIOD" in src
    assert "detail_option_labels" in src
    assert "sort_symbols_by_fms" in src
    assert "DETAIL_ATOM_CACHE_KEY" in src
    assert "symbols_for_detail_chart_scale" in src
    assert "보유 비교 · 세부" in src
    # candidate charts: same default 3M window/load as portfolio detail; names like detail
    assert 'build_prices_krw_from_symbols("6M"' not in src
    assert 'period_key="6M"' not in src
    assert "cand_period = DEFAULT_CHART_PERIOD" in src
    assert "display_name_for_symbol(cand, cand_names)" in src
    assert 'st.caption(f"**{cand}** · {raw_name}")' in src
    assert 'st.caption(f"**{rej}** · {raw_name}")' in src
    assert "hover_label=pretty" in src
    # portfolio tab keeps the only period select; candidate panel does not add one
    assert src.count('key="tab2_period"') == 1
    assert 'key="cand_period"' not in src
    # candidate charts: one cached batch panel, not per-ticker uncached download
    cand_panel = src.split(
        "candidates = entry_candidates_from_decision("
    )[1].split(
        'st.subheader("2-b. 지시서 최종 확정")'
    )[0]
    assert "build_prices_krw_from_symbols(" not in cand_panel
    assert "build_prices_krw_from_symbols(cand_period, [cand])" not in src
    assert "_candidate_review_prices_krw(" in cand_panel
    assert "chart_symbols" in cand_panel
    assert "_fill_missing_display_names(" in cand_panel
    assert "_name_fill_symbols(candidates, rejected_rows, plan)" in cand_panel
    assert "plan," in cand_panel.split("rejected_rows")[0]
    assert "조건을 충족하는 추가 후순위 후보가 없습니다." in cand_panel
    assert "차트 데이터를 불러오지 못했습니다" in cand_panel
    assert 'key="cand_period"' not in src
    assert "@st.fragment" not in src
    checklist_src = src.split('st.subheader("3. 오늘의 실행 지시서")')[1].split(
        'st.subheader("4. 이행 검증 (2차 업로드)")'
    )[0]
    assert "_fill_missing_display_names(" in checklist_src
    assert "_name_fill_symbols(" in checklist_src
    assert "_cancel_buy_reservation_rows" in checklist_src
    assert '"cancel_buy"' in checklist_src or "'cancel_buy'" in checklist_src
    assert "예약매수 취소" in checklist_src
    assert "예약매수 취소 필요" not in checklist_src
    assert "_rp_sell_rows" in checklist_src
    assert '"rp_sell"' in checklist_src or "'rp_sell'" in checklist_src
    assert "외화 자동 RP 매도" in checklist_src
    assert "pre_auto_rp_cash_krw" in src
    assert "9453 해외주식예약주문내역" in src
    assert "0632 국내주식예약주문내역" in src
    assert "예약매수" in src and "주를 취소하세요." in src
    assert "scheduled_buys" in src.split("def _plan_scheduled_buy_tickers")[1].split("def ")[0]
    helper = src.split("def _candidate_review_prices_krw")[1].split("def ")[0]
    assert "_cached_portfolio_prices_krw" in helper
    assert "tuple(sorted(candidates))" in helper
    assert "st.session_state" in helper
    assert "panel.columns" in helper
    assert "missing" in helper


def test_reconcile_bumps_plan_but_rehydrate_and_commit_do_not():
    src = (ROOT / "app.py").read_text(encoding="utf-8")
    rehydrate = src.split("def _rehydrate_preview_from_disk")[1].split("def ")[0]
    assert "bump_plan_generation" not in rehydrate
    assert "checked_ids" not in rehydrate
    assert "plan_seq" not in rehydrate
    assert "market_asof=_decision_market_asof" in rehydrate
    assert "reservation_market_asof" in rehydrate
    assert "_reservation_market_asof" in rehydrate
    assert "open_reservations=_decision_open_reservations" in rehydrate
    assert '_plan_from_dict(session.get("execution_plan"))' in rehydrate
    assert "committed_plan if committed_plan is not None else plan" in rehydrate
    preserve = rehydrate.split("if preserve_committed_plan:")[1].split("return True")[0]
    assert 'session["execution_plan"]' not in preserve
    cancel_rebuild = src.split("def _rebuild_preview_after_commit_cancel")[1].split("def ")[0]
    assert "market_asof=_decision_market_asof" in cancel_rebuild
    assert "reservation_market_asof" in cancel_rebuild
    assert "_reservation_market_asof" in cancel_rebuild
    assert "open_reservations=_decision_open_reservations" in cancel_rebuild

    reconcile = src.split('st.subheader("1. HTS 1차 업로드 & 정합")')[1].split(
        'st.subheader("2. 신규 · 재편입 후보 심사")'
    )[0]
    assert "bump_plan_generation(session)" in reconcile
    assert "_clear_checklist_widget_keys()" in reconcile
    assert "market_asof=_decision_market_asof" in reconcile
    assert "reservation_market_asof=_reservation_market_asof(meta)" in reconcile
    assert "market_asof=res_asof" in reconcile
    assert "open_reservations=_decision_open_reservations" in reconcile
    summary = src.split('hs = session.get("hts_summary") or {}')[1].split(
        'st.subheader("2. 신규 · 재편입 후보 심사")'
    )[0]
    assert "pending_entry_buys" in summary
    assert "force_circulation_skipped_reason" in summary
    assert "미체결 매수 예약" in summary
    assert "같은 날 이미 강제순환을 실행해 오늘은 다시 강제순환하지 않습니다." in summary
    assert "시장 기준일이 진행되지 않아 강제순환을 건너뜁니다." in summary
    assert 'if pending_buys:' in summary
    assert 'if skip_reason == "same_asof":' in summary
    assert "예약매수 취소 필요" not in summary
    assert "conflicting_buy_reservations" not in summary

    skip = src.split('st.subheader("2. 신규 · 재편입 후보 심사")')[1].split(
        'st.subheader("2-b. 지시서 최종 확정")'
    )[0]
    assert "bump_plan_generation" not in skip
    assert "market_asof=_decision_market_asof" in skip
    assert "rejected_market_asof" in skip
    assert "_sync_rejected_to_market_asof" in src
    assert "reservation_market_asof=_reservation_market_asof(meta)" in skip
    assert "open_reservations=_decision_open_reservations" in skip
    assert "retain_checked_ids_for_plan" in skip
    assert "_clear_stale_checklist_widget_keys" in skip
    assert "st.expander(" in src
    assert "확정됨 — 펼쳐서 보기" in src
    assert "disabled=review_locked" in skip
    assert "rejected_tickers_for_review_panel" in src
    assert "차트 다시 보기" in skip
    assert 'session["reason_by_ticker"] = decision.reason_by_ticker' in skip
    assert 'session["execution_plan"] = plan.to_dict()' in skip
    assert 'st.session_state["preview_decision"] = decision' in skip
    assert 'st.session_state["preview_plan"] = plan' in skip
    assert "st.rerun()" in skip

    commit = src.split('st.subheader("2-b. 지시서 최종 확정")')[1].split(
        'st.subheader("3. 오늘의 실행 지시서")'
    )[0]
    assert "bump_plan_generation" not in commit
    assert "checked_ids" not in commit
    assert "market_asof=_decision_market_asof" in commit
    assert "reservation_market_asof=_reservation_market_asof(meta)" in commit
    assert "open_reservations=_decision_open_reservations" in commit
    assert "확정 취소 (다시 검토)" in commit
    assert "cancel_committed_instruction" in commit
    assert "_rebuild_preview_after_commit_cancel" in commit
    assert "_clear_checklist_widget_keys" in commit

    checklist = src.split("def _render_checklist_block")[1].split("def ")[0]
    assert "checklist_widget_key(session.get(\"plan_seq\", 0), iid)" in checklist
    assert "bump_plan_generation" not in checklist
    assert "on_change=_on_checklist_checkbox_change" in checklist
    assert "st.rerun()" not in checklist
    callback = src.split("def _on_checklist_checkbox_change")[1].split("def ")[0]
    assert "toggle_checked" in callback
    assert "save_session" in callback
    assert "st.rerun()" not in callback


def test_plan_from_dict_old_session_without_cancel_buy_key():
    from app import _plan_from_dict

    loaded = _plan_from_dict(
        {
            "emergency_sells": [],
            "scheduled_sells": [],
            "scheduled_buys": [],
            "trailing_auto_orders": [],
        }
    )
    assert loaded is not None
    assert loaded.cancel_buy_reservations == []
    assert loaded.rp_sells == []


def test_cancel_buy_reservation_warning_copy():
    from app import (
        _cancel_buy_reservation_rows,
        _format_cancel_buy_checklist_label,
        _format_cancel_buy_reservation_warning,
    )

    us = _format_cancel_buy_reservation_warning(
        {"ticker": "RCEL", "market": "US", "qty": 5, "name": "아비타 메디컬"},
        names={"RCEL": "아비타 메디컬"},
    )
    assert us == (
        "⚠️ 9453 해외주식예약주문내역에서 RCEL(아비타 메디컬) "
        "예약매수 5주를 먼저 취소하세요 (매도 지시와 충돌)."
    )
    kr = _format_cancel_buy_reservation_warning(
        {"ticker": "035760.KQ", "market": "KR", "qty": 4, "name": "CJ ENM"},
        names={"035760.KQ": "CJ ENM"},
    )
    assert kr == (
        "⚠️ 0632 국내주식예약주문내역에서 035760.KQ(CJ ENM) "
        "예약매수 4주를 먼저 취소하세요 (매도 지시와 충돌)."
    )
    line = _format_cancel_buy_checklist_label(
        {
            "ticker": "RCEL",
            "market": "US",
            "qty": 34,
            "name": "아비타 메디컬",
            "sell_qty": 37,
        },
        names={"RCEL": "아비타 메디컬"},
    )
    assert line == "9453 해외주식예약주문내역에서 RCEL(아비타 메디컬) 예약매수 34주를 취소하세요."
    kr_line = _format_cancel_buy_checklist_label(
        {"ticker": "035760.KQ", "market": "KR", "qty": 4, "name": "CJ ENM"},
        names={"035760.KQ": "CJ ENM"},
    )
    assert kr_line == "0632 국내주식예약주문내역에서 035760.KQ(CJ ENM) 예약매수 4주를 취소하세요."

    class _OldPlan:
        scheduled_sells = [
            {"ticker": "RCEL", "side": "SELL", "qty": 37, "reason_code": "FORCE_LIQ_G2"}
        ]

    rows = _cancel_buy_reservation_rows(
        _OldPlan(),
        {
            "execution_plan": {
                "emergency_sells": [],
                "scheduled_sells": [
                    {
                        "ticker": "RCEL",
                        "side": "SELL",
                        "qty": 37,
                        "urgency": "SCHEDULED",
                        "reason_code": "FORCE_LIQ_G2",
                        "market": "US",
                    }
                ],
                "scheduled_buys": [],
                "trailing_auto_orders": [],
                "cancel_buy_reservations": [
                    {
                        "ticker": "RCEL",
                        "name": "아비타 메디컬",
                        "market": "US",
                        "qty": 34.0,
                        "reservation_id": "850",
                    }
                ],
            }
        },
    )
    assert [row["ticker"] for row in rows] == ["RCEL"]
    assert rows[0]["qty"] == 34.0


def test_reservation_market_asof_morning_empty_meta_uses_prior_session(monkeypatch):
    """08:30 with empty meta must not expire today's reservation via calendar today."""
    from datetime import datetime
    from zoneinfo import ZoneInfo

    import app as app_mod

    monkeypatch.setattr(app_mod, "_load_json", lambda path: {})
    now = datetime(2026, 12, 29, 8, 30, tzinfo=ZoneInfo("Asia/Seoul"))
    got = app_mod._reservation_market_asof({}, now_kst=now)
    assert got["KR"] != "2026-12-29"
    assert got["US"] != "2026-12-29"
    assert got == {"KR": "2026-12-28", "US": "2026-12-28"}


def test_ui_charts_fig_smoke():
    from ui.charts import make_comparison_fig, make_detail_price_fig, make_drawdown_fig

    idx = pd.bdate_range("2025-01-01", periods=60)
    s = pd.Series(np.linspace(100, 120, 60), index=idx)
    df = pd.DataFrame({"AAA": s})
    assert len(make_comparison_fig(df, period_key="3M").data) == 1
    assert len(make_detail_price_fig(s, hover_label="A", period_key="3M").data) >= 4
    assert len(make_drawdown_fig(s, period_key="3M").data) == 1
