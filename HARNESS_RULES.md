# HARNESS_RULES.md — Harness Engineering 원칙

> **세션 시작 시 최우선 참조 문서.**  
> 이 프로젝트의 모든 코드 수정·기능 추가·버그 수정은 본 문서의 원칙을 따른다.  
> 문서와 코드가 상충하면 우선순위는 **1) 실제 동작 소스코드 → 2) `.cursorrules` → 3) 본 문서 및 `docs/*.md`**.

최종 갱신: 2027-01-02 (KST) · 제품 버전 v6.1.23

---

## 0. 현재 구축된 검증 하네스 (v6.0.0 / v5.3.x 계승)

### Strategy / 일일 배치 / 콕핏 (Phase 3-1 · 3-2 · 3-3)

| 자산 | 역할 | 검증 방법 |
|------|------|-----------|
| `strategy/rules.py` (`ChampionRules`) | 트레일 기하 상수 SSOT (순수; +10% / −7% / 40%) | `test_v2_regime` |
| `strategy/trailing.py` | v6.1.0 T2 재무장 헬퍼 (`prev_hwm` · MED3 돌파 · 레거시 잠금) · v6.1.15 당일 MED3 무장 재평가 · `trailing_disarmed` 분리 · v6.1.16 `trail_can_fire`는 HWM을 올리지 않음 · v6.1.19 의사결정은 사전 세션 무장(원장 `trailing_armed`)·HWM으로만 발화하고, 검사 뒤 `refresh_trail_for_next_session`이 MED3 무장·T2 재무장·HWM 상승 · 기존 무장 종목은 MED3 결측에도 Low 발화, 미발화면 HWM·무장 유지, 발화 시 MED3 없으면 직전 HWM 유지 · `last_trail_asof` 동일 세션 스킵(`row_asof` 결측이면 스킵 안 함) · v6.1.23 휴장으로 `AsOf_Date`만 전진하고 `Bar_Date`가 그대로이면 이미 평가한 봉을 다시 발화하지 않음 · `record_post_entry_close`/`effective_post_entry_med3` (shares=0은 누적 안 함) · v6.1.21 `apply_confirmed_trail_fill`은 `trail_pending_*`에 지시 직전 상태를 남기고, `settle_unfilled_trail_lock`은 수량이 줄지 않으면 잠금을 되돌리며 수량이 줄면 대기를 지움 | `test_t2_trailing_rearm` / `test_live_btm_parity` |
| `strategy/completed_bars.py` | KST 기준 미완성 장중봉 절단 | `test_completed_bars` |
| `strategy/regime.py` | breadth_trend + 지수 SMA 게이트 · effective max | `test_v2_regime` |
| `strategy/models.py` | Position/Portfolio/OrderIntent/ExecutionPlan DTOs · `last_liq_asof`(옛 JSON은 None) · `last_trail_asof`(옛 JSON은 None) · `trailing_disarmed`(옛 JSON은 sold이고 비무장이면 True) · `entry_market_asof`(옛 JSON은 None) · `post_entry_closes`(옛 JSON은 보유면 None, `shares == 0`이면 빈 목록) · v6.1.17 `ReservationOrder.price_type` · `AutoWatchOrder.order_type`/`above_condition`/`trailing_stop` (기본값 `""`) · v6.1.18 `ExecutionPlan.rp_sells` (옛 JSON은 키 없으면 `[]`) · v6.1.19 `ExecutionPlan.cancel_sell_reservations` (옛 JSON은 키 없으면 `[]`) · v6.1.21 `trail_pending_shares`/`trail_pending_hwm`/`trail_pending_prev_hwm`/`trail_pending_sold`/`trail_pending_armed`/`trail_pending_disarmed`(옛 JSON은 None) | `test_liquidation_days_asof` / `test_t2_trailing_rearm` / `test_state_reconciler` / `test_order_planner_and_verifier` |
| `strategy/hts_parser.py` | HTS 6 CSV (0621/0655/8570/9380/0632/9453) · `normalize_number`가 `USD`/`KRW` 접두와 `₩$€¥£` 기호를 벗김 · 가용현금·평가자산 = 0655 D+2 + 0621 외화 자동 RP(이름에 `자동매수형` 또는 코드가 `USDRP`로 시작) 평가. 행 없음·평가 0이면 0655만. 일반 RP·채권·USD 통화행·2563은 보유에서 제외하고 현금에 넣지 않음 · `parse_hts_bundle`은 올린 0632/9453 시장을 `loaded_reservation_markets`에 기록 · 0632 `가격유형` / 9453 `가격조건` → `price_type` · 8570/9380 `주문유형`/`이상조건`/`트레일링스탑` | `test_hts_parser` + `tests/fixtures/hts/` |
| `strategy/hts_slot_validate.py` | 업로드 슬롯/형식 fail-closed (유사 파일 거부) | `test_hts_slot_validate` |
| `strategy/reservation_net.py` | 0632/9453 open 판정 (취소·접수완료·과거 실행일/asof · 시장 마감일 `market_asof`에서 `target_date` ≤ 마감일이면 만료) · 같은 방향 상계 · v6.1.19 시장가 지시는 빈 `price_type` 또는 시장가만 상계 · `qty > 0`이면 같은 방향 살아 있는 예약 수량 합이 지시 주수와 같을 때만 상계 · 상계 제외 시 같은 방향 살아 있는 예약을 취소 행으로 모음(빈 `price_type` 제외) · SELL vs 살아 있는 BUY 충돌 (`find_conflicting_buy_reservations`) | `test_reservation_net` |
| `hts_parser.reservation_target_date` | Kairos `주문실행기간`·`최종주문일`/`주문일자` 우선 (등록/접수 후순위) | `test_hts_parser` (kairos 0632/9453) |
| `strategy/state_reconciler.py` | 0621 ↔ ledger (init/HWM/missed trail · T2 `prev_hwm`) · 당일 MED3 무장 · 선택 `market_asof` · 콕핏은 `defer_hwm_raise=True`로 사전 HWM 유지 · 같은 날 유효 확정 뒤 pre 원장 재정합은 `share_drop_confirms_trail=True`와 직전 확정 지시서 `EXIT_MISSED_TRAILING` 또는 8570/9380 감시주문 소멸이 있을 때만 0621 수량 감소를 트레일 체결로 한 번 반영 · v6.1.21 미체결 트레일 잠금은 0621 수량이 지시 당시보다 줄지 않으면 해제하고, 감시가 없고 다시 무장되면 REGISTER · 실제 수량 감소는 T2 대기 유지 · 운용 중 새 종목은 `post_entry_closes`로 시작(빈 원장 부트스트랩은 스냅샷 MED3) | `test_state_reconciler` / `test_t2_trailing_rearm` |
| `strategy/decision_engine.py` | BTM Steps 1–5 순수 일일 의사결정 · T2 재무장 · v6.1.19 발화 검사는 사전 세션 무장·HWM · 당일 MED3 무장·T2 재무장·HWM은 검사 뒤에만 · 기존 무장 종목은 MED3 결측에도 Low 발화 · `last_trail_asof`가 현재 `Bar_Date`(없으면 `row_asof`)와 같거나, 옛 원장의 시장 AsOf가 현재 `Bar_Date` 이상이면 재평가 생략(확정 직전 원장이 없을 때 안전장치) · 신규 편입 플레이스홀더에 `entry_market_asof`·빈 `post_entry_closes` · 남은 미체결 플레이스홀더는 `entry_market_asof` 전진 · 매수 후 종가가 없고 비무장인 신규 종목만 트레일 생략 · 분할 경과일은 시장 as-of·미체결 매도 예약·같은 날 재호출에서 올리지 않음 · 장 마감 뒤 만료된 매도 예약은 경과일을 멈추지 않음 (`reservation_market_asof`) · 미체결 매수 예약은 IN 슬롯 점유 · 같은 as-of/정체 시장 as-of면 강제순환 Step 4 생략 · 매도 지시와 살아 있는 매수 예약이 겹치면 `diagnostics["conflicting_buy_reservations"]`에 티커를 남기고 SELL은 그대로 | `test_v2_decision_engine` / `test_t2_trailing_rearm` / `test_liquidation_days_asof` / `test_force_circulation_guard` / `test_order_planner_and_verifier` |
| `strategy/order_planner.py` / `verifier.py` | 실행 계획 · KRX tick · 8570/9380 diff (`trailing_armed`·주수; 재무장 시 `trailing_sold`여도 등록) · 같은 방향 예약 상계 후 남은 SELL과 살아 있는 BUY 예약을 `cancel_buy_reservations`에 기록 · 상계하지 않은 시장가 지시의 틀린 같은 방향 예약은 매수면 `cancel_buy_reservations`, 매도면 `cancel_sell_reservations` (옛 JSON은 키 없으면 빈 목록) · 2nd-upload verify (아침 1차 잔고/`pre_holdings`; 없으면 2차 잔고로 대체하지 않고 중단) · 장 마감 뒤 만료 예약 행은 `RESERVED_OK`가 아님 · 예약매수·예약매도 취소는 매도·매수보다 먼저 보고, 해당 0632/9453 미업로드는 `MISSING` · 틀린 예약이 빠지면 `CANCELLED_OK`(새 시장가 예약은 오탐하지 않음) · 틀린 예약이 남거나 체결되면 `MISMATCH` · 재지시 매수·매도는 시장가·수량을 따로 판정 · v6.1.17 시장가 지시의 예약 `price_type`≠시장가 → `MISMATCH` · 살아 있는 동일 방향 예약수량 합 ≠ 지시 주수 → `QTY_MISMATCH` · 빈 `price_type`은 하위 호환 · `limit_price` 있는 지정가 지시는 시장가 강제 없음 · 감시주문 `order_type`≠시장가 또는 이상조건/트레일링스탑 오설정 → `MISMATCH` · 기존 trig·qty 검사 유지 · v6.1.18 순수 현금(`available_cash_krw - auto_rp_cash_krw`)이 (당일 매수 + 취소 제외 미체결 매수 예약)×1.10보다 부족하고 자동 RP가 있으면 `rp_sells` · 2차 검증은 RP 감소 95% 이상 또는 잔액 0이면 `EXECUTED`, 일부 감소는 `QTY_MISMATCH`, 무변동은 `MISSING` · 아침 파서가 없으면 `pre_auto_rp_cash_krw` 폴백 | `test_order_planner_and_verifier` / `test_t2_trailing_rearm` |
| `strategy/audit_logger.py` | Layer-1 입력 아카이브 · Layer-2 JSONL | `test_audit_logger` |
| `strategy/ops_performance.py` | 운용 성과 원장(append-only JSONL · 기간 ZIP export · continuity 포함) · `commit`/`verify`/`commit_cancel` | `test_ops_performance` |
| `strategy/audit_report.py` | Layer-4 이행률·슬리피지 bp·무결성 · 패리티 분류 | `test_audit_report` / `test_audit_live_vs_backtest` |
| `scripts/audit_live_vs_backtest.py` | Layer-3 live vs BTM Champion 교차 감사 CLI | `test_audit_live_vs_backtest` (mock) |
| `ui/charts.py` / `ui/session_store.py` | Plotly fig 빌더 · 일일 세션 JSON (`pre_holdings` · `plan_seq` · `rejected_market_asof` 포함) · 기본 차트 창 `DEFAULT_CHART_PERIOD`=3M · 새 정합은 `plan_seq`+1·`checked_ids` 비움 · F5는 현재 라운드 체크 유지 · 옛 JSON `plan_seq` 없으면 0 · 옛 JSON `rejected_market_asof` 없으면 None · Skip 거부 행은 `rejected_tickers_for_review_panel` · 해당 시장 완료일 전진 시 그 시장 Skip만 해제 · 심사 후보는 `entry_candidates_from_decision`가 reason·new_buys·scheduled_buys NEW_ENTRY/READMIT를 합치고 rejected 제외 · 충돌·틀린 예약매수 취소 줄은 `cancel_buy` 체크 id · 틀린 예약매도 취소 줄은 `cancel_sell` 체크 id · RP 매도 줄은 `rp_sell` 체크 id · 블록 순서는 cancel_buy → cancel_sell → rp_sell → emergency → sched_sell → sched_buy → trail · 옛 세션 `pre_auto_rp_cash_krw` 없으면 None | `test_charts_smoke` / `test_session_store` / `test_candidate_skip_panel` / `test_app_v6_smoke` |
| `ui/commit_cancel.py` | 확정 취소: `portfolio_state_pre.json` 바이트 복원 · audit 유지 · `commit_cancel` append · 검증 항목/`pre` 없음이면 차단 · 같은 날 재정합 prior는 오늘 유효한 마지막 확정의 pre 파일(세션 `committed` 무관; 취소 뒤에는 live 원장) | `test_commit_cancel` |
| `ui/ticker_names.py` | 체크리스트·후보 표시명 · `symbol_names_cache.json` load/merge-atomic save · 빠진 티커만 `ensure_symbol_names` (기본 Yahoo shortName/longName; 실패 시 티커 fallback; 빈 값·티커 동일 이름 미저장) | `test_ticker_names` |
| `app.py` | 4탭 실행 콕핏 (v6.1.23) · 후보 심사 차트 3M·종목명+코드 · 후보·거부·예약매수의 빠진 이름은 조회 후 캐시 저장 · 이미 있거나 시도한 티커는 체크 클릭 시 재조회 없음 · pytest `import app`는 ScriptRunContext가 없어 라이브 캐시·오늘 세션을 쓰지 않음 · 후보 가격은 `_cached_portfolio_prices_krw` 배치 · Skip 뒤 차순위는 심사 패널·지시서에 같이 오름 · 패널에 없는 가격만 추가 로드 · 차트 결측은 캡션 · Skip 후보는 「거부됨」으로 유지 · 확정 뒤 후보 패널은 접힌 expander·Skip 잠금 · 확정 취소 버튼 · 지시서 체크는 `on_change`로 저장 후 1회 렌더 · 배치/연속성은 「배치 · 연속성」 · P1-1 MED3 당일 종가 · P1-4 `prior_snapshot=None` · 정합 요약은 외화자동RP 금액이 양수일 때만 표시 · 미체결 매수 슬롯·강제순환 건너뜀 문구는 해당할 때만 표시 · 매도 지시와 예약매수가 겹치거나 시장가 지시의 가격유형·수량이 틀린 예약이 있으면 지시서 맨 위에 0632/9453 예약 취소 체크 줄 · 순수 현금이 부족하고 자동 RP가 있으면 그다음 RP 매도 체크 줄 · 같은 날 유효 확정 뒤 재정합은 마지막 확정의 `portfolio_state_pre.json`을 prior로 쓰고, 수량 감소 트레일 체결은 확정 지시서·감시주문 소멸 근거가 있을 때만 반영 · v6.1.21 미체결·취소된 트레일 매도는 수량이 줄지 않으면 잠금을 풀고 빠진 감시를 다시 등록 · 확정 때 `pre_auto_rp_cash_krw` 저장 · 정합 요약과 지시서 상단에는 취소 필요 건수 경고를 두지 않음 · 옛 메모리 계획에 필드가 없으면 세션 계획의 `cancel_buy_reservations`를 읽음 · F5 뒤 `preserve_committed_plan`이면 세션 `execution_plan`을 재계산 계획으로 덮지 않음 · 저장된 `verify_result`가 있으면 마지막 이행 검증 표를 다시 표시 · 체크박스 키 `chk_{plan_seq}_{item_id}` · Skip은 빠진 항목만 체크 해제 · 정합/F5/Skip/확정/확정취소에 `market_asof`·`open_reservations` · `reconcile_state` 세 호출부에 `_decision_market_asof`와 `defer_hwm_raise=True` · Skip asof 전진 해제 · 예약 만료는 `_reservation_market_asof`(배치 meta와 완료 세션의 늦은 날, 달력 오늘 폴백 없음) | `test_app_v6_smoke` / `test_checklist_labels_ko` / `test_commit_cancel` / `test_liquidation_days_asof` / `test_force_circulation_guard` / `test_ticker_names` / `test_candidate_name_fill` |
| `scripts/repair_liquidation_days.py` | OUT 분할 경과일 추정·보정 (기본 dry-run; `--apply`는 `.bak` 후 기록; 운영 미import) | `test_repair_liquidation_days` |
| `tests/contract/test_live_btm_parity.py` | v6.0.11 라이브 패리티 + v6.1.0 T2 계약 + v6.1.1 raw Close MED3/EMA | (pytest 포함) |
| `ui/hts_upload_gate.py` | 0621/0655 디스크 유무 · 복원 후 재업로드 vs 저장본 재실행 안내 | `test_hts_upload_gate` |
| `adapters/ops_continuity.py` · `scripts/pack_ops_continuity.py` | 운용 연속성 pack/unpack (ledger·sessions·ops_performance·ops-mutated CSV·같은 날 재정합용 `audit/inputs`·`audit/traces`; **uploads/cache 제외**) · ZIP에 audit가 있으면 복원 시 대상 audit를 스냅샷으로 맞춤 · audit 없는 옛 ZIP도 복원 · 「배치 · 연속성」 탭 스냅샷/복원 | `test_pack_ops_continuity` (manifest 계약 · pack→unpack 라운드트립 · leftover audit 정렬 · 옛 ZIP) |
| `run_daily_batch.py` | US+KR 배치 · 공백 백필(유효봉만) · LinAlg 격리 · state 스냅샷/레짐 · 결정 `MED3`/`EMA20`/`EMA50`은 OHLC raw Close (FMS는 Adj Close) · v6.1.23 스냅샷 `Bar_Date`는 실제 완료 봉 날짜 | `test_daily_batch_offline` / `test_score_panel_resilient` / `test_snapshot_native_currency` |
| `tests/contract/test_no_network_in_strategy.py` | `strategy/` 네트워크/UI import 금지 | (pytest 포함) |
| `docs/OPERATOR_MANUAL.md` | 기계적 일일 운용 절차서(한글) | (문서 SSOT · 운영) |

**calibration/ 폐기 (Phase 3-1):** 패키지·루트 `fms_recalib_*`·관련 단위 테스트 삭제. production FMS는 `core/fms*`만.  
**Phase 3-3~3-4:** 레거시 Radar UI 제거 · FMS/정책 SSOT·KR/HK CSV 무수정 · v6.0.0 정식.

**Ops continuity (pack/unpack):** 새 기능이 로컬 운용 상태(원장·세션·관심종목·유니버스 덮어쓰기 등)를
만들면 `adapters/ops_continuity.py` 의 `CONTINUITY_MANIFEST` / `CONTINUITY_GLOBS` /
`CONTINUITY_AUDIT_DIRS` 에 상대 경로를 등록하고 `tests/unit/test_pack_ops_continuity.py` 에
포함·라운드트립 단언을 추가한다.
`state/uploads`·`cache` 는 절대 포함하지 않는다. 같은 날 재정합에 쓰는 `audit/inputs`·`audit/traces`는 ZIP에 넣고, 그 ZIP은 공개 GitHub에 올리지 않는다. 복원 후 HTS CSV는 다시 올린다.

**Ops-state field guidance (continuity vs audit):**
- **연속성(ZIP 포함) 대상:** 나중에 PC 이전·스냅샷 재현·외부 분석(Gemini 등)에 다시 필요하지만
  HTS 원본 업로드 슬롯이 아닌 요약·원장·같은 날 재정합 입력. 예: `state/portfolio_state.json`,
  `state/sessions/*.json`, `state/ops_performance/*.jsonl`(지시 확정·이행 검증의 lean 성과 기록),
  breadth/meta/snapshots, ops가 덮어쓰는 유니버스/관심종목 CSV, `audit/inputs/**`(확정 직전 원장·아카이브 8570/9380),
  `audit/traces/**`(확정 지시서).
- **ZIP 제외:** HTS 원본 CSV(`state/uploads`)와 가격 캐시(`cache`).
  새 필드가 “나중에 전략 점검에 필요”하면 `audit/`에만 두지 말고 `state/` lean 원장으로도 남긴다.
- 스키마를 늘릴 때: append-only JSONL 선호 · PII/원본 CSV 금지 ·
  `CONTINUITY_GLOBS`/`MANIFEST`/`CONTINUITY_AUDIT_DIRS` + `test_pack_ops_continuity` 동시 갱신.

### UI / 시장 데이터 캐시 (v5.0.3 / v5.0.14–5.0.15 / v5.1.1–5.1.2)

| 자산 | 역할 | 검증 방법 |
|------|------|-----------|
| `adapters/ui_data_bundle.py` (`fingerprint_price_panel` / `DetailViewAtom` / `reconcile_detail_selection`) | 세부보기 심볼↔시계열 원자 결합 · 세션 번들 지문 | `test_ui_panel_fingerprint.py` / `test_detail_view_atom.py` |
| `adapters/ui_data_bundle.py` (`momentum_table_column_order` / `symbols_for_detail_chart_scale`) | 모멘텀 테이블 컬럼 순서 · 세부보기 공유 y-range (v5.3.0: 적립/편출 액션 제거) | `test_ui_table_and_scale.py` |
| `core/universe_policy.py` / `core/krx_universe.py` | 레버리지·인버스 제외 정책 SSOT · KRX 스냅샷 정규화/유니버스 재생성 (순수) | `test_leveraged_inverse_policy.py` / `test_universe_loader_leveraged_inverse.py` / `tests/contract/test_universe_csv_no_leveraged_inverse.py` |
| `core/indicators.py` (`rolling_close_median`) | **MED3** SSOT (세부보기 차트 + 거래적합성 하방리스크) | `test_indicators` / `test_detail_chart_med3` |
| `adapters/ui_data_bundle.py` (`rolling_close_median` re-export) | app 세부보기 차트 orchestration | `test_detail_chart_med3` (core≡adapters) |
| `adapters/price_cache.py` (`needs_refresh` / `cache_covers_request` / `DiskPriceCache` / `CachingMarketDataAdapter`) | 배치·UI 공유 디스크 캐시 · **warm-only** probe · **period-sufficient HIT** | `test_price_cache_freshness.py` / `harness.smoke_multi_market_batch` / `harness.smoke_usa_first_batch` |

### FMS / 퀀트 스코어 (오프라인)

| 자산 | 역할 | 검증 방법 |
|------|------|-----------|
| `core/fms_features.py` (`PRODUCTION_ALIVE_PULLBACK_PARAMS` / `score_alive_pullback_from_params` / `score_production_fms_features`) | **v5.1 production SSOT**: alive_pullback 절대 비선형 점수 (`disqualified_symbols` no-op) | `test_fms_alive_pullback_production.py` |
| `core/fms_features.py` (`score_legacy_sparse_fms_features` / `cash_like_strength`) | **v4.6–v4.7 archived** sparse+상대Z+현금 게이트 (`-999` 유지) | `test_fms_cash_like_gate.py` / `harness.compare_cash_like_gate` |
| `core/fms.py` (`compute_fms_snapshot` / `momentum_now_and_delta` / `score_fms_from_feature_frame`) | production orchestration · **`Tradeable`** · `Filter_Status` · ΔFMS | fixture; `analysis_utils` 셔임 |
| `universe_utils.save/load_scan_results` | 스캔 영속화 · `tradeable_only` · NaN fail-closed | `test_scan_results_tradeable_filter.py` |
| `core/fms.py` (`score_legacy_fms_from_feature_frame` / `FmsScoreParams`) | **pre-v4.6 archived formula** (회귀만) | `test_fms_recent_continuation` / `test_fms_horizon_map` |
| `core/indicators.py` | `ema` / **`rolling_close_median`(MED3)** / `returns_pct` / `r_squared_3m` / `last_vol_annualized` / `mask_non_positive_prices` / **`harmonize_calendar`(native as-of · native-span coverage)** / `align_bday_ffill` | `tests/unit/test_indicators.py` / `test_native_asof_calendar.py` |
| `core/tradeability.py` | True Range 치명적 변동성 · **MED3 하방리스크** 실격 | `tests/unit/test_tradeability.py` |
| `tests/fixtures/synthetic_*.csv` + `golden_fms_ranks.json` | 체크인 Mock 패널 (seed=42) | 골든 순위 · `not_tradeable` |
| `tests/fixtures/cash_like_paths_prices_krw.csv` | 현금성/채권/주식 경로 Mock | 레거시 게이트 + v5 저순위 계약 |
| `tests/unit/test_fms_scoring.py` | 골든 순위 / **Tradeable** / FMS↔OHLC 독립 / **reference 불변** / 결측 / yfinance 미호출 | `python -m pytest` |
| `tests/unit/test_fms_alive_pullback_production.py` | 동결 파라미터 · disqualified no-op · cash-like 저순위 | (pytest 포함) |
| `tests/unit/test_scan_results_tradeable_filter.py` | save/load `tradeable_only` · NaN fail-closed · 구 CSV 폴백 | (pytest 포함) |
| `tests/unit/test_fms_features.py` | 3M visible-window 피처 방향성·결측 안전 | (pytest 포함) |
| `tests/unit/test_fms_cash_like_gate.py` | **legacy** sparse+gate · relative-Z 회귀 | (pytest 포함) |
| `tests/unit/test_fms_recent_continuation.py` | **legacy** soft R² / r1_bad continuation (v4.5.1 회귀) | (pytest 포함) |
| `tests/unit/test_fms_horizon_map.py` | **legacy** 6M→4M 매핑 | (pytest 포함) |
| `tests/contract/test_no_network_in_core.py` | `core/` 네트워크 import 금지 | (pytest 포함) |
| `tests/contract/test_prefilter_not_stricter_than_local.py` | Finviz Perf 사전필터 ≤ 로컬 (배칭용 early cut) | (pytest 포함) |
| `harness/run_fms_snapshot.py` | 동일 fixture 수동 CLI | `python -m harness.run_fms_snapshot` |
| `harness/compare_batch_ui_fms.py` | 배치 vs UI 캘린더 경로 dFMS (동일·연속 실행) | `python -m harness.compare_batch_ui_fms --offline` / `--live` |
| `tests/unit/test_batch_ui_fms_paths.py` | 경로 빌더 bit-identical · IPO leading NaN 유지 · **native as-of 보존** | (pytest 포함) |
| `tests/unit/test_native_asof_calendar.py` | 다국가 trailing ffill 금지 · 양방향/3시장 clip · FMS 불변 · **native-span IPO coverage** | (pytest 포함) |
| `harness/compare_cash_like_gate.py` | **legacy** 현금성 게이트 기여·영향 비교 | `python -m harness.compare_cash_like_gate` |
| `harness/diagnose_fms_outlier.py` | 단일 티커 FMS 극단치 원인 LIVE 점검 | `python -m harness.diagnose_fms_outlier SYMBOL` |
| `harness/check_relative_ranks.py` | (역사적) 관심종목 상대순위 LIVE 점검 — v5에서는 절대점수 확인용으로만 | `python -m harness.check_relative_ranks` |
| `scripts/fixtures/generate_synthetic_panel.py` | 합성 골든 fixture 재생성기 | 필요 시만 |
| `scripts/fixtures/generate_cash_like_panel.py` | 현금성/채권/주식 경로 fixture 재생성기 | 필요 시만 |
| `scripts/fixtures/prefilter_band_sample_fms.csv` | Finviz 사전필터 경계 밴드 실측 증거 (LIVE 산출) | 수동 참고 |
| `scripts/analyze_prefilter_impact.py` | Finviz 사전필터 tightness 실측 (LIVE; 운영 미import) | `python scripts/analyze_prefilter_impact.py` |

**v5.3.0 검증 요약 (2026-12-07 — UI 적립/편출 액션 기능 제거)**

1. 제거: `config.FMS_ACTION_*`, `adapters.ui_data_bundle`의 `MOMENTUM_ACTION_COL` · `FMS_ACTION_*` ·
   `classify_fms_action` · `build_fms_action_series` · `format_detail_view_caption`, app 모멘텀 테이블 `적립/편출` 컬럼,
   세부보기 캡션의 액션 표시 (캡션은 `종목코드 · 종목명`으로 복원).
2. 보존: 레버리지/인버스 정책·감사 하네스, KRX 스냅샷·국내 유니버스, FMS/Tradeable 분리,
   `symbols_for_detail_chart_scale`, `momentum_table_column_order` (액션 분기만 제거).
3. 테스트: `test_momentum_table_action.py` 삭제. 보존 대상 2건을 `tests/unit/test_ui_table_and_scale.py`로 이동
   (`test_detail_chart_scale_includes_not_tradeable_finite_fms`, `test_momentum_table_column_order_exact`).
   `test_detail_view_atom.py`에서 캡션 테스트 제거.
4. 수식·골든 순위·유니버스 데이터 불변 (`harness.run_fms_snapshot` 동일).
5. 데드코드 정리: `app.py`의 미사용 import `save_watchlist`(함수 자체는 `watchlist_utils` 내부 사용 유지),
   placeholder가 사라진 FMS 도움말 문자열의 `f` 접두사 제거. `ui_data_bundle` 잔여 공개 이름은 전부 app/tests에서 참조됨.
6. 푸시 전 검증 결과: 전체 pytest **364 passed / 1 skipped** · `harness.run_fms_snapshot` 순위 TREND_UP > MILD_UP > FLAT > CRASHY
   (CRASHY `Tradeable=False`) · `harness.report_universe_leveraged_inverse` 위반 0건 (US 683 / KR 933 / IRP 1090 / HK 108) ·
   `app.py`·`run_scan_batch.py` import 55개 이름 해석 OK, `tests`/`harness`/`scripts` 미로드 · `.bat` 진입점 루트 경로 유지 ·
   `config.py`는 `FMS_FORMULA`·`DEFAULT_FMS_THRESHOLD`만 (Mock/하네스 설정 없음).

**v5.2.2 검증 요약 (2026-12-06 — 적립 금액 라벨 50만/30만 + 순위 기반 명명)** *(v5.3.0에서 액션 기능 제거됨 — 역사 기록)*

1. 컷(7.5/4.5/0.75)·분류 우선순위 불변. 라벨만 30만/20만 → 50만/30만.
2. 상수명에서 금액 제거: `FMS_ACTION_CUT_{HIGH,MID,EXIT}` (config), `FMS_ACTION_LABEL_{HIGH,MID}` (config, 금액 단일 출처),
   `FMS_ACTION_{HIGH,MID}` (ui_data_bundle), `classify_fms_action(cut_high=, cut_mid=, cut_exit=)`.
   app.py 도움말은 config 값을 f-string으로 참조 (하드코딩 금액 없음).
3. 회귀: `test_momentum_table_action.py` (`test_action_amount_labels_come_from_config`, 경계·kwarg 오버라이드),
   `test_detail_view_atom.py` (캡션 라벨).

**v5.2.1 검증 요약 (2026-12-06 — 미국 L&I 큐레이션 보강)**

1. 백테스트 편입 이력(`BackTestMomentum/logs/snapshots/**/snapshot_*.json` `events.new_buys`, 미국 955티커)을
   yfinance `quoteType`/`longName`/`category`로 감사 → CHAU·CWEB·SJB 누락 확인·추가. 그 외 ETF는 전부 1배.
2. `screened_universe.csv`는 Symbol만 있어 이름 규칙이 걸리지 않음 → **큐레이션 누락 = 유니버스 편입**.
   BackTestMomentum 동기화 시 이 목록이 SSOT.
3. 회귀: `test_leveraged_inverse_policy.py` (`AUDIT_ADDED_TICKERS`, `LOOKALIKE_PLAIN_TICKERS` 오탐 방지).
   정책 시그니처·근거 계층 불변.
4. 감사 하네스 자산화: `harness/audit_backtest_buys_leveraged_inverse.py` (LIVE, 3 workers + 백오프,
   `--cache-json` 재사용; 검토 후보는 사람 확인 후에만 curated 추가) + 순수 헬퍼 오프라인 테스트
   `tests/unit/test_audit_backtest_buys.py` (Mock 스냅샷·Mock 조회).

**v5.2.0 검증 요약 (2026-12-06 — 레버리지/인버스 유니버스 전면 제외 + 편출 컷 0.75)**

1. 정책 SSOT `core/universe_policy.py` (순수, 네트워크·파일 I/O 없음). 근거 계층(먼저 일치 우선):
   KRX `추적배수`≠`일반` → HKEX L&I 코드대 → 미국 curated/스냅샷 티커(정확 일치, 과거 상장폐지 포함)
   → 한글 키워드 → 펀드 문맥 영문 규칙(`is_fund is not False`). 티커 배수 패턴·`PRO`/`INV`/`LEV` 부분문자열 금지.
2. 정책 데이터 I/O는 `universe_utils.load_krx_tracking_labels` / `load_us_leveraged_inverse_denylist`
   (파일 없으면 fail-open). 로더(`load_universe_file` FREE 단일, `load_korean_universe`)와 Finviz 갱신에 적용
   (v6: IRP 모드 제거; 당시 검증은 FREE/IRP 로더를 함께 테스트).
   관심종목 수동 추가는 미적용.
3. KRX [13104] CSV → `scripts/build_krx_etf_tracking_multiple.py` → `policy_data/krx_etf_tracking_multiple.csv`
   (컬럼 SSOT `core.krx_universe.TRACKING_LABEL_COL = "TrackingLabel"`) → `scripts/build_korean_etf_universes_from_krx.py`
   (당시 IRP 1090행 / KR 933행; **현재 스크립트는 `korean_universe.csv` ETF 부분만 재생성**, 주식 350행 보존 가드).
4. 검증 하네스:
   - `tests/unit/test_leveraged_inverse_policy.py` — 근거 계층별 차단·오탐 방지(`0112X0.KS`, Short-Term Bond,
     Leveraged Loan, HK Properties, `is_fund=False` 주식), KRX 정규화/재생성 순수 함수.
   - `tests/unit/test_universe_loader_leveraged_inverse.py` — tmp cwd에 Mock CSV·Mock 스냅샷 주입, FREE(/레거시 IRP)·KR 로더 제외·fail-open.
   - `tests/contract/test_universe_csv_no_leveraged_inverse.py` — 체크인 4개 CSV 위반 0건, 스냅샷 스키마, 행 수·앵커·재포함 ETF.
   - `harness/report_universe_leveraged_inverse.py` — 오프라인 제외 리포트 (`--demo` 엣지 케이스).
5. 편출 컷 `config.FMS_ACTION_CUT_EXIT` 1.5 → 0.75 (UI 라벨 전용). 경계: 0.75→적립중단, 0.749→편출,
   `(0.8, Tradeable=False)`→적립중단. `core/fms*` 수식·골든 순위 불변 (`harness.run_fms_snapshot` 동일).
6. 미국 Morningstar 스냅샷은 yfinance 0.2.65에 `ETFQuery` 부재(`FundQuery`는 뮤추얼펀드만)로 미생성.
7. work-plan: `docs/work-plans/2026-12-06-universe-lev-inv-exclusion-exit-cut.md`.

**v5.1.2 검증 요약 (2026-12-05 — 세부보기 공유 y-range)**

1. `symbols_for_detail_chart_scale`: **유한 FMS**만 포함; `Tradeable`으로 제외하지 않음.
2. 원인: v5.1.0이 옛 `FMS!=-999` 스케일 게이트를 `Tradeable==True`로 치환 → 적립중단
   (고FMS+실격) 종목 Rebased/Drawdown 상단 잘림.
3. 회귀: `test_detail_chart_scale_includes_not_tradeable_finite_fms`.
4. work-plan: `docs/work-plans/2026-12-05-detail-chart-scale-tradeable.md`.

**v5.1.1 검증 요약 (2026-12-05 — 모멘텀 테이블 적립/편출)**

1. 컷오프는 `config.FMS_ACTION_CUT_*`만; 라벨/컬럼명은 `ui_data_bundle` 상수.
2. 우선순위: 비유한 → `-`; `<exit` → 편출; not Tradeable → 적립중단; ≥HIGH/MID 컷 → HIGH/MID 라벨(v5.2.2: 50만/30만; v5.1.1 당시 30만/20만); else 적립중단.
3. Tradeable NaN fail-closed; 표시 FMS 반올림 **전** 원본으로 분류.
4. 컬럼 순서: `FMS` 직후 `적립/편출` (`momentum_table_column_order` in adapters).
5. `core/fms*` 불변. work-plan: `docs/work-plans/2026-12-05-momentum-table-action.md`.

**v5.1.0 검증 요약 (2026-12-05 — FMS / Tradeable 분리)**

1. production `score_production_fms_features`는 `disqualified_symbols` no-op; FMS에 `-999` 없음.
2. `_mom_snapshot`은 `Tradeable` (bool) + `Filter_Status`를 별도 컬럼으로 유지.
3. OHLC 유무와 무관하게 동일 패널의 FMS bit-identical (`test_fms_scoring`).
4. 합성 fixture: `TREND_UP > MILD_UP > FLAT > CRASHY`(순수 FMS) · CRASHY `not_tradeable`.
5. 스캔 save/load `tradeable_only=True`; CSV NaN→False fail-closed; 구 CSV 폴백.
6. `momentum_now_and_delta`의 d1/d5는 `ohlc_data=None` (순수 FMS만).
7. legacy sparse scorer의 `-999`는 아카이브 회귀용으로 유지.
8. work-plan: `docs/work-plans/2026-12-05-decouple-fms-tradeable.md`.

**v5.0.0 검증 요약 (alive_pullback 절대 비선형)**

1. 앱·배치 동일 `momentum_now_and_delta` / `score_production_fms_features` 경로.
2. reference panel 변경해도 FMS 불변 (절대 점수); API는 `reference_prices_krw`를 받지만 무시.
3. 정답셋 full inv 0.146 / Spearman 0.877 vs production-v4.7 benchmark 0.274 / 0.566.
4. 합성 fixture 골든 순위 `TREND_UP > MILD_UP > FLAT > CRASHY` 유지 (v5.1부터 `-999` 없음).
5. calibration `alive_pullback` family score ≡ `core.score_alive_pullback_from_params`.
6. 레거시 sparse+cash gate는 harness에서만 회귀; production 미사용.

**v5.0.15 검증 요약 (2026-11-16 — 거래적합성 하방리스크 MED3)**

1. `(low / SMA5_t) - 1` → `(low / MED3_t) - 1` (`rolling(3).median()`, shift 없음).
2. 임계·창 불변: −7% · ≥4일/20d · 치명적 변동성(TR) 불변.
3. **새 alive_pullback 공식 하네스는 추가하지 않음.** production SSOT는 그대로
   `score_production_fms_features`. MED3는 실격 게이트·차트만.
4. MED3 SSOT: `core.indicators.rolling_close_median` (adapters/analysis_utils re-export).
5. 디버그 필드 `sma5` → `med3`; 실격 문구 `MED3대비`.
6. **FMS/필터 회귀**: `test_fms_scoring` · `test_fms_alive_pullback_production` ·
   `test_tradeability` · `test_tradeability_debug_info`.
7. **MED3 단위**: `test_indicators` · `test_detail_chart_med3` (core≡adapters).
8. `app.py` / `run_scan_batch.py`는 `tests/` · `harness/` 미import.
9. work-plan: `docs/work-plans/2026-11-16-tradeability-med3-downside.md`.

**v5.0.14 검증 요약 (2026-11-16 — 세부보기 MED3 오버레이)**

1. 세부 보기 Rebased 차트: `5일 MA` → **MED3** = `rolling(3).median()` (표시명·호버·변수 `med3`).
2. 당시 헬퍼는 adapters; v5.0.15에서 `core.indicators.rolling_close_median`으로 SSOT 승격.
3. 당시 거래적합성은 SMA5 유지 → v5.0.15에서 MED3로 정렬.
4. 회귀: `test_detail_chart_med3` · `test_detail_view_atom`.
5. work-plan: `docs/work-plans/2026-11-16-detail-med3-overlay.md`.

**v5.0.13 검증 요약 (2026-10-19 — Finviz `fv-table` 스크리너)**

1. 총건수는 `.fv-table_toolbar-count` (`#1 / N Total`). `.count-text`가 필터 코드만일 때는 무시.
2. `#pageSelect`가 없으면 페이지 수 = `ceil(N / 20)`. 페이지 인자 `r`은 유지.
3. 행은 `.fv-table_row`. 티커는 `data-ticker` (로고 이니셜이 붙은 표시 텍스트를 쓰지 않음).
4. 컬럼명은 레거시 Overview와 동일 (`Ticker`, `Price`, `Change`, `Market Cap`, …).
   `screener_table` HTML은 `overview._parse_table` 경로를 유지.
5. **FMS·거래적합성 수식은 변경하지 않음.** production SSOT는 그대로
   `score_production_fms_features` / SMA5 하방리스크. 이번 검증은 스크리너 I/O만 잠근다.
   FMS 골든 순위·`-999`는 기존 `test_fms_scoring` · `test_fms_alive_pullback_production` ·
   `test_tradeability`가 담당한다 (이번 세션에서 새 FMS 하네스를 추가하지 않음).
6. 회귀: `test_finviz_screener_pagination` · `test_prefilter_not_stricter_than_local`.
   Mock 그리드 HTML은 `tests/unit/test_finviz_screener_pagination.py` 안에만 있다.
   `app.py` / `run_scan_batch.py`는 그 파일을 import하지 않는다.
7. 수동 LIVE 실측 `scripts/analyze_prefilter_impact.py`는 운영 미import.
   건수는 `parse_finviz_total_count`, `--sample` 행 수집은 `finviz_screener_view_resilient`.
8. work-plan: `docs/work-plans/2026-10-19-finviz-screener-grid.md`.

**v5.0.12 검증 요약 (2026-10-05 — 반복 하방리스크 SMA5)**

> **Superseded by v5.0.15 (MED3).** Historical contract only.

1. SMA20_prev(`shift(1)`) → **SMA5** (`rolling(5).mean()`, shift 없음 · 최신 가용 Close).
2. `(low / SMA5_t) - 1 < -7%` · 20일 창 · ≥4일 · 치명적 변동성(TR) 규칙 불변.
3. 경계: SMA5 대비 -6%×4일은 미실격; -10%×4일은 실격.
4. 회귀(당시): `test_tradeability` · `test_tradeability_debug_info` · `test_fms_scoring`.
5. work-plan: `docs/work-plans/2026-10-05-tradeability-sma5-downside.md`.

**v5.0.11 검증 요약 (2026-10-05 — 반복 하방리스크 SMA20)**

1. `(low / prev_close) - 1` → `(low / SMA20(close)_{t-1}) - 1` (raw Close SMA20, shift 1).
2. 임계 −7% · 20일 창 · ≥4일 · 치명적 변동성(TR) 규칙 불변.
3. 경계: 급상승 경로에서 prev_close만 -7% 이탈·SMA20은 미이탈 → 하방 실격 없음.
4. 회귀: `test_tradeability` · `test_tradeability_debug_info` · `test_fms_scoring`.
5. work-plan: `docs/work-plans/2026-10-05-tradeability-sma20-downside.md`.

**v5.0.10 검증 요약 (2026-09-22 — NAIVE_KELLY 전면 제거)**

1. `naive_kelly` / `NAIVE_KELLY_20D` / 정렬 옵션 / `test_naive_kelly` 삭제.
2. production FMS·모멘텀 테이블 기타 컬럼·FMS 기본 정렬 불변.
3. 회귀: `test_fms_scoring`(컬럼 부재) · 전체 pytest.

**v5.0.9 검증 요약 (2026-09-22 — 정렬 기본값 FMS 복원)**

1. 사이드바 정렬 기본 = `FMS(현재)` (옵션 순서: FMS → NAIVE_KELLY_20D → …).
2. `momentum_now_and_delta` 기본 인덱스 정렬 = FMS 내림차순.
3. 회귀: `test_fms_scoring` · `test_fms_cash_like_gate` · `test_naive_kelly`.

**v5.0.8 검증 요약 (2026-09-22 — 테이블/사이드바 UI + NAIVE_KELLY + dead ytd)**

1. 표 전용 `R_1W`/`R_YTD`/append `R_4M` 제거; production FMS(`alive_pullback`) 입력 불변.
2. `naive_kelly` → `NAIVE_KELLY_20D` (진단·기본 정렬; **FMS 입력 아님**).
3. 미사용 관심종목 재평가 UI·앱 전용 래퍼 제거; 배치 `calculate_fms_for_batch` 유지.
4. Dead `ytd_return` 삭제; 캐시 초기화 버튼을 도움말 위로 이동.
5. 회귀: `test_naive_kelly` · FMS 골든(값 기준) · 전체 pytest · app/batch import 스모크.
6. work-plan: `docs/work-plans/2026-09-22-momentum-table-naive-kelly-ui.md`.

**v5.0.7 검증 요약 (2026-09-22 — 모멘텀 테이블 + NAIVE_KELLY_20D)**

> v5.0.8에 사이드바 정리·`ytd_return` 제거가 합쳐짐. 핵심 계약은 위 §v5.0.8 참고.

**v5.0.6 검증 요약 (2026-08-13 — native-span coverage / IPO 오탈락)**

1. coverage 분모는 컬럼 `[first_valid, last_valid]` (상장 전 leading NaN 제외).
2. 2y 피어 + ~11m IPO 합성 패널에서 IPO 유지; 피어 FMS 불변.
3. all-NaN 컬럼은 계속 제외.
4. 회귀: `test_native_asof_calendar` · `test_batch_ui_fms_paths` · 전체 pytest.
5. work-plan: `docs/work-plans/2026-08-13-ipo-native-span-coverage.md`.

**v5.0.5 검증 요약 (2026-08-08 — 캐시 period 불일치)**

1. 요청 period가 캐시 period/바 수보다 길면 HIT 금지 → full 재다운로드.
2. 회귀: 1y 캐시 + 2y 요청 → `period_misses=1`, 결과 ≥360 bars.
3. UI: ITGR(배치 1y 캐시) 관심종목 추가 후 「데이터 부족」 경고 없음 · 보드/차트 표시.

**v5.0.4 검증 요약 (2026-08-08 — 캐시 probe 과호출 수정)**

1. Cold miss는 probe 없이 full download 1회.
2. Warm 심볼만 5d probe → HIT/MISS.
3. LIVE: USA+KOR+HKG smoke · USA-선행 중규모 배치에서 3시장 모두 점수 산출.
4. 로컬 운영형 FREE 풀 배치 + UI 신규탐색에서 USA 복구 확인.
5. 상세 work-plan: `docs/work-plans/2026-08-08-cache-probe-warm-only.md`.

**v5.0.3 검증 요약 (2026-08-08 — 세부보기 캐시 + last-bar probe)**

1. DetailViewAtom: symbol == series.name; 없는 심볼 대체 금지; 불일치 fail-closed.
2. 동일 패널 지문에서 UI 세션 번들이 FMS 재계산을 생략.
3. `needs_refresh`: 같은 날짜 HIT · 신규일 MISS · probe None이면 캐시 유지.
4. CachingMarketDataAdapter: 1회 miss 후 디스크 HIT (FixtureAdapter 카운트).
5. 회귀: 전체 pytest; 운영 `cache/` gitignore.

**v5.0.2 검증 요약 (2026-08-07 — 종목별 native as-of)**

1. `harmonize_calendar`는 컬럼별 `last_valid_index` 너머로 ffill하지 않음 (시장 라벨 무관).
2. KR선행·US선행·HK만 앞선 3시장 패널에서 trailing phantom → FMS 불변 계약.
3. `returns_pct` / vol / YTD도 컬럼별 last valid (패널 전역 `iloc[-1]` 재ffill 제거).
4. `app.py` 로컬 harmonize 복제 제거 → `core.indicators` SSOT.
5. 회귀: `test_native_asof_calendar` + 전체 pytest; snapshot 골든 순위 유지.

**v5.0.1 검증 요약 (2026-08-05 — 배치 게이트 + 경로 ΔFMS 하네스)**

1. 배치가 watchlist reference &lt;2 일 때 스캔을 중단하던 v4.7 상대-FMS 게이트를 제거.
   관심종목은 스캔 제외·거래적합성 걸러내기만; 점수에는 reference 미사용.
2. `compare_batch_ui_fms`: 동일 원본에서 UI vs 배치 패널 경로 dFMS —
   LIVE 혼합 24종 max|d|≈0.01–0.014, 순위상관 1.0 → **경로 강제 통일 불필요**.
3. 운영: v5 FMS 추가 잔차/재피팅·사전필터 변경은 pain 명시 전 보류 (`TODO.md` 비범위).
4. 회귀: `test_batch_ui_fms_paths` + 전체 pytest; app/`run_scan_batch` import 스모크.

**v4.7.0 검증 요약 (관심종목 상대 Z — 역사적)**

1. 앱: target=current watchlist, reference=current watchlist; 축별 ungated 기여 평균 0.
2. 배치: target=신규 후보, reference=현재 계좌모드 watchlist.
3. reference 변경 시 FMS 변경; reference 미지정 시 target self-reference.
4. 유효 reference 2개 미만 또는 표준편차 0인 축은 기여 0.
5. 80종 패널 양수 42 / 음수 38; Spearman 0.8917 → 0.8933.

**v4.6.1 검증 요약 (현금성 게이트, 당시 고정 Z 기준)**

1. 합성 현금성 경로 FMS ≈ 2.72 → ≈ −0.58; 주식/장기채/고수익 매끄러운 경로 점수 불변.
2. 승인 80종 캘리브레이션 패널: old/new bit-identical (Spearman/inversion 불변).
3. `cash_strength = low_return × ultra_low_vol × high_smooth`; 양의 품질 보너스만 축소.
4. 계약: `tests/unit/test_fms_cash_like_gate.py` + `harness/compare_cash_like_gate.py`.

### 배치 I/O · 유니버스 (네트워크 없이 단위 검증)

| 자산 | 역할 | 검증 방법 |
|------|------|-----------|
| `tests/unit/test_yf_rate_limit_retry.py` | yfinance `shared._ERRORS` 레이트리밋 감지·재시도 | mock `yf.download` |
| `tests/unit/test_finviz_ticker_normalize.py` | Finviz 티커 첫 글자 중복 보정 | 순수 함수 assert |
| `tests/unit/test_finviz_screener_pagination.py` | Finviz 페이지 재시도·partial fallback · **`fv-table` 총건수/티커** | mock Overview |
| `tests/unit/test_hk_classify.py` | `.HK → HKG` classify | (pytest 포함) |
| `tests/unit/test_hk_fx_conversion.py` | `HKDKRW = USDKRW / HKDUSD` | (pytest 포함) |
| `tests/unit/test_hk_universe_loader.py` | FREE HK 병합 (레거시 IRP 경로 제외 회귀) | (pytest 포함) |
| `tests/unit/test_market_data_port.py` | `MarketDataPort` 계약: fixture 배치 = 직접 스코어링 FMS 일치, 4-tuple FX, no-network | `FixtureAdapter` 주입 |
| `adapters/market_data.py` | `YFinanceAdapter`(운영) / `FixtureAdapter`(테스트) | `calculate_fms_for_batch(market_data=...)` |
| `scripts/build_hk_universe_from_indices.py` | HK 유니버스 LIVE 재생성 (HSI CSV + HSCEI/HSTECH PDF) | `python scripts/build_hk_universe_from_indices.py` |
| `tests/unit/test_universe_loader_leveraged_inverse.py` | 로더 레버리지/인버스 방어 필터 · 정책 데이터 fail-open (v5.2.0) | tmp cwd Mock CSV |
| `tests/contract/test_universe_csv_no_leveraged_inverse.py` | 체크인 유니버스 CSV 위반 0건 · KRX 스냅샷 스키마 | (pytest 포함) |
| `harness/report_universe_leveraged_inverse.py` | 유니버스 CSV 제외 리포트 (오프라인) | `python -m harness.report_universe_leveraged_inverse` |
| `harness/audit_backtest_buys_leveraged_inverse.py` | 백테스트 매수 이력 → 미국 L&I 큐레이션 누락 감사 (LIVE; 순수 헬퍼는 `test_audit_backtest_buys.py`) | `python -m harness.audit_backtest_buys_leveraged_inverse` |
| `scripts/build_krx_etf_tracking_multiple.py` / `scripts/build_korean_etf_universes_from_krx.py` | KRX [13104] CSV → 추적배수 스냅샷 / `korean_universe.csv` ETF 재생성 (IRP CSV 미생성; 운영 미import) | `--input <KRX_CSV>` |

검증 명령: `python -m pytest` 및 `python -m harness.run_fms_snapshot`.

### 운영 데이터 커밋 (필수)

아래 파일은 **최신 제품 상태 SSOT**이므로, 로컬에서 변경되었으면 **모든 커밋에 반드시 포함**한다. 코드 전용 커밋이라도 “무관 파일”로 제외하지 않는다.

- `watchlist_free.csv`
- `screened_universe.csv`  
운영 코드(`app.py`, `run_daily_batch.py`, `run_scan_batch.py`)는 fixture·테스트 경로를 import하지 않는다.  
(레거시) `watchlist_irp.csv` / `korean_etf_univers.csv`는 v6에서 제품 경로 제거. 연속성 pack은 옛 ZIP 호환용 optional 경로만 남길 수 있다.

### 2026-08-02 세션 — 원점 재피팅 절차 전환 (비선형 + MC)

1. **표준 변경**: 자연어 규칙 → 비중첩/고해상도 피처 → 비선형 수식 → 몬테카를로 경쟁.
2. **정답셋**: `cal_fms_20260730_190637` (147종, 3M, inconsistencies=5). 저수익·임의 종목 포함으로 편향 완화.
3. **피처**: `SEG_*` 비중첩 구간 + `PRIOR_SUPPORT_SIGN` (`core/fms_features.py`).
4. **기본 적합 경로 (당시)**: `fms_recalib_nonlinear_mc.py` — **v6에서 calibration/·루트 스크립트 폐기**.
5. **금지**: 자산군/티커 예외 규칙; 승인 전 production 변경.
6. **문서 (역사)**: `docs/FMS_RECALIBRATION_WORKFLOW.md` (v6에서 파일 삭제 · 참고만).

### 2026-07-30 세션 — 현금성 ETF 과대평가 게이트 (v4.6.1)

1. **원인**: v4.6.0 고정 정규화가 저수익·초저변동·고R² 현금성 경로에 무위험형 품질 보너스를 부여.
2. **수정**: `cash_like_strength`로 양의 품질 기여만 억제; `R_3M`·감점·`-999` 불변.
3. **영향**: 80종 캘리브레이션 점수 불변; IRP 스캔 기준 현금성 strength>0.9 약 30종 억제 대상.
4. **회귀**: `test_fms_cash_like_gate.py`; 골든 순위 유지.

### 2026-07-30 세션 — 현재 관심종목 상대 Z-score 복원 (v4.7.0)

1. **의도 복원**: FMS 0을 고정 development 기준이 아니라 현재 계좌 관심종목 기준선으로 정의.
2. **앱**: 관심종목 self-reference; **배치**: 신규 후보를 계좌 watchlist reference와 비교.
3. **안전 처리**: reference 유효값 <2 또는 std≈0이면 해당 축 기여 0; Z ±4 clip 유지.
4. **영향**: 관심종목 구성·계좌모드에 따라 동일 종목 FMS가 달라지는 것이 의도된 동작.
5. **회귀**: reference sensitivity/self fallback/centering/zero variance/batch parity.
6. **푸시 전 정리**: cash fixture 생성기 → `scripts/fixtures/`; `.gitkeep` 인코딩 복구;
   프로덕션 docstring·하네스 README·SSOT 문서 동기화; pytest/import 스모크.

### 2026-07-29 세션 — FMS 원점 재피팅 production 승격 (v4.6.0)

1. **정답셋**: JSON `saved_at` 기준 최신 완료 세션 하나만 사용한다. 과거 세션과 합치지 않는다.
2. **출발점**: production FMS는 benchmark일 뿐이며 후보 점수는 0에서 시작한다.
3. **후보군**: sparse linear / monotone GAM / 제한 상호작용; fold 내부 정규화·L1 선택.
4. **검증**: nested holdout(부분집합 rank를 1…n으로 재서열화), bootstrap, LOO, review label 전 변형.
5. **산출물**: 승인 전 `candidate_only_not_promoted`, 승인 후 `promoted_to_production` 상태를 기록한다.
6. **승격 당시**: 사용자 승인 후 10개 축 sparse-linear 수식과 고정 normalization을 반영했다.
   고정 normalization은 v4.7.0에서 관심종목 상대 Z로 대체되었고 가중치만 유지된다.
7. **상세 절차 (당시)**: `docs/FMS_RECALIBRATION_WORKFLOW.md` (v6에서 삭제 · production은 `core/fms*`만).

### 2026-07-29 세션 — production FMS 최근 우상향 튜닝 (v4.5.1)

1. **원인**: R² below 0.85 + R_1M>30% 시 `r1_bad`가 꾸준한 가속까지 이벤트 급등으로 감점.
2. **수정**: `_r1_conditional_series` — soft R² quality(0.80) + continuation 면제(R_10D and EMA slope > 0); `w_recent`/`w_ema_shape` 소폭 상향.
3. **회귀**: `test_fms_recent_continuation.py` (오프라인 synthetic stale vs recent); 골든 순위 불변.
4. **UI**: 사이드바 FMS 설명을 동일 게이트/면제/단기 축에 맞춤 (`config.FMS_FORMULA` 주석과 동기).
5. **운영/하네스 경계**: `app.py` / `run_scan_batch.py`는 tests·fixture 미import; Mock은 `tests/`·`harness/`만.

### 2026-07-20 세션에서 확정된 FMS 검증 요약

1. **순수 스코어 SSOT** = `core/fms_features.py` (피처·가중치·관심종목 상대 Z) + `core/fms.py` (reference orchestration · `-999` · ΔFMS).
2. **정규화** = 현재 계좌 watchlist median/mean/std + Z ±4 clip. `reference_prices_krw`가 실제 기준 패널이다.
3. **레거시 수식** = `score_legacy_fms_from_feature_frame` / `FmsScoreParams` (tune·회귀 전용; production 경로 아님).
4. **회귀**: 합성 패널 골든 순위 `TREND_UP > MILD_UP > FLAT > CRASHY(-999)`.
5. **사전필터**: Finviz `Quarter Up` / `Half Up` + 로컬 `Perf > 0` (구 Q+10/H+20 폐기).
6. **사전필터 ≤ 로컬 불변식**: Finviz Perf 축 exclusive floor ≤ 로컬 floor (`test_prefilter_not_stricter_than_local`). 사전필터는 배치 시간 절약용 early cut일 뿐, 로컬보다 엄격하면 안 됨.
7. **사전필터 실측 CSV** (`scripts/fixtures/prefilter_band_sample_fms.csv`): Q+10/H+20 시대 스냅샷 — 참고용.
8. **운영 데이터 커밋**: `watchlist_free.csv` / `screened_universe.csv` 변경 시 모든 커밋에 포함 (IRP CSV는 v6 제거).

### 2026-07-20 세션 — UI (v4.4.8)

- 세부보기 하단 Drawdown: 선택 기간·관심종목 전체 min/max로 y-range 고정 (상단 Rebased 100과 동일;
  유한 FMS 포함 · Tradeable과 무관 — v5.1.2).
- `관심종목 초기화` 버튼 제거 — 운영 실수 방지.

### 가격 / 배당 정책 (확정)

- **수익·FMS:** `auto_adjust=False` + **Adj Close** (배당 조정 총수익)
- **거래적합성 OHLC:** raw High/Low/Close (실제 거래 변동성)
- **결정 스냅샷 (v6.1.1):** `MED3`/`EMA20`/`EMA50`은 OHLC **raw Close**. FMS 패널은 Adj Close. 스냅샷 `Close`/`Low`는 raw.
- **P1-1:** MED3는 당일 완료 종가 포함(감시주문은 다음 세션용). 기존 초기 보유 종목은 원장 `entry_date`가 콕핏 초기화일이라 매수일 필터 없음. v6.1.15부터 신규 체결 종목은 `entry_market_asof` 이후 완료 종가만 `post_entry_closes`에 누적.
- **P1-5 (v6.1.16):** 트레일 발화 검사는 직전 HWM × 0.93. 당일 MED3로 HWM을 올리는 것은 검사 뒤. BTM `champion_engine`과 동일 순서.
- **P1-4:** 콕핏 정합 `prior_snapshot=None`. 연결 시 부분 매도를 트레일 체결로 오인할 수 있음. 야간 체결은 0621 정합.
- **비양수 Adj Close:** 스코어링 전 `mask_non_positive_prices`로 NaN 처리 (음수 히스토리→EMA/FMS 폭증 방지; v4.4.9)
- **홍콩 FX (v4.5.0):** `HKG` 종목은 `HKDKRW = USDKRW / HKDUSD`; 수익/FMS·거래적합성 경로는 미국/한국과 동일 정책
- UI 배당 분해 표시는 중기 선택 과제 (`TODO.md`)

### 2026-07-28 세션 — FREE 홍콩 유니버스 + Finviz 복원력 (v4.5.0)

1. **유니버스**: FREE = Finviz US + `korean_universe.csv` + `hongkong_universe.csv` (108종, HSI/HSCEI/HSTECH 합집합).
2. **classify**: `.HK` 접미사 → `HKG` (v6: FREE 단일; 당시 IRP 모드는 HK 미포함).
3. **FX 경로**: `download_fx()` / `MarketDataPort.get_fx()` → `(USDKRW, USDJPY, JPYKRW, HKDKRW)`.
4. **Finviz hang fix**: `finviz_screener_view_resilient()` — per-page timeout, 5× exponential backoff, `allow_partial` fallback.
5. **회귀 하네스**: `test_hk_*`, `test_finviz_screener_pagination`; 계약 — `update_universe_file` must call resilient helper.
6. **운영/하네스 경계**: `app.py` / `run_scan_batch.py`는 tests·fixture 미import; HK 재생성은 `scripts/` LIVE 전용.


## 1. 목적

KRW Momentum Radar(v6)는 FMS(모멘텀 스코어)·거래 적합성 필터·일일 배치·HTS 실행 콕핏을 다룬다.  
시장 API·UI에 의존하지 않고도 **알고리즘·의사결정 무결성**을 반복 검증할 수 있어야 한다.  
이를 위해 UI / I/O / 순수 로직(`core/`·`strategy/`)을 분리하고, Mock·fixture로 격리 테스트하는 **Harness Engineering**을 표준으로 한다.  
(`calibration/` 패키지는 Phase 3-1에서 폐기 — production FMS는 `core/fms*`만.)

---

## 2. 핵심 원칙

### 2.1 관심사 분리 (Decoupling)

| 계층 | 역할 | 허용 | 금지 |
|------|------|------|------|
| `core/` | FMS·지표·필터 등 순수 로직 | pandas/numpy/scipy | yfinance, finviz, requests, streamlit, 네트워크 |
| `strategy/` | 챔피언 규칙·HTS·state·의사결정·주문·감사 | pandas/numpy, 순수 DTO | 네트워크, streamlit, yfinance |
| `adapters/` | 시장 데이터·유니버스·파일 I/O·연속성 | API 클라이언트, CSV/픽클/ZIP | FMS 공식 복제 |
| `ui/` | 콕핏 차트·세션·HTS 게이트 | streamlit/plotly 보조 | FMS/전략 수식 복제 |
| `app.py` / `run_daily_batch.py` / `run_scan_batch.py` | orchestration만 | core + strategy + adapters + ui | 비즈니스 수식 인라인 복제 |
| `calibration/` | **폐기 (Phase 3-1)** | — | 신규 코드·의존 금지; 실험은 `scripts/`/`harness/`만 |
| `harness/` | 수동 시나리오 러너 | fixture 주입 | 라이브 API 기본 경로 |
| `tests/` | 자동 검증 | fixture + pytest | 네트워크 필수 단위 테스트 |

과도기에는 `analysis_utils.py` 등이 **re-export 셔임**으로 남을 수 있다.  
물리 이동은 파일 단위로 점진 진행한다 (big-bang 금지).  
**`app.py`, `run_daily_batch.py`, `run_scan_batch.py`는 루트에 유지**한다.

### 2.2 UI / 라이브 API 배제 (테스트 경로)

- 단위·회귀 테스트에서 **yfinance / Finviz / 실시간 HTTP를 호출하지 않는다.**
- 스코어링 진입점은 DataFrame 주입형이어야 한다:
  - `compute_fms_snapshot(prices_krw, reference_prices_krw=..., ohlc_data=..., symbols=...)`
  - `momentum_now_and_delta(...)` (위 스냅샷 + ΔFMS)
- `calculate_fms_for_batch`처럼 **다운로드+스코어가 결합된 함수**는 단위 테스트 타깃으로 쓰지 않는다.  
  다운로드와 스코어를 분리한 뒤 스코어만 하네스한다.

### 2.3 Mock 데이터 주입 (Stubs & Adapters)

- 시장 데이터는 **Port / Adapter**로만 주입한다.
  - 프로덕션: `YFinanceAdapter` (예정 / `adapters/`)
  - 테스트: CSV·픽클 `FixtureAdapter` (`tests/fixtures/`, `scripts/fixtures/`)
- 체크인 fixture는 **gitignore 스냅샷에만 의존하지 않는다.**  
  (`fms_calibration_snapshots/`는 로컬 자산일 수 있음)
- Z-score 재현: **production v5.0**은 절대 비선형 점수라 watchlist Z를 쓰지 않는다.
  레거시 sparse 하네스만 watchlist median/mean/std를 사용한다.
  앱은 target self-reference, 배치는 전달된 `reference_prices_krw`를 기준으로 한다.
  동일 fixture에서 target과 reference를 함께 고정해야 점수가 재현된다.

### 2.4 격리된 자동 테스트 하네스

- 위치: `tests/` (pytest), 수동 실험: `harness/`, 보조 스크립트: `scripts/`
- 필수 엣지 케이스 예시:
  - 극단 변동성 / True Range 실격 → `Tradeable=False` (FMS는 순수 점수 유지; v5.1.0)
  - 결측·전 구간 NaN 컬럼
  - 최근 IPO leading NaN vs 긴 피어 패널 → **native-span coverage**로 유지
    (유니온 달력 길이 분모 금지; v5.0.6)
  - OHLC 없음(필터 스킵 → 전원 Tradeable=True) vs OHLC 있음
  - production v4.7: reference 변경 시 점수 변동, 미지정 시 target self-reference
  - reference 유효값 부족/zero variance 축은 기여 0
- `core/` 네트워크 import 금지는 `tests/contract/`로 강제한다.
- **Finviz 사전필터 ≤ 로컬 후처리**: 사전필터는 배치 I/O를 줄이기 위한 early cut이다.
  동일 Perf 축에서 Finviz exclusive floor가 로컬보다 높으면(더 엄격하면) 안 된다.
  SSOT 상수·헬퍼: `universe_utils` (`FINVIZ_PERF_*_LABEL`, `LOCAL_PERF_*_GT`,
  `assert_prefilter_not_stricter_than_local`). 계약:
  `tests/contract/test_prefilter_not_stricter_than_local.py`.
- **TDD 순서:** (1) 순수 I/O 인터페이스 정의 → (2) fixture·테스트 작성 → (3) 구현 → (4) 엔트리포인트 연결

### 2.5 FMS 단일 소스 오브 트루스

- Production 공식의 유일한 구현: `core.fms.compute_fms_snapshot` / 내부 `_mom_snapshot`  
  (`analysis_utils`는 re-export 셔임; 지표는 `core/indicators.py`, 필터는 `core/tradeability.py`)
- Production baseline·legacy incremental tuning은 **동일 core API**만 사용한다.
- **원점 scratch 후보**(역사적): 공유 순수 피처 위에서 비선형 family + MC로 0점 출발 적합.
  `calibration/`·루트 `fms_recalib_*`는 v6에서 삭제됨. 신규 실험은 `scripts/`/`harness/`에만 두고
  사용자 승인 전에는 `core/fms.py`에 반영하지 않는다.
- **production 공식 복제는 금지**한다. 발견 시 통합·삭제 대상으로 기록한다 (`TODO.md`).

---

## 3. FMS 산출 검증 룰

1. **입력은 항상 주입 가능해야 한다.** 라이브 다운로드는 adapter 레이어에서만.
2. **골든 테스트:** `tests/fixtures/golden_fms_ranks.json` 등 고정 기댓값과 순위·실격을 비교한다.
3. **공식 변경 시:**
   - 먼저 하네스에서 전/후 점수·순위·inversion 지표를 비교한다.
   - 의도된 변경이면 골든 fixture를 **명시적으로** 갱신하고 `CHANGELOG.md` / `TODO.md`에 사유를 남긴다.
   - “테스트만 맞추기” 위한 silent golden 변경 금지.
4. **필터(`Tradeable`)와 스코어를 혼동하지 않는다.** OHLC fixture 유무를 테스트 이름·문서에 명시한다.
   (v5.1.0 이전 골든의 `-999`는 역사적 계약; production은 더 이상 FMS를 덮어쓰지 않는다.)
5. **재현성:** RNG·시드·날짜 인덱스·컬럼 순서를 fixture에 고정한다.
6. **캘린더 coverage**는 컬럼 `[first_valid, last_valid]` 밀도다. 상장 전 leading
   NaN을 유니온 패널 길이에 나눠 「데이터 부족」으로 보지 않는다 (v5.0.6).

---

## 4. 백테스트 / 리캘리브레이션 검증 룰

1. production benchmark·스코어는 **`core/fms*` API만** 사용한다 (`calibration/`·루트 `fms_recalib_*` 폐기).
2. 재보정 UI/워크플로 문서는 v6에서 **삭제**되었다. 역사적 절차(NL → 비중첩 피처 → 비선형 → MC)는
   CHANGELOG·work-plans·본 문서 §0 세션 메모를 참고한다.
3. 튜닝/실험 결과가 라이브 FMS와 어긋나면 **복제 공식을 폐기**하고 production 경로에 맞춘다.
4. 오프라인 실험 스크립트는 `scripts/` 또는 `harness/`에만 두고,
   프로덕션 엔트리포인트(`app.py`, `run_daily_batch.py`)에 실험 코드를 남기지 않는다.
5. 사람 랭킹과 알고리즘 점수를 비교할 때도 **동일 입력 패널**을 사용한다 (레거시 Z는 archived 계약만).
6. 새 후보를 실험할 때도 **최종 저장 시각이 가장 최신인 완료 세션 하나만** 쓰고, 승인 전 core에 섞지 않는다.
7. 자산군 예외 규칙은 금지한다. BackTestMomentum 동기화는
   `../BackTestMomentum/scripts/check_momentum_sync.py --momentum . --strict-fms` (IN SYNC).

---

## 5. 세션 운영 프로토콜

새 Cursor 세션을 열면 에이전트는 다음을 수행한다:

1. **본 문서(`HARNESS_RULES.md`) 숙지**
2. **컨텍스트 동기화:** 소스코드 → `.cursorrules` → `docs/*.md` 우선순위로 진실 파악
3. **하네스 자산 파악:** `tests/`, `harness/`, `scripts/`, fixtures 현황과 보호/취약 영역 식별
4. **히스토리:** `CHANGELOG.md`, `TODO.md`, `docs/work-plans/`로 직전 완료점·다음 과제 확인
5. **시간 동기화:** 시스템 날짜·시각(KST) 확인 후 문서·로그·백업에 사용
6. **브리핑:** “준비됐습니다” 대신 아래 3항목을 짧게 보고
   - 주요 하네스/테스트 자산 현황
   - 직전 완료 지점과 현재 병목
   - 오늘의 첫 액션 플랜 (코드 전에 어떤 검증부터 실행할지)

---

## 6. 디렉터리 역할 요약

```
HARNESS_RULES.md     # 본 원칙 (세션 시작 1순위)
TODO.md              # 진행 체크리스트
docs/                # 설계·워크플로·배포·운용 매뉴얼·작업 일지
tests/               # pytest 자동 하네스 + fixtures
harness/             # 수동 CLI 시나리오 러너
scripts/             # 일회성/보조 스크립트·fixture 생성기
core/                # 순수 FMS·지표·정책
strategy/            # 실행 규칙·HTS·의사결정·주문·감사
adapters/            # 외부 I/O · 연속성 pack
ui/                  # 콕핏 Streamlit 보조
# calibration/       # 폐기 (Phase 3-1) — 재도입 금지
```

상세 작업 상태는 [`TODO.md`](TODO.md), 문서 인덱스는 [`docs/README.md`](docs/README.md)를 본다.
