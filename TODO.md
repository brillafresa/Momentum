# TODO — Harness Engineering & Refactor Roadmap

> 세션 시작 시 `HARNESS_RULES.md` 다음으로 본 파일을 읽어 **직전 완료점 / 다음 액션**을 파악한다.  
> 최종 갱신: **2027-01-02** (KST) · 제품 버전 **v6.1.23**

상태 범례: `[x]` 완료 · `[ ]` 미착수 · `[~]` 진행 중

---

## 완료됨

### 2027-01-02 — v6.1.23 휴장일 트레일 재발화 방지

- [x] 스냅샷 `Bar_Date` · 휴장 AsOf 전진만으로는 이미 평가한 완료 봉을 다시 발화하지 않음 · 새 봉 스톱 이탈은 발화 유지
- [x] pytest 720 passed / 1 skipped · `check_momentum_sync --strict-fms` IN SYNC · `harness.run_fms_snapshot` 순위 TREND_UP > MILD_UP > FLAT > CRASHY
- [x] SemVer patch v6.1.23 · 라이브 원장/오늘 세션/이름 캐시 미기록 · 안랩 수정은 커밋하지 않음

### 2027-01-02 — v6.1.22 핸드오프 재현

- [x] 연속성 ZIP에 같은 날 재정합 입력(`audit/inputs`·`audit/traces`) 포함 · 복원 시 대상 audit를 스냅샷으로 맞춤 · HTS uploads 재업로드 유지
- [x] audit 없는 옛 ZIP 복원 유지 · leftover audit가 재정합 prior를 바꾸지 않음
- [x] pytest 718 passed / 1 skipped · `check_momentum_sync --strict-fms` IN SYNC · `harness.run_fms_snapshot` 순위 TREND_UP > MILD_UP > FLAT > CRASHY
- [x] SemVer patch v6.1.22 · 라이브 원장/오늘 세션/이름 캐시 미기록 · 커밋 `e9ecd41` 푸시·풀 완료

### 2027-01-01 — v6.1.21 미체결 트레일 잠금 해제

- [x] 놓친 트레일 매도가 수량을 줄이지 않았으면 체결로 잠그지 않음 · 감시가 없고 보유가 남으면 REGISTER · 실제 부분 체결은 T2 대기 유지 · v6.1.20 같은 날 체결 근거 유지
- [x] 안랩 `053800.KQ` 원장만 재무장 (`shares` 2 · HWM 383000 유지 · `trailing_sold`는 2026-12-16 부분 체결 잠금으로 유지)
- [x] pytest 714 passed / 1 skipped · `check_momentum_sync --strict-fms` IN SYNC · `harness.run_fms_snapshot` 순위 TREND_UP > MILD_UP > FLAT > CRASHY
- [x] SemVer patch v6.1.21 · 커밋·푸시 없음

### 2026-12-31 — v6.1.20 트레일 체결 근거 · 같은 날 재정합 출발점

- [x] 같은 날 수량 감소는 직전 확정 `EXIT_MISSED_TRAILING` 또는 8570/9380 감시주문 소멸일 때만 트레일 체결 · 예약 분할매도는 `trailing_sold`/`prev_hwm` 미변경
- [x] 재정합 prior는 세션 `committed`가 아니라 오늘 유효한 마지막 확정의 `portfolio_state_pre.json` · 취소 뒤에는 live 원장 · 재확정 뒤에는 마지막 pre
- [x] pytest 711 passed / 1 skipped · `check_momentum_sync --strict-fms` IN SYNC
- [x] SemVer patch v6.1.20 · 운용 CSV/원장 미수정 · 커밋·푸시 없음

### 2026-12-31 — v6.1.19 사전 세션 트레일 발화 · 같은 날 재정합 · 예약 상계

- [x] 당일 Low는 직전 세션 `trailing_armed`·HWM만 사용 · 발화 뒤에만 MED3 무장·T2 재무장·HWM 상승 · 기존 무장 MED3 결측에도 Low 발화 · 신규 미체결만 생략
- [x] 같은 날 확정 뒤 재정합은 `portfolio_state_pre.json`에서 재계산 · 0621 수량 감소면 트레일 체결 1회 · pre 없을 때만 `last_trail_asof` 스킵 · 구 원장 None · `row_asof` 결측이면 건너뛰지 않음
- [x] 시장가 지시의 보통가 예약·수량 불일치 예약은 상계하지 않고 취소 줄+재지시 · 빈 `price_type`은 취소 제외 · `cancel_sell_reservations` 하위 호환
- [x] pytest 700 passed / 1 skipped · `check_momentum_sync --strict-fms` IN SYNC
- [x] SemVer patch v6.1.19 · 운용 CSV/원장 미수정 · 커밋·푸시 없음

### 2026-12-31 — v6.1.18 외화 자동 RP 매도 · 매수 예수금 확보

- [x] `available_cash_krw`는 0655 D+2 + 자동 RP · 순수 현금은 그 차이 · 매수+미체결 매수 예약에 10% 버퍼 · 부족하고 RP가 있으면 `rp_sells`
- [x] 체크리스트 순서 예약매수 취소 → RP 매도 → 긴급매도 → 예약매도 → 예약매수 → 감시주문 · Skip 재계산 · 2차 검증 EXECUTED/QTY_MISMATCH/MISSING · `pre_auto_rp_cash_krw` 보존
- [x] pytest 678 passed / 1 skipped · `check_momentum_sync --strict-fms` IN SYNC
- [x] SemVer patch v6.1.18 · 운용 CSV/원장 미수정 · 커밋·푸시 없음

### 2026-12-31 — v6.1.17 예약 가격유형·수량 · 감시주문 조건 검증

- [x] 0632/9453 `가격유형`/`가격조건` 파싱 · 시장가 지시의 보통가·지정가 예약은 `MISMATCH` · 예약수량 합 불일치는 `QTY_MISMATCH` · 빈 `price_type` 하위 호환 · 지정가 지시는 시장가 강제 없음
- [x] 8570/9380 `주문유형`·`이상조건`·`트레일링스탑` 파싱 · 시장가 아님/조건 오설정은 `MISMATCH` · 기존 감시가·주수 검사 유지
- [x] pytest 666 passed / 1 skipped · `check_momentum_sync --strict-fms` IN SYNC
- [x] SemVer patch v6.1.17 · 운용 CSV/원장 미수정 · 커밋·푸시 없음

### 2026-12-31 — v6.1.16 사전 HWM 발화 검사 · Skip asof 해제

- [x] 당일 Low는 직전 HWM×0.93과 비교 · 정합 `defer_hwm_raise=True` · HWM은 발화 검사 뒤에만 상승
- [x] `trail_can_fire`는 T2 재무장 시에도 HWM을 먼저 올리지 않음
- [x] Skip 시 `rejected_market_asof` 기록 · 해당 시장 완료일 전진 시 그 시장 Skip만 해제 · 구 세션 하위 호환
- [x] pytest 654 passed / 1 skipped · `check_momentum_sync --strict-fms` IN SYNC
- [x] SemVer patch v6.1.16 · 운용 CSV/원장 미수정 · 커밋·푸시 없음

### 2026-12-29 — v6.1.15 당일 MED3 무장 · 매수 후 종가

- [x] 트레일링 무장을 매일 당일 MED3 ≥ 평단×1.10으로 재평가 · T2 돌파 대기는 `trailing_disarmed`로 분리
- [x] 신규 체결 종목은 `entry_market_asof` 이후 완료 종가만 `post_entry_closes`에 누적 · 기존 보유는 스냅샷 MED3 유지
- [x] 옛 JSON의 미체결 플레이스홀더는 빈 `post_entry_closes`로 전환 · 남은 미체결 플레이스홀더는 `entry_market_asof` 전진
- [x] `reconcile_state(market_asof=...)` · 콕핏 세 호출부 연결
- [x] pytest 646 passed / 1 skipped · `check_momentum_sync --strict-fms` IN SYNC
- [x] SemVer patch v6.1.15 · 운용 CSV/원장 미수정 · 커밋·푸시 없음

### 2026-12-29 — v6.1.14 장 마감 뒤 예약 만료

- [x] 0632/9453 실행 종료일이 시장 마감일 이하이면 open이 아님 · 다음 매도 상계·분할 경과일·2차 `RESERVED_OK` 오판 수정
- [x] `_reservation_market_asof`는 배치 meta와 완료 세션의 늦은 날 · 아침 빈 meta는 달력 오늘로 되돌리지 않음
- [x] pytest 621 passed / 1 skipped · `check_momentum_sync --strict-fms` IN SYNC
- [x] SemVer patch v6.1.14 · 운용 CSV/원장 미수정 · 커밋·푸시 없음

### 2026-12-26 — v6.1.13 예약매수 취소 이행 검증

- [x] 2차 업로드에서 예약매수 취소 줄 검증 · 0632/9453 미업로드는 MISSING · 취소OK / 미체결·체결은 MISMATCH
- [x] `CANCELLED_OK` 라벨·이행률·원장 `cancel_buy` · 새로고침 시 확정 `execution_plan` 유지
- [x] pytest 609 passed / 1 skipped · `check_momentum_sync --strict-fms` IN SYNC
- [x] SemVer patch v6.1.13 · 운용 CSV/원장 미수정 · 커밋·푸시 없음

### 2026-12-26 — v6.1.12 예약매수 취소 경고 제거

- [x] 정합 요약과 지시서 상단의 `예약매수 취소 필요 N건` 경고 제거 · 취소 체크 줄과 체크 추적은 유지
- [x] pytest 595 passed / 1 skipped · `check_momentum_sync --strict-fms` IN SYNC
- [x] SemVer patch v6.1.12 · 운용 CSV/원장 미수정 · 커밋·푸시 없음

### 2026-12-26 — v6.1.11 예약매수 취소 지시 줄

- [x] 충돌 예약매수를 지시서 체크리스트 줄로 표시 · 0632/9453 · 종목·이름·수량 · 전량 매도 지시와 겹쳐도 표시
- [x] 체크는 다른 지시 줄과 같이 유지 · 새 정합에서 해제 · 옛 계획 객체는 세션 `cancel_buy_reservations`로 보완
- [x] pytest 595 passed / 1 skipped · `check_momentum_sync --strict-fms` IN SYNC
- [x] SemVer patch v6.1.11 · 운용 CSV/원장 미수정 · 커밋·푸시 없음

### 2026-12-26 — v6.1.10 매도 지시 vs 예약매수 충돌 경고

- [x] 보유 종목의 살아 있는 0632/9453 매수 예약과 SELL이 겹치면 예약매수 선취소 경고 · 매도 결정은 유지
- [x] 취소·체결·과거 실행일 매수 예약은 비충돌 · 같은 방향 매도 상계 유지 · 옛 세션 JSON 호환
- [x] pytest 589 passed / 1 skipped · `check_momentum_sync --strict-fms` IN SYNC
- [x] SemVer patch v6.1.10 · 운용 CSV/원장 미수정 · 커밋·푸시 없음

### 2026-12-26 — v6.1.9 Skip 차순위 후보 · 차트 공백

- [x] 심사 목록은 NEW_ENTRY/READMIT reason · `new_buys` · `scheduled_buys` 병합 · Skip 티커 제외 · Skip 뒤 preview/session 동기화
- [x] Skip 승격 티커 가격만 추가 로드 · 차트 결측 캡션 · 후보 없으면 후순위 없음 캡션
- [x] `test_candidate_skip_panel` TOP/NXT/TRD · `test_app_v6_smoke` v6.1.9
- [x] pytest 579 passed / 1 skipped · `check_momentum_sync --strict-fms` IN SYNC
- [x] SemVer patch v6.1.9 · 운용 CSV/원장 미수정 · 커밋·푸시 없음

### 2026-12-25 — v6.1.8 미체결 매수 슬롯 · 강제순환 가드

- [x] 미체결 매수 예약이 IN 슬롯을 차지 · 재선택 금지 · `shares=0` placeholder
- [x] 같은 as-of / 정체 시장 as-of면 Step 4 생략 · 같은 날 강제청산 종목 READMIT 차단 · 확정 취소 시 pre meta 복원
- [x] `test_force_circulation_guard` · 정합 요약은 해당할 때만 슬롯·건너뜀 문구
- [x] pytest 576 passed / 1 skipped · `check_momentum_sync --strict-fms` IN SYNC
- [x] SemVer patch v6.1.8 · 운용 CSV/원장 미수정 · 커밋·푸시 없음

### 2026-12-25 — v6.1.7 신규 후보 종목명

- [x] 빠진 후보·거부·예약매수 이름만 조회 · `symbol_names_cache.json` merge·atomic 저장 · 실패 시 티커 fallback
- [x] 지시서 매수 줄 `TICKER(Name)` · 후보/거부/확정 expander 캡션 `**{cand}** · {raw_name}` · 체크 클릭 시 재조회 없음
- [x] 세션 마무리: 디버그 잔여 없음 · `test_candidate_name_fill` · pytest 566 passed / 1 skipped · `check_momentum_sync --strict-fms` IN SYNC
- [x] SemVer patch v6.1.7 · 운용 CSV/원장/오늘 세션 미수정 · 커밋·푸시 없음

### 2026-12-25 — v6.1.6 분할매도 경과일

- [x] `last_liq_asof` · 같은 시장 as-of/재확정/미체결 매도 예약은 경과일 미증가 · 같은 as-of 재호출은 19일 분할 유지
- [x] 콕핏 정합·F5·Skip·확정·확정취소에 `market_asof`와 `open_reservations` 전달
- [x] `scripts/repair_liquidation_days.py` 기본 dry-run · `--apply`는 백업 후 기록 · 라이브 원장 미적용
- [x] pytest 556 passed / 1 skipped · `check_momentum_sync --strict-fms` IN SYNC
- [x] SemVer patch v6.1.6 · 운용 CSV/원장 미수정 · 커밋·푸시 없음

### 2026-12-25 — v6.1.5 확정 취소 · Skip 후보 유지

- [x] 확정 뒤 `[확정 취소 (다시 검토)]` · pre 원장 복원 · audit 유지 · `commit_cancel` append · 검증/스냅샷 없음이면 잠금
- [x] Skip한 후보는 「종목명 · 거부됨」으로 유지 · 전부 Skip해도 패널 · Skip 해제 시 원래 후보·차순위 재계산 · v6.1.4 가격 캐시 유지
- [x] pytest 546 passed / 1 skipped · `check_momentum_sync --strict-fms` IN SYNC
- [x] SemVer patch v6.1.5 · 운용 CSV/원장 미수정 · 커밋·푸시 없음

### 2026-12-25 — v6.1.4 후보 차트 캐시 · 지시서 체크 1회 렌더

- [x] 후보 심사 차트는 `_cached_portfolio_prices_krw`로 한 번에 받고, Skip으로 집합이 줄어도 이미 받은 종목은 세션 패널에서 재사용
- [x] 지시서 체크박스는 `on_change`에서 `checked_ids` 저장 · 클릭당 전체 스크립트 1회 · `chk_{plan_seq}_{item_id}` · F5 유지 · 재정합 시 체크 해제
- [x] 확정 뒤 후보 심사는 접힌 expander · Skip 잠금 · `@st.fragment` 미도입 (`streamlit>=1.28.0`)
- [x] pytest 538 passed / 1 skipped · `check_momentum_sync --strict-fms` IN SYNC
- [x] SemVer patch v6.1.4 · 운용 CSV/원장 미수정 · 커밋·푸시 없음

### 2026-12-23 — v6.1.3 같은 날 재정합 체크리스트

- [x] 새 정합은 `plan_seq`를 올리고 `checked_ids`·`chk_*` 키를 비움 · 같은 종목·주수가 오후에 다시 나와도 아침 체크가 남지 않음
- [x] F5 복원·지시서 최종 확정 재렌더는 현재 라운드 체크 유지 · 옛 세션 JSON `plan_seq` 없으면 0
- [x] 후보 Skip은 계획에서 빠진 항목만 체크 해제 · 세대 전체 bump 없음
- [x] pytest 538 passed / 1 skipped · `check_momentum_sync --strict-fms` IN SYNC
- [x] SemVer patch v6.1.3 · 운용 CSV/원장 미수정 · 커밋·푸시 없음

### 2026-12-22 — v6.1.2 외화 자동 RP 가용현금

- [x] 0621 `자동매수형`/`USDRP*` 평가를 0655 D+2 현금에 가산 · 행 없음/0이면 0655-only
- [x] 일반 외화RP·채권·USD·2563 제외 유지 · 정합 요약은 금액 양수일 때만 표시
- [x] pytest 532 passed / 1 skipped · `check_momentum_sync --strict-fms` IN SYNC
- [x] SemVer patch v6.1.2 · 운용 CSV/원장 미수정 · 푸시 없음

### 2026-12-21 — 세션 마무리 (v6.0.10–v6.1.1)

- [x] `run_daily_batch.py` 미사용 `returns_pct` import 제거 (v6.0.11 native `R_1M` 이후 잔여)
- [x] pytest 528 passed / 1 skipped · sync IN SYNC · 잠금 파일 미수정
- [x] SemVer 미범프 · 로컬 정리 커밋 · **푸시 없음**
- [x] `screened_universe.csv`는 세션 이전 dirt로 미커밋 유지

### 2026-12-21 — v6.1.1 결정 스냅샷 raw Close (P1-2)

- [x] 배치 스냅샷 `MED3`/`EMA20`/`EMA50`을 OHLC raw Close로 계산 · FMS Adj Close 유지 · `Close`/`Low` raw
- [x] P1-1 MED3 당일 종가 포함 · `entry_date` 매수일 필터 없음 · P1-4 `prior_snapshot=None` 문서화(동작 불변)
- [x] Adj vs raw 갈림 회귀 · SemVer patch v6.1.1

### 2026-12-21 — v6.1.0 T2 트레일 재무장

- [x] `PositionState.prev_hwm` · 옛 JSON은 None · 확인 체결 시 발화 HWM 저장 후 MED3 리셋
- [x] 재무장: `MED3 > prev_hwm` 그리고 `MED3 >= 평단×1.10` · `trailing_sold` 유지로 추가매수 잠금
- [x] 감시주문은 `trailing_armed and shares > 0` · `prev_hwm` 없는 sold는 전량 청산까지 잠금
- [x] P1-1/P1-2/P1-3/P1-4 유지 · 연속성 ZIP 형식 불변 · 라이브 원장 미기록
- [x] T2 단위·패리티 계약 · SemVer minor v6.1.0

### 2026-12-20 — v6.0.12 9380 USD 감시가 파싱

- [x] `normalize_number`가 `USD 17.8500` 이하조건을 숫자로 읽음
- [x] 이행 검증 `AUTO_ORDER_OK` · 다음 정합에서 맞는 주문은 `MODIFY` 없음
- [x] 회귀 테스트 · SemVer patch v6.0.12

### 2026-12-20 — v6.0.11 VOO FX·OHLC 결측·R_1M·breadth·0621 원가

- [x] VOO 게이트는 KRW 패널 값을 쓰고 FX를 한 번만 반영
- [x] US OHLC 결측 시 `Close` NaN · 하드스톱·Group 1 통화 혼합 방지
- [x] `R_1M` native Close 21행 비율
- [x] 당일 breadth 점수 공백 시 `BRAKE_ZERO`
- [x] US 0621 FX 결측 시 USD 원가를 KRW로 저장하지 않음
- [x] `tests/contract/test_live_btm_parity.py` · SemVer patch v6.0.11

### 2026-12-20 — v6.0.10 미국 스냅샷 통화 정합

- [x] 배치 스냅샷 `MED3`/`EMA20`/`EMA50`을 native 통화로 계산 (`Close`/`Low`와 동일 단위)
- [x] FMS·Tradeable·`Close_KRW`/`FX_to_KRW` 유지 · `trailing_sold` 재무장 정책 유지
- [x] 단위 테스트 `test_snapshot_native_currency` · 오프라인 배치 US MED3 스케일
- [x] SemVer patch v6.0.10

### 2026-12-17 — v6.0.9 이행 검증 1차 잔고 · 후보 차트 3M·종목명

- [x] 2차 검증은 아침 1차 잔고·`pre_holdings` · 없으면 2차 잔고로 대체하지 않고 중단 (PR #11, main 머지)
- [x] 후보 차트 3개월 · 종목명+종목코드 (PR #12, 열린 상태 · 이번 wrap-up은 main+#12 합본)
- [x] `pre_holdings`는 `state/sessions/*.json` · `state/ops_performance/*.jsonl`에만 있고 연속성 ZIP에 이미 포함
- [x] SemVer patch v6.0.9 · 로컬 정리 커밋 · **푸시 없음** · PR #12 미머지

### 2026-12-15 — 문서 MD→코드 전수 정합 (v6.0.8+)

- [x] README: Radar/재보정/IRP 스테이르 → 4탭 콕핏·배치·continuity·ops_performance
- [x] OPERATOR_MANUAL: HTS 1차 6슬롯 · README_BATCH 일일 배치 재작성
- [x] docs 인덱스/CONTRIBUTING/DEPLOYMENT/scripts README · HARNESS/`.cursorrules` 잔존 링크 정리
- [x] SemVer 미범프 · 브랜치+PR (승인 전 미머지)

### 2026-12-15 — 세션 마무리 (docs: v6 레거시 정리)

- [x] `.cursorrules` / `HARNESS_RULES.md`: IRP·`calibration/`·3탭 잔존 문구 → v6.0.8 4탭·FREE·strategy/ui
- [x] SemVer 미범프 (문서만) · SSOT/게이트 확인 · **푸시 없음** (로컬 커밋만)

### 2026-12-15 — v6.0.8 세부 종목 selectbox 이중 초기화 경고

- [x] `detail_selectbox`에서 `index=` 제거 · session_state만 사용
- [x] `test_app_v6_smoke` · 승인 전 미머지 PR

### 2026-12-15 — v6.0.7 세부 종목 내비 Streamlit 상태 오류

- [x] ▲/▼/⏬ `on_click`으로 `detail_selectbox` 위젯 키 후수정 제거
- [x] `detail_nav_symbol` + `test_detail_view_atom` / `test_app_v6_smoke`
- [x] 승인 전 미머지 PR (wrap-up과 destructive conflict 회피 · main 기준 신규)

### 2026-12-15 — v6.0.6 세부 종목 컨트롤 정렬

- [x] `세부 종목` 제목 분리 · 셀렉트+▲▼⏬ 한 줄 (`label_visibility=collapsed`, `vertical_alignment=bottom`)
- [x] `test_app_v6_smoke` · 승인 전 미머지 PR

### 2026-12-15 — v6.0.5 포트폴리오 그래프 UX (보유 비교 · 세부)

- [x] 비교 차트 레전드 여백·표시명 (겹침 완화)
- [x] 세부 셀렉트 FMS 순위+종목명 · FMS 정렬 · 공유 y-range · DetailViewAtom 캐시
- [x] `@st.cache_data` 가격 패널 · 기본 기간 3M
- [x] pytest · 승인 전 미머지 PR

### 2026-12-15 — v6.0.4 HTS 슬롯 Kairos 오탐 수정

- [x] 원인: Kairos 0632의 `거래소` 컬럼을 9453 전용으로 오인 (종목코드 없는 실파일)
- [x] `hts_slot_validate` 거래소 셀·KR/US 헤더 분리 · 빈 9380 헤더 지문
- [x] fixture/테스트 · 승인 전 미머지 PR

### 2026-12-15 — v6.0.3 HTS 슬롯·예약·게이트 더블체크

- [x] `hts_slot_validate` 1·2차 업로드 fail-closed + 테스트
- [x] 예약 실행일 우선·과거일 open 제외 + 테스트
- [x] BRAKE_ZERO→NORMAL 매수 재개 (live gates) + 회귀 테스트

### 2026-12-15 — v6.0.2 운용 성과 원장

- [x] `strategy/ops_performance.py` append-only JSONL (commit/verify)
- [x] Continuity `state/ops_performance/*.jsonl` + 테스트/문서/HARNESS guidance

### 2026-12-15 — v6.0.1 복원 UX · 배치/연속성 탭

- [x] 연속성 ZIP uploads 제외(의도) 후 0621·0655 안내 분기 (`ui/hts_upload_gate.py`)
- [x] 상단 메트릭 유지 · 배치/스냅샷/복원 → 탭 **「배치 · 연속성」**
- [x] `test_hts_upload_gate` · `test_app_v6_smoke` · OPERATOR_MANUAL/DEPLOYMENT

### 2026-12-13 — Phase 3-4 리허설 · 매뉴얼 · v6.0.0

- [x] 실계좌 HTS 리허설(정합·확정·이행 검증) · 파서/배치/UI/검증기 핫픽스 + 회귀 테스트
- [x] `docs/OPERATOR_MANUAL.md` 기계적 일일 운용 매뉴얼
- [x] 리허설 임시 `portfolio_state` / `sessions` / `audit` 정리 · 브레드스·스냅샷 보존
- [x] pytest · `check_momentum_sync --strict-fms` · `main` 병합 · 태그 `v6.0.0`
- [x] work-plan: `docs/work-plans/2026-12-13-phase3-4-rehearsal-release.md` · 실전 전 리허설 state 최종 비움

### 2026-12-13 — Phase 3-3 3탭 콕핏 + Layer 3–4 감사

- [x] `app.py` 3탭 미니멀 콕핏 (레거시 Radar UI 제거)
- [x] `ui/charts.py` · `ui/session_store.py`
- [x] `strategy/audit_report.py` · `scripts/audit_live_vs_backtest.py`
- [x] 단위 테스트 + pytest · `check_momentum_sync --strict-fms` IN SYNC

### 2026-12-13 — Phase 3-2 HTS · State · Decision · Orders · Audit

- [x] `strategy/models.py` + `tests/fixtures/hts/` 합성 6 CSV · name_map
- [x] `hts_parser` / `state_reconciler` / `decision_engine` / `order_planner` / `verifier` / `audit_logger`
- [x] 단위 테스트 5종 + strategy 계약(네트워크 금지) · FMS/정책 CSV 무수정
- [x] pytest · `check_momentum_sync --strict-fms` IN SYNC

### 2026-12-13 — Phase 3-1 실행 콕핏 기반 (v6.0.0-dev)

- [x] 태그 `v5.3.0-legacy-archive` · 브랜치 `feat/v6-execution-cockpit` · `.gitignore` `state/`/`audit/`
- [x] `strategy/{rules,completed_bars,regime}.py` + 계약/단위 테스트 (BTM v2.0.0 경계)
- [x] calibration/IRP 제거 · app 최소 정리 · 유니버스/워치리스트 FREE 단일
- [x] `run_daily_batch.py`: 공백 백필(유효 거래일만) · 스냅샷/레짐 · bat/wrapper
- [x] pytest · `check_momentum_sync --strict-fms` IN SYNC · core FMS/정책 CSV 무수정

### 2026-12-07 — UI 적립/편출 액션 기능 제거 (v5.3.0)

- [x] 모멘텀 테이블 `적립/편출` 컬럼 · `config.FMS_ACTION_*` · `classify_fms_action` / `build_fms_action_series` 제거
- [x] 세부보기 캡션 `종목코드 · 종목명`으로 복원 (`format_detail_view_caption` 제거)
- [x] 보존: 세부보기 공유 y-range(`symbols_for_detail_chart_scale`) · 컬럼 순서(`momentum_table_column_order`) → `tests/unit/test_ui_table_and_scale.py`
- [x] 보존: 레버리지/인버스 정책·감사 하네스·KRX 스냅샷·유니버스 (변경 없음)
- [x] pytest: `test_momentum_table_action.py` 삭제 · `test_detail_view_atom.py` 캡션 테스트 제거

### 2026-12-06 — 적립 금액 라벨 50만/30만 + 순위 기반 상수명 (v5.2.2)

- [x] 라벨 30만/20만 → 50만/30만 (컷 7.5/4.5/0.75 불변)
- [x] 상수 `FMS_ACTION_CUT_{HIGH,MID,EXIT}` · `FMS_ACTION_LABEL_{HIGH,MID}` (금액은 config 라벨 한 곳)
- [x] pytest: `test_momentum_table_action` / `test_detail_view_atom`

### 2026-12-06 — 미국 L&I 큐레이션 누락 보완 (v5.2.1)

- [x] BackTestMomentum 편입 미국 티커 955개 감사 → CHAU, CWEB, SJB 추가 (추가 누락 없음)
- [x] pytest: 큐레이션 파라미터 + 일반 주식 유사 티커 오탐 방지 확장
- [x] 감사 스크립트 하네스화: `harness/audit_backtest_buys_leveraged_inverse.py` + `tests/unit/test_audit_backtest_buys.py`
- [ ] (주기) 백테스트 편입 이력 재감사: `python -m harness.audit_backtest_buys_leveraged_inverse` (기본 3 workers + 백오프)

### 2026-12-06 — 레버리지/인버스 전면 제외 + 편출 컷 0.75 (v5.2.0)

- [x] `core/universe_policy.py` 근거 계층 정책 + `universe_utils` re-export·로더 방어 필터
- [x] KRX 스냅샷 `policy_data/krx_etf_tracking_multiple.csv` + 재생성 스크립트 (IRP 1090 / KR 933행)
- [x] 과거 상장폐지 L&I 티커(TVIX, XIV, UGAZ, DGAZ, JDST, GASL, GASX …) curated 포함
- [x] `FMS_ACTION_CUT_EXIT` 1.5 → 0.75 + 경계 테스트
- [x] pytest: policy / loader / CSV contract / exit-cut
- [ ] (주기) KRX [13104] CSV 재다운로드 → 스냅샷·유니버스 재생성 (`docs` 참고: scripts/build_*_krx*.py)
- [ ] (선택) 미국 Morningstar L&I 스냅샷 `policy_data/us_leveraged_inverse_etfs.csv` (yfinance ETFQuery 지원 버전 필요)
- [ ] 배치 재실행 권장: `scan_results/latest_*`에 구 인버스 종목이 남아 있을 수 있음

### 2026-12-05 — 세부보기 캡션에 FMS·적립/편출 (v5.1.3)

- [x] `format_detail_view_caption` + app caption
- [x] pytest: `test_format_detail_view_caption_includes_fms_and_action`

### 2026-12-05 — 세부보기 스케일 Tradeable 제외 버그 (v5.1.2)

- [x] `symbols_for_detail_chart_scale`: 유한 FMS면 Tradeable 무관 포함
- [x] pytest: `test_detail_chart_scale_includes_not_tradeable_finite_fms`
- [x] work-plan: `docs/work-plans/2026-12-05-detail-chart-scale-tradeable.md`
- [x] 푸시 전 정리: 문서 SSOT · 프로덕션↔하네스 경계 · pytest/import 스모크

### 2026-12-05 — 모멘텀 테이블 적립/편출 컬럼 (v5.1.1)

- [x] `config.FMS_ACTION_CUT_*` + `classify_fms_action` / `build_fms_action_series`
- [x] `momentum_table_column_order` → `adapters/ui_data_bundle` (app Streamlit 분리)
- [x] 모멘텀 테이블: FMS 직후 `적립/편출`; 반올림 전 mom FMS로 계산
- [x] pytest: `test_momentum_table_action` · 전체 스위트
- [x] work-plan: `docs/work-plans/2026-12-05-momentum-table-action.md`
- [x] 푸시 전 정리: 프로덕션↔하네스 경계 · `docs/README_BATCH` Tradeable 동기화 ·
  import/`py_compile` 스모크 · 운영 `config` Mock 경로 없음

### 2026-12-05 — FMS / Tradeable 분리 (-999 폐기) (v5.1.0)

- [x] production FMS `-999` 덮어쓰기 제거 · `Tradeable` bool 컬럼 추가
- [x] 스캔 save/load `tradeable_only` · NaN fail-closed · 구 CSV 폴백
- [x] 배치 watchlist 실격 축소 제거 (전체 제외 집합 유지)
- [x] `momentum_now_and_delta` d1/d5 `ohlc_data=None`
- [x] pytest: scoring · alive_pullback · scan filter · batch_ui paths · 전체 스위트
- [x] 문서/버전 SSOT: CHANGELOG · HARNESS_RULES · TODO · .cursorrules · README · work-plan
- [x] work-plan: `docs/work-plans/2026-12-05-decouple-fms-tradeable.md`

### 2026-11-16 — 거래적합성 하방리스크 MED3 (v5.0.15)

- [x] `(low / MED3_t) - 1 < -7%` × ≥4일/20d → FMS=-999 (SMA5 대체)
- [x] MED3 SSOT → `core.indicators.rolling_close_median` (차트·필터 공유)
- [x] pytest: `test_tradeability` · `test_tradeability_debug_info` · `test_fms_scoring` · 전체 스위트
- [x] 경계: app/batch `tests`·`harness` 미import · config Mock 경로 없음 · TR/FMS 불변
- [x] 문서/버전 SSOT: CHANGELOG · HARNESS_RULES · TODO · .cursorrules · docs/
- [x] work-plan: `docs/work-plans/2026-11-16-tradeability-med3-downside.md`
- [x] 푸시 전: app/batch import·compile 스모크 · bat 엔트리 확인

### 2026-11-16 — 세부보기 MED3 오버레이 (v5.0.14)

- [x] 세부 보기 Rebased 차트: 5일 MA → MED3(3일 종가 중앙값); UI 전용
- [x] pytest: `test_detail_chart_med3` · tradeability/FMS 회귀 · 전체 스위트
- [x] 경계: app/batch `tests`·`harness` 미import · config에 Mock 경로 없음
- [x] 문서/버전 SSOT: CHANGELOG · HARNESS_RULES · TODO · .cursorrules · docs/
- [x] work-plan: `docs/work-plans/2026-11-16-detail-med3-overlay.md`
- [x] 푸시 전: app/batch import 스모크 · bat 엔트리 경로 확인

### 2026-10-19 — Finviz fv-table 스크리너 파서 (v5.0.13)

- [x] FREE 배치 유니버스 0건: toolbar 총건수 + `fv-table` 행 + `data-ticker`
- [x] pytest: `test_finviz_screener_pagination` · `test_prefilter_not_stricter_than_local`
- [x] work-plan: `docs/work-plans/2026-10-19-finviz-screener-grid.md`

### 2026-10-05 — 반복 하방리스크 SMA5 (v5.0.12)

- [x] `(low / SMA5(close)_t) - 1 < -7%` × ≥4일/20d → FMS=-999 (shift 없음 · 최신 가용)
- [x] pytest: `test_tradeability` · `test_tradeability_debug_info` · `test_fms_scoring`
- [x] work-plan: `docs/work-plans/2026-10-05-tradeability-sma5-downside.md`

### 2026-10-05 — 반복 하방리스크 SMA20 (v5.0.11)

- [x] `(low / SMA20(close)_{t-1}) - 1 < -7%` × ≥4일/20d → FMS=-999
- [x] pytest: `test_tradeability` · `test_tradeability_debug_info` · `test_fms_scoring`
- [x] work-plan: `docs/work-plans/2026-10-05-tradeability-sma20-downside.md`

### 2026-09-22 — NAIVE_KELLY 전면 제거 (v5.0.10)

- [x] `naive_kelly` / 표 컬럼 / 정렬 옵션 / `test_naive_kelly.py` 삭제 (FMS·기타 컬럼 불변)

### 2026-09-22 — 정렬 기본값 FMS 복원 (v5.0.9)

- [x] 사이드바 정렬: 기본 `FMS(현재)` · 옵션 2번째 `나이브 켈리(20D)`
- [x] `momentum_now_and_delta` 기본 정렬 FMS desc 복원

### 2026-09-22 — 사이드바 UI 정리 + 푸시 전 정리 (v5.0.8)

- [x] 미사용 관심종목 재평가 UI·앱 전용 래퍼/`get_button_states` 제거 (배치 `calculate_fms_for_batch` 유지)
- [x] 「데이터 캐시 초기화」를 도구·도움말 상단으로 이동
- [x] Dead `ytd_return` 제거 · 문서/SSOT/work-plan 동기화
- [x] pytest 전체 · app/batch import 스모크

### 2026-09-22 — 모멘텀 테이블 정리 + 나이브 켈리 (v5.0.7→5.0.8 흡수)

- [x] 표 전용 `R_1W`/`R_YTD`/append `R_4M` 제거 (`momentum_now_and_delta`)
- [x] `NAIVE_KELLY_20D` = mean/var(20d daily returns); 기본 정렬·컬럼 2번째
- [x] 컬럼 순서: FMS → 켈리 → FMS 영향도순 (`MOMENTUM_TABLE_FMS_FEATURE_ORDER`)
- [x] pytest: `test_naive_kelly` + FMS 골든 순위(값 기준) 회귀

### 2026-08-13 — 최근 IPO native-span coverage 오탈락 (v5.0.6)

- [x] 원인: `harmonize_calendar`가 유니온 2y 길이 대비 coverage → LBRX/VIA(~11m) 탈락
- [x] coverage 분모 = 컬럼 `[first_valid, last_valid]` (leading/trailing NaN 제외)
- [x] pytest: `test_native_asof_calendar` · `test_batch_ui_fms_paths` · 전체 스위트
- [x] work-plan: `docs/work-plans/2026-08-13-ipo-native-span-coverage.md`

### 2026-08-08 — 캐시 period 불일치로 UI 데이터 부족 (v5.0.5)

- [x] 원인: 배치 1y HIT가 UI 2y 요청을 무시 → coverage 탈락 (ITGR)
- [x] `cache_covers_request` + period_miss 재다운로드
- [x] pytest + UI(ITGR 가속보드/비교차트, 경고 없음)

### 2026-08-08 — 캐시 probe 과호출로 USA 신규탐색 누락 수정 (v5.0.4)

- [x] 원인: cold 심볼까지 5d probe → Yahoo 호출 폭증 → USA 선행 청크 실패
- [x] warm-only probe; cold는 full download만
- [x] LIVE: `harness.smoke_multi_market_batch` · `harness.smoke_usa_first_batch`
- [x] 로컬 운영형 FREE 풀 배치 + UI 신규탐색 USA 확인
- [x] work-plan: `docs/work-plans/2026-08-08-cache-probe-warm-only.md`

### 2026-08-08 — 세부보기 캐시 + 공유 디스크 last-bar probe (v5.0.3)

- [x] DetailViewAtom (심볼↔차트 원자 결합 · fail-closed)
- [x] UI 세션 번들 메모로 세부보기 전환 시 FMS 재계산 생략
- [x] selectbox 고정 key + reconcile (심볼 SSOT)
- [x] `CachingMarketDataAdapter` + `cache/market_data/` last-bar probe
- [x] 배치 write-through · UI 다운로드 위임
- [x] 하네스: fingerprint / atom / freshness pytest

### 2026-08-07 — 종목별 native as-of FMS (v5.0.2)

- [x] 다국가 trailing ffill phantom → SEG_* 창 밀림 (ITGR UI 10.24 vs 배치 5.15) 수정
- [x] `core.indicators.harmonize_calendar` 컬럼별 last_valid clip (시장 무관·양방향)
- [x] `returns_pct` / vol / YTD 컬럼별 as-of; app/analysis_utils 셔임 통일
- [x] 회귀: `test_native_asof_calendar` · batch_ui paths · 전체 pytest · snapshot

### 2026-08-05 — 배치↔UI FMS 경로 실측 + v5 ops 수용 (v5.0.1)

- [x] 배치 vs UI FMS 차이 원인: v5 절대점수(reference 무영향); 잔차는 I/O·시차
- [x] `harness/compare_batch_ui_fms.py` — 동일 시점 경로 ΔFMS 실측 (max|d|≈0.01, 순위상관 1.0)
- [x] 생산 패널 경로 통일 **하지 않음**; 사전필터 정책 **유지**
- [x] v5.0 FMS 운영 만족 → **잔차/재피팅 추가 라운드 보류** (다음 세션 기본 액션 아님)
- [x] 배치 `relative-FMS` abort/문구 제거 (`run_scan_batch.py` + `docs/README_BATCH.md`)
- [x] work-plan: `docs/work-plans/2026-08-05-batch-ui-fms-path-compare.md` /
  `2026-08-02-fms-nonlinear-mc-refit.md` ops follow-up 닫음
- [x] 푸시 전: pytest · offline path harness · app/batch import · 문서/버전 v5.0.1 동기화

### 2026-08-02 — v5.0.0 (alive_pullback 원점 재피팅 승격)

- [x] 정답셋 cal_fms_20260730_190637 → NL·비중첩 SEG_*·비선형 MC → `alive_pullback` 선정
- [x] `STALE_AFTER_RUN` 최근-약세 게이트 + residual features / alive_pullback family
- [x] production SSOT 승격 (`core/fms_features.py`); 레거시 sparse+cash는 harness 보존
- [x] residual plot 스키마 호환; pytest unit/contract; app/batch import 스모크
- [x] CHANGELOG / HARNESS_RULES / TODO / .cursorrules / docs 동기화

### 2026-07-30 — v4.7.0 (현재 관심종목 상대 Z-score 복원)

- [x] 10축 normalization을 고정 development 통계 → 현재 계좌 관심종목 median/mean/std로 변경
- [x] 앱 self-reference / 배치 account-watchlist reference 경로 연결
- [x] reference 변경·자기 centering·zero variance·batch parity 회귀
- [x] 현금성 게이트·`-999`·골든 순위 유지; 80종 상대점수 영향 검증
- [x] 푸시 전 정리: fixture 생성기 `scripts/fixtures/` 이관, 데드 docstring 정리,
  하네스/문서 SSOT 동기화, pytest·import 스모크

### 2026-07-30 — v4.6.1 (현금성 ETF FMS 과대평가 게이트)

- [x] 저수익∧초저변동∧고R² 현금성 강도 게이트 (양의 품질 보너스만 억제)
- [x] fixture·계약: `test_fms_cash_like_gate.py` / `cash_like_paths_prices_krw.csv`
- [x] 영향: 80종 bit-identical; 합성 현금성 ≈2.72→≈−0.58
- [x] `harness/compare_cash_like_gate.py`; config/UI/HARNESS/CHANGELOG 동기화

### 2026-07-29 — v4.6.0 (FMS 원점 재피팅 production 승격)

- [x] 최신 완료 세션 하나를 `saved_at` 기준으로 고정하고 manifest/hash 생성
- [x] 기존 FMS를 benchmark로만 두고 0점 출발 sparse/GAM/제한 상호작용 후보 피팅
- [x] nested holdout·bootstrap·LOO·review label 전 변형 검증
- [x] development 잔차 차트 검토 및 일반화 피처 추가 검토
- [x] `fms_recalib_scratch_candidate.json` 후보 보고 생성
- [x] 사용자 후보 검토·승인 (`promoted_to_production`)
- [x] 10개 축 sparse-linear 공식·고정 정규화·±4 clip을 production SSOT에 승격
- [x] 앱·배치·feature-frame parity, 거래적합성 `-999`, UI 도움말 동기화
- [x] 푸시 전 정리: dead code(`_PEER_W_*`, unused zscore helpers, app 중복 지표), harness 경계,
  승격 증거 tracked / legacy incremental JSON gitignore, docs SSOT, pytest/import 스모크

---

### 2026-07-29 — v4.5.1 (FMS 최근 우상향 가중 튜닝)

- [x] `r1_bad` 면제: R_10D>0 ∧ EMA20 slope>0 이면 이벤트 급등 감점 제외
- [x] R² quality soft gate (center 0.80 smoothstep); `_r1_conditional_series` SSOT
- [x] `w_recent` +25%, `w_ema_shape` +15%
- [x] 회귀: `test_fms_recent_continuation.py`; 골든 순위 유지
- [x] UI 좌측 [도구 및 도움말] FMS 수식 설명 동기화
- [x] 푸시 전 정리: 프로덕션↔하네스 경계·문서 SSOT·pytest/import 스모크

### 2026-07-28 — v4.5.0 (FREE 홍콩 유니버스 + Finviz 페이지네이션 복원력)

- [x] `hongkong_universe.csv` — HSI/HSCEI/HSTECH 합집합 108종 (수동 관리)
- [x] FREE 유니버스 병합: screened + korean + hongkong; IRP 불변
- [x] `.HK → HKG` classify; HKD→KRW FX (`HKDKRW = USDKRW / HKDUSD`)
- [x] `finviz_screener_view_resilient()` — 마지막 페이지 hang/fix; 계약 테스트
- [x] 회귀: `test_hk_*`, `test_finviz_screener_pagination`, `test_market_data_port` 4-tuple FX
- [x] 유지보수: `scripts/build_hk_universe_from_indices.py` (LIVE 재생성; 운영 미import)
- [x] 배치: `--skip-universe-update` (개발용 Finviz 갱신 생략)

### 2026-07-27 — v4.4.9 (음수 Adj Close FMS 폭증 수정)

- [x] `mask_non_positive_prices` + `_mom_snapshot` / public FMS API 진입점 적용
- [x] 회귀: `test_negative_adj_close_history_does_not_inflate_fms` (381560.KS류)
- [x] 진단: `harness/diagnose_fms_outlier.py` (LIVE 수동 점검)

### 2026-07-20 — v4.4.8 (UI 세부보기 + 운영 데이터 커밋 SSOT)

- [x] 세부보기 하단 Drawdown y축: 관심종목 전체 기준 고정 range (상단 Rebased 100과 동일 정책)
- [x] 좌측 [도구 및 도움말] `관심종목 초기화` 버튼 제거
- [x] 운영 데이터 3파일 항상 커밋 SSOT (`.cursorrules` / `HARNESS_RULES.md` / `CONTRIBUTING.md`)

### 2026-07-20 — v4.4.7 (FMS 6M→4M + Quarter/Half Up)

- [x] `R_6M`(126d) → `R_4M`(84d); 복리 게이트/quality/level + √t `gate_r4_w`
- [x] 사전필터 Finviz `Quarter Up` / `Half Up` + 로컬 `Perf > 0` (서버·로컬·문서 일치)
- [x] 계약: 사전필터 ≤ 로컬 (`test_prefilter_not_stricter_than_local.py` + `universe_utils` SSOT)
- [x] `test_fms_horizon_map.py`; 골든 순위 유지 확인

### 2026-07-20 — v4.4.6 (tune fms_score → core params)

- [x] `FmsScoreParams` / `production_fms_score_params()` (`core/fms.py`)
- [x] `score_fms_from_feature_frame(..., params=...)` Mapping/dataclass 주입
- [x] tune `fms_score` / `baseline_params` → core 위임 (공식 포크 삭제)
- [x] 계약 테스트 `tests/unit/test_fms_params.py`

### 2026-07-18 — v4.4.5 (세부보기 selectbox 순정 복원 + 푸시 전 정리)

- [x] 세부보기 selectbox CSS/JS 주입 제거 → Streamlit 기본 동작
- [x] `scripts/demo_focus_clear.py` 삭제 (사용 피드백 후 개선 여부 재결정)
- [x] 사전필터 실측 CSV → `scripts/fixtures/`; `core/fms` 헬퍼/가중치 중복 제거; 문서 §0 동기화

### 2026-07-18 — v4.4.4 ~ v4.4.1 / 2026-07-17 v4.4.0 / 2026-07-16

- [x] recalib SSOT, core fms/tradeability/indicators, MarketDataPort, 배치 복구, 하네스 부트스트랩
- [x] ~~사전 필터 Q+10/H+20 유지~~ → **v4.4.7에서 Q Up / H Up으로 정책 변경**

### 구축·유지 중인 검증 하네스 (요약)

| 자산 | 검증 내용 | 실행 |
|------|-----------|------|
| `tests/unit/test_fms_cash_like_gate.py` | 현금성 게이트 · relative-Z centering · zero variance | (pytest 포함) |
| `tests/unit/test_fms_scoring.py` | 골든 순위, CRASHY Tradeable=False, **reference 불변**, NaN, yfinance 미호출 | `python -m pytest` |
| `tests/unit/test_scan_results_tradeable_filter.py` | save/load tradeable_only · NaN fail-closed · 구 CSV | (pytest 포함) |
| `tests/unit/test_fms_recent_continuation.py` | soft R² quality / r1_bad continuation 면제 / stale vs recent | (pytest 포함) |
| `tests/contract/test_prefilter_not_stricter_than_local.py` | Finviz Perf 사전필터 ≤ 로컬 | (pytest 포함) |
| `tests/unit/test_fms_horizon_map.py` | 복리/√t 매핑, R²=63d 불변 | (pytest 포함) |
| `tests/unit/test_fms_params.py` | params 기본값=production, 오버라이드, tune 위임 | (pytest 포함) |
| `tests/unit/test_fms_recalib_parity.py` | recalib feature→score = production snapshot FMS | (pytest 포함) |
| `tests/unit/test_tradeability.py` | True Range + **MED3 하방리스크** 실격·엣지 + analysis_utils 셔임 | (pytest 포함) |
| `tests/unit/test_indicators.py` | `core.indicators` EMA/returns/R² + analysis_utils 셔임 | (pytest 포함) |
| `tests/unit/test_yf_rate_limit_retry.py` | 429/`shared._ERRORS` 재시도 | (pytest 포함) |
| `tests/unit/test_finviz_ticker_normalize.py` | Finviz 티커 첫글자 중복 보정 | (pytest 포함) |
| `tests/unit/test_market_data_port.py` | FixtureAdapter 배치 = 직접 스코어링, 4-tuple FX, no-network | (pytest 포함) |
| `tests/unit/test_hk_classify.py` | `.HK → HKG` classify | (pytest 포함) |
| `tests/unit/test_hk_fx_conversion.py` | HKD→KRW FX 경로 | (pytest 포함) |
| `tests/unit/test_hk_universe_loader.py` | FREE HK 병합 / IRP 제외 | (pytest 포함) |
| `tests/unit/test_finviz_screener_pagination.py` | Finviz 페이지 재시도·partial fallback · **fv-table 총건수/`data-ticker`** (인라인 Mock HTML) | `python -m pytest tests/unit/test_finviz_screener_pagination.py -q` |
| `tests/unit/test_detail_chart_med3.py` | MED3 overlay · mean≠median · core≡adapters re-export | `python -m pytest tests/unit/test_detail_chart_med3.py -q` |
| `tests/unit/test_ui_table_and_scale.py` | 세부보기 공유 y-range(Tradeable=False 포함) · 모멘텀 테이블 컬럼 정확한 순서 (v5.3.0) | `python -m pytest tests/unit/test_ui_table_and_scale.py -q` |
| `tests/unit/test_leveraged_inverse_policy.py` | 레버리지/인버스 정책 근거 계층·오탐 방지·KRX 재생성 (v5.2.0) | (pytest 포함) |
| `tests/unit/test_universe_loader_leveraged_inverse.py` | 로더 방어 필터·fail-open | (pytest 포함) |
| `tests/contract/test_universe_csv_no_leveraged_inverse.py` | 체크인 유니버스 CSV 위반 0건·스냅샷 스키마 | (pytest 포함) |
| `harness/report_universe_leveraged_inverse.py` | 유니버스 제외 리포트 (오프라인) | `python -m harness.report_universe_leveraged_inverse` |
| `harness/audit_backtest_buys_leveraged_inverse.py` | 백테스트 매수 이력 L&I 누락 감사 (LIVE) | `python -m harness.audit_backtest_buys_leveraged_inverse` |
| `tests/unit/test_audit_backtest_buys.py` | 감사 순수 헬퍼 (Mock 스냅샷·조회) | (pytest 포함) |
| `scripts/build_hk_universe_from_indices.py` | HK 유니버스 LIVE 재생성 (운영 미import) | `python scripts/build_hk_universe_from_indices.py` |
| `tests/contract/test_no_network_in_core.py` | `core/` 네트워크 import 금지 | (pytest 포함) |
| `harness/run_fms_snapshot.py` | fixture → FMS 테이블 육안 확인 | `python -m harness.run_fms_snapshot` |
| `harness/compare_cash_like_gate.py` | 현금성 게이트 old/new 영향 | `python -m harness.compare_cash_like_gate` |

상세 SSOT: [`HARNESS_RULES.md`](HARNESS_RULES.md) §0.

---

## 지금 당장 (Next — 우선순위 순)

> **2026-12-13**: Phase 3-4 완료 · **v6.0.0**. 다음 세션은 실전 첫 가동 관찰·월간 패리티 감사.  
> 운용 절차 SSOT: [`docs/OPERATOR_MANUAL.md`](docs/OPERATOR_MANUAL.md)

- [x] **Phase 3-2**: HTS 파서 · 포트폴리오 상태머신 · champion engine 이식 · audit 로그
- [x] **Phase 3-3**: Streamlit 3탭 콕핏 UI · Layer 3–4 감사
- [x] **Phase 3-4**: 리허설 · 운용매뉴얼 · main 병합 · 태그 `v6.0.0`

- [x] **2026-12-06 레버리지/인버스 전면 제외 (v5.2.0)**: `core/universe_policy.py` · KRX 스냅샷 · 국내 ETF 유니버스 재생성 · 편출 컷 0.75
- [x] **2026-12-05 세부보기 캡션**: 종목코드·명 + FMS + 적립/편출 (v5.3.0에서 액션 표시 제거)
- [x] **2026-12-05 세부보기 스케일**: Tradeable=False도 유한 FMS면 y-range 포함
- [x] **2026-12-05 적립/편출 컬럼**: FMS 직후 액션 라벨 (config 컷) (v5.3.0에서 제거)
- [x] **2026-12-05 FMS/Tradeable 분리**: `-999` 폐기 · `Tradeable` · 스캔 tradeable_only
- [x] **2026-11-16 하방리스크 MED3**: `(low/MED3_t)-1 < -7%` × ≥4일/20d
- [x] **2026-11-16 세부보기 MED3**: 5일 MA → 3일 종가 중앙값(차트)
- [x] **2026-10-19 Finviz fv-table**: toolbar 총건수 + `data-ticker` 그리드 파서 (FREE 유니버스 0건 복구)
- [x] **2026-10-05 하방리스크 SMA5**: `(low/SMA5_t)-1 < -7%` × ≥4일/20d (→ v5.0.15 MED3로 대체)
- [x] **2026-10-05 하방리스크 SMA20**: `(low/SMA20_prev)-1 < -7%` × ≥4일/20d
- [x] **2026-09-22 NAIVE_KELLY 제거**: 계산·표·정렬·테스트 전면 삭제
- [x] **2026-09-22 모멘텀 테이블·UI**: 표전용 필드 제거 · 재평가 제거
- [x] **2026-08-13 IPO coverage**: native-span 밀도 → 최근 상장 종목 UI 유지
- [x] **2026-08-08 detail-view cache**: Atom + 세션 메모 + 디스크 last-bar probe
- [x] **2026-08-07 native as-of**: 컬럼별 last_valid clip → UI/배치 FMS 정합
- [x] **2026-08-02 원점 재피팅 승격**: `alive_pullback` → production v5.0.0
- [x] v5 ops 수용 — 추가 잔차 라운드 없음 (재개 조건: 사용자 명시 pain)
- [x] 배치↔UI 경로 ΔFMS 실측 후 통일 보류
- [x] LIVE IRP/FREE 배치로 v4.7.0 상대 Z + 현금성 게이트 재랭킹 확인 (사용자 직접 실행)
- [x] (선택) get_filter_debug_info → core/tradeability.py 동반 이전
- [x] (선택) fms_recalib_tune_vol_penalty 단순화 본문 정리
- [x] fms_recalib_*.py → calibration/ 점진 이동

---

## 중기 (공식 드리프트 제거)

- [x] `calibration_utils.py` → `calibration/session.py` + 셔임
- [ ] (선택) UI에 배당 기여분(가격수익 vs 총수익) 분해 표시

---

## 중기 (엔트리포인트 정리)

- [~] `app.py` 중복 `download_*` → adapters 캐시 어댑터 위임 (v5.0.3; `_extract_adj_close` 등 잔여 정리 가능)
- [ ] `universe_utils` / `watchlist_utils` → `adapters/` + 셔임
- [ ] 배치 fixture 스모크 (네트워크 없이 스코어만)

---

## 명시적 비범위

- 전 파일 big-bang 이동
- Streamlit UI 리디자인
- 라이브 API E2E를 CI 필수화
- OHLC `auto_adjust=True` 전환 (v4.3.1에서 기각)
- **v5.0 FMS 잔차 사냥 / 추가 재피팅 라운드** (운영 만족·2026-08-05 보류; 사용자 명시 시에만)
- **배치↔UI 가격 패널 경로 강제 통일** (2026-08-05 실측 후 불필요 판단)
- **사전필터 조임/완화** (v5 LIVE 재실측·정책 변경 요청 전까지 현상 유지)

---

## 빠른 명령

```bash
python -m pytest
python -m harness.run_fms_snapshot
python -m harness.compare_cash_like_gate
python -m harness.compare_batch_ui_fms --offline
python fms_recalib_build_features.py
python -m calibration.fms_recalib_inspect_patterns
python fms_recalib_nonlinear_mc.py
```
