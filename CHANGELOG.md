# 변경 로그

이 파일은 KRW Momentum Radar 프로젝트의 모든 중요한 변경사항을 기록합니다.

형식은 [Keep a Changelog](https://keepachangelog.com/ko/1.0.0/)를 따르며,
이 프로젝트는 [Semantic Versioning](https://semver.org/lang/ko/)을 준수합니다.

## [6.1.23] - 2027-01-02

### 수정

- **휴장일 트레일 재발화 방지**: 일일 스냅샷에 종목별 실제 완료 봉 날짜 `Bar_Date`를 기록한다. 트레일 재평가 스킵은 `Bar_Date`를 우선하고, 없으면 기존처럼 `AsOf_Date`를 쓴다. 휴장으로 시장 AsOf만 전진하고 봉이 그대로이면 이미 평가한 Low·HWM으로 `EXIT_MISSED_TRAILING`을 다시 내지 않는다. 옛 원장이 시장 AsOf를 `last_trail_asof`에 갖고 있어도, 그 값이 현재 `Bar_Date` 이상이면 같은 봉으로 보고 건너뛴다. 새 거래일 봉에서 사전 무장·사전 HWM 스톱을 깨면 발화한다. v6.1.16 사전 HWM 검사, v6.1.19 같은 날 스킵, `row_asof` 결측 시 비스킵은 유지한다.

### 테스트

- `test_t2_trailing_rearm`: 휴장 AsOf 전진 + 동일 `Bar_Date`는 안랩형 재발화 없음 · 새 봉이 스톱을 깨면 발화 · 기존 같은 날 스킵·결측 asof 유지.
- `test_snapshot_native_currency`: 스냅샷 `Bar_Date`가 마지막 완료 봉과 같음.

### 문서

- README · OPERATOR_MANUAL · HARNESS_RULES · `.cursorrules` · TODO · `app.py`를 v6.1.23에 맞춤. 수정 반영을 위해 배치를 다시 돌려 `Bar_Date`가 있는 스냅샷을 만들어야 한다고 적음.

## [6.1.22] - 2027-01-02

### 수정

- **핸드오프 재현**: 운용 연속성 ZIP이 `audit/inputs/**`와 `audit/traces/**`를 포함한다. 같은 날 재정합은 오늘 유효한 확정의 `portfolio_state_pre.json`, 확정 트레이스, 아카이브된 8570/9380을 읽는다. 복원 시 ZIP에 audit 멤버가 있으면 대상 `audit/`를 지우고 스냅샷 audit를 쓴다. 대상 PC에 남아 있던 다른 audit는 재정합 결과를 바꾸지 않는다. HTS 원본 CSV(`state/uploads`)와 `cache/`는 계속 제외하며, 복원 뒤 0621·0655·8570·9380 등은 다시 올린다. 복원 직후 화면은 스냅샷 세션을 보여 준다. audit가 없는 옛 ZIP도 복원되고, 그 경우 대상 audit를 유지하되 같은 날 재정합은 원본과 달라질 수 있다.

### 테스트

- `test_pack_ops_continuity`: 팩에 확정 직전 원장·아카이브 감시·트레이스가 들어감 · 언팩 후 대상 leftover audit가 같은 날 prior를 바꾸지 않음 · audit 없는 옛 ZIP도 복원됨 · uploads는 계속 제외.

### 문서

- README · OPERATOR_MANUAL · HARNESS_RULES · `.cursorrules` · TODO · `app.py` · DEPLOYMENT를 v6.1.22에 맞춤. 운용 매뉴얼에 복원 후 HTS 재업로드와, audit 없는 옛 ZIP에서는 재현이 달라질 수 있음을 적음.

## [6.1.21] - 2027-01-01

### 수정

- **미체결 트레일 잠금 해제**: 놓친 트레일 긴급매도를 지시·확정한 뒤에도 0621 수량이 지시 당시 보유보다 줄지 않았으면 그 매도를 체결로 보지 않는다. `apply_confirmed_trail_fill`은 지시 직전 주수·HWM·`prev_hwm`·무장 플래그를 `trail_pending_*`에 남기고, 다음 정합에서 수량이 그대로이면 그 값으로 되돌린다. 수량이 실제로 줄면 대기를 지우고 T2 비무장을 유지한다. 대기 필드가 없는 옛 원장은 확정 때 줄어든 주수보다 0621이 다시 많을 때만 같은 해제를 한다. 감시주문이 없고 보유가 남아 다시 무장되면 8570/9380 **REGISTER**가 나온다. 같은 날 수량 감소를 트레일 체결로 보는 v6.1.20 근거(`EXIT_MISSED_TRAILING` 또는 감시주문 소멸)는 그대로다.

### 테스트

- `test_t2_trailing_rearm` / `test_state_reconciler`: 취소·미체결로 수량이 회복되면 무장 복구와 빠진 감시 REGISTER · 실제 부분 체결은 감시가 없어도 T2 대기 유지 · 대기 필드 없는 원장에서 주수 회복 시 재무장.

### 문서

- README · OPERATOR_MANUAL · HARNESS_RULES · `.cursorrules` · TODO · `app.py`를 v6.1.21에 맞춤. 운용 매뉴얼에 미체결·취소된 트레일 매도는 잠그지 않고 감시가 없으면 다시 등록한다고 적음.

## [6.1.20] - 2026-12-31

### 수정

- **트레일 체결 오인 방지**: 같은 날 확정 뒤 재정합에서 사전 무장 종목의 0621 수량 감소를 이유 없이 트레일 체결로 보지 않는다. `reconcile_state`는 직전 확정 지시서에 해당 종목 `EXIT_MISSED_TRAILING`이 있었거나, 직전 8570/9380 감시주문이 현재 업로드에서 사라졌을 때만 `apply_confirmed_trail_fill`을 수행한다. 분할매도·강제순환 예약매도처럼 감시주문이 남은 수량 감소는 일반 매도로 두고 `trailing_sold=False`, `trailing_disarmed=False`, `prev_hwm` 미변경을 유지한다. 기존 호출은 새 인자를 생략해도 동작한다.
- **같은 날 재정합 출발점**: `session["committed"]` 대신 오늘 날짜의 유효한 확정 기록으로 `portfolio_state_pre.json`을 고른다. 첫 재정합이 `committed=False`로 바꿔도 두 번째 재정합은 같은 pre 원장에서 다시 계산한다. 확정 → 취소 → 재확정 뒤에는 마지막 확정의 pre를 쓰고, 오늘 확정이 없거나 확정 취소로 롤백된 뒤에는 현재 `portfolio_state.json`을 출발점으로 쓴다.

### 테스트

- `test_state_reconciler` / `test_t2_trailing_rearm` / `test_commit_cancel` / `test_app_v6_smoke`: 예약 분할매도 수량 감소는 트레일로 잠그지 않음 · 확정 지시서의 놓친 트레일 또는 감시주문 소멸은 트레일 체결 · 감시주문만 취소되고 수량이 그대로이면 잠그지 않음 · 올리지 않은 8570/9380 슬롯은 감시주문 소멸로 보지 않음 · 트레일 근거는 마지막 유효 확정 audit trace · 확정 뒤 재정합 2회 연속은 확정 때 지시서와 동일 · 취소 후 재확정 재정합은 마지막 pre 원장.

### 문서

- README · OPERATOR_MANUAL · HARNESS_RULES · `.cursorrules` · TODO · `app.py` · `docs/work-plans/2026-12-31-session-wrapup-v6120.md`를 v6.1.20에 맞춤. 운용 매뉴얼에 트레일 체결 근거와 같은 날 재정합 출발점을 적음.

## [6.1.19] - 2026-12-31

### 수정

- **트레일링 발화 시점**: 당일 Low는 직전 세션의 무장 여부와 HWM만으로 판정한다. 직전 세션 무장은 원장 `trailing_armed`이다. 당일 MED3로 `trailing_armed`를 바꾸거나 T2를 재무장한 뒤에 Low를 보지 않는다. 어제 비무장이면 오늘 MED3가 +10%여도 긴급매도가 없고, 기존 무장 종목은 오늘 MED3가 빠져도 Low가 사전 스톱을 건드리면 `EXIT_MISSED_TRAILING`이 난다. 미발화면 HWM과 `trailing_armed`를 유지한다. 발화 시 MED3가 없으면 직전 HWM을 리셋하지 않고 `prev_hwm`에 남긴다. T2 재무장 당일에는 저가에 소급 발화하지 않고, 다음 세션용으로만 `trailing_disarmed=False`·`trailing_armed=True`·HWM을 갱신한다. `post_entry_closes == []`이고 비무장인 신규 종목만 발화·갱신을 건너뛰고 `trailing_armed=False`를 유지한다. 부분 체결 뒤에는 MED3가 있을 때만 HWM을 리셋한다.
- **같은 날 재정합**: `PositionState.last_trail_asof`에 평가를 마친 시장 완료일을 남긴다. 같은 날 이미 확정했고 `portfolio_state_pre.json`이 있으면 그 확정 직전 원장으로 현재 0621과 다시 정합·결정한다. 0621이 그대로이면 지시서는 확정 때와 같고, 0621 수량이 줄었으면 트레일 체결을 한 번만 반영하고 그 매도 지시는 빠진다. 확정 직전 원장이 없을 때만 `last_trail_asof`가 같은 완료일이면 발화·HWM 재평가를 건너뛴다. 구 원장 JSON에 필드가 없으면 None이다. `row_asof`가 비어 있으면 첫 평가를 숨기지 않도록 건너뛰지 않는다.
- **예약 상계**: 시장가 지시인데 살아 있는 예약의 `price_type`이 비어 있지 않고 시장가가 아니면 상계하지 않는다. 지시 주수가 양수인데 같은 방향 살아 있는 예약 수량 합이 다르면(오차 ≥ 1e-6) 지시를 유지한다. 빈 `price_type`은 기존처럼 호환한다. 상계하지 않은 경우 해당 종목·방향의 살아 있는 예약을 전부 취소 줄에 넣고(빈 `price_type` 제외) 시장가 지시를 다시 낸다. 매수는 `cancel_buy_reservations`, 매도는 `cancel_sell_reservations`(옛 JSON은 `[]`)이다. 2차 검증은 틀린 예약이 남았는지만 취소 줄에서 보고, 새 시장가 예약은 재지시 줄에서 따로 본다.

### 테스트

- `test_t2_trailing_rearm` / `test_reservation_net` / `test_v2_decision_engine` / `test_live_btm_parity` / `test_order_planner_and_verifier` / `test_commit_cancel`: 어제 비무장 후 오늘 무장만 · 어제 무장 후 MED3 하락에도 Low 터치 시 발화 · 기존 무장 MED3 결측 시 Low 발화·HWM 유지 · T2 재무장 당일 미소급 발화 · 같은 날 pre 원장 재정합 · `last_trail_asof`는 pre 없을 때 안전장치 · 구 원장 하위 호환 · `row_asof` 결측 시 건너뛰지 않음 · 보통가·수량 불일치 예약은 상계하지 않고 취소 줄과 재지시를 같이 냄 · 2차 업로드에 새 시장가 예약만 있으면 취소OK·예약OK · 빈 `price_type`은 취소 제외.

### 문서

- README · OPERATOR_MANUAL · HARNESS_RULES · `.cursorrules` · TODO · `app.py`를 v6.1.19에 맞춤. 운용 매뉴얼에 사전 세션 발화 검사, 같은 날 재정합, 예약 가격유형·수량 상계를 적음.

## [6.1.18] - 2026-12-31

### 추가

- **외화 자동 RP 매도 지시**: 계좌는 원화+달러 통합증거금이다. 파서의 `available_cash_krw`는 0655 D+2 순수 현금에 0621 자동 RP 평가를 더한 값이므로, 순수 현금은 `available_cash_krw - auto_rp_cash_krw`이다(0655가 음수여도 그대로 뺀다). 당일 매수 지시와 살아 있는 미체결 매수 예약(취소 지시 건 제외) 합에 시장가 버퍼 10%를 곱한 필요 현금이 순수 현금보다 크고 자동 RP가 남아 있으면, 지시서에 `rp_sells` 매도 줄을 넣는다. 매도액은 부족분과 RP 평가 중 작은 값이다. USD 환산은 0621 유효 환율 또는 스냅샷 USDKRW가 있을 때만 붙인다. Skip으로 계획을 다시 만들면 RP 매도액도 다시 계산된다. 매수 지시가 없어도 살아 있는 매수 예약만으로 부족하면 줄이 나온다.
- **RP 매도 이행 검증**: 2차 0621의 자동 RP 평가가 지시액의 95% 이상 줄었거나 잔액이 0이면 `EXECUTED`. 일부만 줄면 `QTY_MISMATCH`. 변동이 없으면 `MISSING`. 아침 파서가 없으면 확정 때 저장한 `pre_auto_rp_cash_krw`로 감소액을 비교한다. 옛 세션 JSON에 `rp_sells`가 없으면 빈 목록으로 읽는다.

### 테스트

- `test_order_planner_and_verifier` / `test_session_store` / `test_checklist_labels_ko` / `test_app_v6_smoke`: 순수 현금 충분·부족·RP 캡·RP 없음 · 취소 예정 매수 예약 제외 · 미체결 매수만으로 RP 매도 · 검증 체결/일부/무변동 · 구 세션 하위 호환 · 체크리스트에서 RP 매도가 매수보다 앞.

### 문서

- README · OPERATOR_MANUAL · HARNESS_RULES · `.cursorrules` · TODO · `app.py`를 v6.1.18에 맞춤. 운용 매뉴얼에 RP 매도 줄 위치와 2차 검증을 적음.

## [6.1.17] - 2026-12-31

### 수정

- **예약매수·매도 이행 검증**: 0632 `가격유형` / 9453 `가격조건`을 `ReservationOrder.price_type`으로 읽는다. 시장가 지시인데 살아 있는 예약이 시장가가 아니면 `MISMATCH`. 살아 있는 동일 방향 예약 수량 합이 지시 주수와 다르면 `QTY_MISMATCH`. `price_type`이 빈 레거시 객체는 기존처럼 `RESERVED_OK`. 지시서에 `limit_price`가 있는 지정가 지시는 시장가를 강제하지 않는다.
- **트레일링 감시주문 이행 검증**: 8570/9380 `주문유형`·`이상조건`·`트레일링스탑`을 읽는다. 주문유형이 시장가가 아니거나, 이상조건·트레일링스탑이 걸려 있으면 `MISMATCH`. 기존 감시가·직접 지정 주수 검사는 유지한다.

### 테스트

- `test_order_planner_and_verifier` / `test_hts_parser`: 시장가 지시에 보통가·지정가 예약 · 예약수량 불일치 · 시장가+정확한 수량 · 빈 `price_type` 하위 호환 · 한국 지정가 지시 · 감시주문 지정가/이상조건/트레일링스탑 오설정 · 정상 시장가+미설정 · Kairos 헤더 파싱.

### 문서

- README · OPERATOR_MANUAL · HARNESS_RULES · `.cursorrules` · TODO · `app.py`를 v6.1.17에 맞춤. 운용 매뉴얼에 예약 가격유형·수량과 감시주문 주문유형·미설정 조건을 적음.

## [6.1.16] - 2026-12-31

### 수정

- **트레일링 놓침 선후 역전**: 당일 Low는 직전 세션 HWM × 0.93과만 비교한다. 정합은 `defer_hwm_raise=True`로 사전 HWM을 남기고, `trail_can_fire`는 발화 가능 여부만 판정한다. HWM 상승과 당일 MED3 무장 갱신은 발화 검사 뒤 `refresh_trail_after_hold`에서만 한다. T2 재무장도 `MED3 > prev_hwm`만 보고, 당일 MED3로 HWM을 먼저 올린 뒤 Low를 검사하지 않는다.
- **Skip 자동 해제**: 후보 Skip 때 당시 KR/US 완료일(`rejected_market_asof`)을 세션에 남긴다. 같은 날 오후 배치로 해당 시장 완료일이 전진하면 그 시장 Skip만 풀고, 다른 시장 Skip은 유지한다. 옛 세션 JSON에 필드가 없으면 None으로 읽는다.

### 테스트

- `test_t2_trailing_rearm`: 안랩 053800.KQ 12-30 수치(HWM 379500, Low 354500, MED3 383000)에서 `EXIT_MISSED_TRAILING`이 없고 HWM이 383000으로 오름 · Low 352500이면 정상 발화 · T2 재무장 당일에도 사전 HWM으로 Low를 검사.
- `test_candidate_skip_panel` / `test_session_store` / `test_app_v6_smoke` / `test_state_reconciler` / `test_live_btm_parity`: KR asof 전진 시 KR Skip만 해제 · 구 세션 하위 호환 · 콕핏 정합 세 호출부 `defer_hwm_raise=True` · `trail_can_fire`가 HWM을 올리지 않음.

### 문서

- README · OPERATOR_MANUAL · HARNESS_RULES · `.cursorrules` · TODO · `app.py`를 v6.1.16에 맞춤. 운용 매뉴얼에 사전 HWM 발화 검사와 시장 완료일 전진 시 Skip 해제를 적음.

## [6.1.15] - 2026-12-29

### 수정

- **당일 MED3 무장 재평가**: 트레일링 무장을 저장된 HWM 대신 매일 당일 MED3 ≥ 평단×1.10으로 판정한다. 고점이 +10%~+18.3% 구간에서 완만히 눌려도 감시주문이 남던 BTM v2.1.0과의 차이를 없앤다. HWM은 계속 최고 MED3를 유지한다.
- **T2 돌파 대기 분리**: `PositionState.trailing_disarmed`를 추가해 BTM `TrailRearmState.disarmed`와 맞춘다. 재무장 뒤 MED3가 일시 하락했다 회복하면 `prev_hwm`을 다시 넘지 않아도 무장된다. 옛 JSON은 `trailing_sold`이고 비무장이면 True로 읽는다.
- **신규 체결 종목의 매수 후 MED3**: 신규 편입 플레이스홀더에 `entry_market_asof`와 빈 `post_entry_closes`를 둔다. 체결 뒤에는 그 날짜 이후 완료 raw 종가만 최근 3건까지 쌓아 MED3를 계산하고, 체결 당일 종가 확정 전에는 무장·HWM 갱신을 하지 않는다. 운용 중 플레이스홀더 없이 새로 들어온 종목도 그 시점 종가 1개부터 시작한다. 기존 보유 종목과 빈 원장 부트스트랩은 스냅샷 MED3를 유지한다. 옛 JSON의 미체결 플레이스홀더(`shares == 0`)는 빈 `post_entry_closes`로 읽고, 원장에 남은 미체결 플레이스홀더는 `market_asof`가 있으면 `entry_market_asof`를 현재 시장 완료일로 전진시킨다.
- `reconcile_state`에 선택 인자 `market_asof`를 추가하고 콕핏의 세 호출부에서 `_decision_market_asof`를 넘긴다. 놓친 트레일 판정의 전일 무장도 전일 MED3를 우선 쓴다.

### 테스트

- `test_t2_trailing_rearm` / `test_state_reconciler` / `test_live_btm_parity` / `test_app_v6_smoke`: MED3 하락 시 DELETE·회복 시 REGISTER · T2 재무장 뒤 일시 하락과 회복 · KR/US 신규 체결의 매수 후 MED3 · 같은 날 재정합 중복 없음 · 옛 원장 하위 호환 · 옛 미체결 플레이스홀더 전환 · 다일 미체결 기준일 전진 · 발화 시 매수 후 MED3로 HWM 리셋 · 새 필드 직렬화.

### 문서

- README · OPERATOR_MANUAL · HARNESS_RULES · `.cursorrules` · TODO · `app.py`를 v6.1.15에 맞춤. 운용 매뉴얼에 당일 MED3 무장 재평가와 신규 체결 종목의 매수 후 종가 누적을 적음.

## [6.1.14] - 2026-12-29

### 수정

- **장 마감 뒤 예약 만료**: 0632/9453 실행 종료일이 해당 시장의 마감일 이하이면 예약을 더 이상 살아 있는 주문으로 보지 않는다. 한국 장 마감 뒤에도 당일 0632가 다음 매도 지시를 상계하고 분할 경과일을 멈추며, 2차 검증이 만료 행으로 `RESERVED_OK`를 내던 문제를 고친다. 캘린더 `asof`의 `target < today` 가드는 유지하고, `market_asof`가 없으면 이전과 같이 동작한다. 콕핏의 예약 기준일은 배치 meta와 직전 완료 세션 중 늦은 날을 쓰며, 아침 08:30·빈 meta에서 달력 오늘로 되돌리지 않는다. 새 예약은 실행일이 마감일보다 뒤일 때만 살아 있다.

### 테스트

- `test_reservation_net` / `test_liquidation_days_asof` / `test_order_planner_and_verifier` / `test_app_v6_smoke`: 16:00 KST 당일 0632 만료 · 익일 0632 유지 · 같은 시각 US 9453 유지 · 다음 날 아침 US 만료·KR 유지 · 만료 행만 있으면 검증 `MISSING` · 08:30 빈 meta는 직전 완료 세션.

### 문서

- README · OPERATOR_MANUAL · HARNESS_RULES · `.cursorrules` · TODO · `app.py`를 v6.1.14에 맞춤. 장 마감 뒤에는 그 시장 당일 예약 창이 끝난 주문으로 본다고 운용 매뉴얼에 적음.

## [6.1.13] - 2026-12-26

### 수정

- **예약매수 취소 이행 검증**: 2차 업로드에서 지시서의 예약매수 취소 줄을 매도·매수보다 먼저 본다. 해당 시장 0632/9453이 없으면 `MISSING`, 예약이 아직 살아 있거나 체결되면 `MISMATCH`, 취소·삭제되면 `CANCELLED_OK`(취소OK)다. `parse_hts_bundle`은 올린 0632/9453 시장을 `loaded_reservation_markets`에 남기고, 파일을 안 올린 실운용 검증은 통과하지 않는다.
- **확정 지시서 재복원**: 새로고침 뒤 `preserve_committed_plan`이면 세션 `execution_plan`을 다시 계산한 계획으로 덮지 않는다. 저장된 `verify_result`가 있으면 마지막 이행 검증 표를 다시 보여 준다.
- **운용 원장·감사**: `CANCELLED_OK`를 이행 OK로 집계하고, `summarize_plan`·commit/verify 기록에 `cancel_buy` 건수와 상세를 남긴다.

### 테스트

- `test_order_planner_and_verifier`: 9453 취소/삭제 `CANCELLED_OK` · 접수완료·체결·주수 증가 `MISMATCH` · 9453 미업로드 `MISSING` · 국내 0632 동일 규칙.
- `test_audit_report` / `test_ops_performance` / `test_human_labels` / `test_app_v6_smoke`: `CANCELLED_OK` 집계·라벨 · `cancel_buy` 원장 · 확정 계획 재복원.

### 문서

- README · OPERATOR_MANUAL · HARNESS_RULES · `.cursorrules` · TODO · `app.py`를 v6.1.13에 맞춤. 예약매수 취소 줄은 2차 검증에서 0632/9453을 다시 올려 확인한다고 운용 매뉴얼에 적음.

## [6.1.12] - 2026-12-26

### 수정

- **예약매수 취소 경고 제거**: 정합 요약과 지시서 상단의 `예약매수 취소 필요 N건` 경고를 없앤다. 충돌 탐지와 지시서의 예약매수 취소 체크 줄·체크 추적은 그대로 둔다.

### 테스트

- `test_app_v6_smoke`: v6.1.12 · 정합 요약과 지시서에 `예약매수 취소 필요` 문구가 없음 · 취소 체크 줄은 유지.

### 문서

- README · OPERATOR_MANUAL · HARNESS_RULES · `.cursorrules` · TODO · `app.py`를 v6.1.12에 맞춤. 취소는 지시서 체크 줄로만 안내한다고 운용 매뉴얼에 적음.

## [6.1.11] - 2026-12-26

### 수정

- **예약매수 취소 지시 줄**: 매도 지시와 살아 있는 0632/9453 매수 예약이 겹치면, 경고만 두지 않고 지시서 체크리스트에 취소 줄을 넣는다. 운용자는 해당 화면에서 예약을 취소한 뒤 다른 지시 줄과 같이 체크한다. 화면에 전량 매도로 보이는 매도 지시와 겹쳐도 줄이 나온다. 항목 id는 `plan_seq`와 같이 유지되고, 새 정합에서 다른 체크와 함께 지워진다. 메모리의 옛 계획 객체에 새 필드가 없으면 저장된 세션 계획의 `cancel_buy_reservations`를 읽는다.

### 테스트

- `test_session_store`: 충돌이 체크리스트 id가 되고 체크가 유지·재정합 시 해제 · 옛 계획에 키가 없으면 취소 id 없음.
- `test_app_v6_smoke`: v6.1.11 · 국내/해외 취소 지시 문구 · 전량 매도 계획의 디스크 `cancel_buy_reservations`에서 취소 줄을 읽음.
- `test_reservation_net`: 같은 방향 매도 상계는 유지하고, 남은 매도와 매수 예약 충돌은 계획에 남음 · 37주 전량 매도도 취소 줄 id를 만듦.
- `test_checklist_labels_ko`: RCEL 37주 전량 매도 문구 · 9453 예약매수 취소 지시 문구.

### 문서

- README · OPERATOR_MANUAL · HARNESS_RULES · `.cursorrules` · TODO · `app.py`를 v6.1.11에 맞춤. 예약매수 취소는 지시서 체크 줄로 처리한다고 운용 매뉴얼에 적음.

## [6.1.10] - 2026-12-26

### 수정

- **매도 지시 vs 살아 있는 매수 예약**: 보유 IN 종목에 0632/9453 매수 예약이 남아 있는데 다음 정합이 강제청산·추세 청산·하드스톱·분할 매도를 내면, 매도 결정은 그대로 두고 운용자에게 **예약매수를 먼저 취소**하라고 경고한다. 취소·체결·실행일이 as-of보다 이전인 매수 예약은 충돌이 아니다. 같은 방향 매도 예약 상계는 이전과 같다.
- 지시서 매도 블록 위에 해외는 `9453 해외주식예약주문내역에서 TICKER(이름) 예약매수 N주를 먼저 취소하세요`, 국내는 `0632 국내주식예약주문내역에서 …` 경고를 띄운다. 정합 요약에는 충돌이 있으면 `예약매수 취소 필요 N건`을 붙인다.

### 테스트

- `test_reservation_net`: 살아 있는 매수 예약과 SELL 충돌 · 취소/체결/과거 실행일 비충돌 · 같은 방향 매도 상계 유지.
- `test_order_planner_and_verifier`: 보유 RCEL + 9453 매수 예약에서 FORCE_LIQ_G2 · EXIT_FMS_LT_1.5 · EXIT_HARD_STOP 각각 충돌 · `ExecutionPlan.to_dict` · 옛 세션 JSON에 키가 없어도 로드.
- `test_app_v6_smoke`: v6.1.10 · 국내/해외 취소 경고 문구 · 정합 요약 충돌 건수.

### 문서

- README · OPERATOR_MANUAL · HARNESS_RULES · `.cursorrules` · TODO · `app.py`를 v6.1.10에 맞춤. 매도 지시와 예약매수가 겹치면 예약매수를 먼저 취소한다고 운용 매뉴얼에 적음.

## [6.1.9] - 2026-12-26

### 수정

- **Skip 뒤 차순위 후보·지시서 정합**: 「2. 신규·재편입 후보 심사」 목록은 `reason_by_ticker`의 NEW_ENTRY/READMIT, `diagnostics["new_buys"]`, 그리고 `plan.scheduled_buys` 중 reason_code가 NEW_ENTRY 또는 READMIT인 티커를 중복 없이 합친다. 이미 Skip한 티커는 후보에서 빠진다. Skip을 켜거나 끄고 다시 그리면 세션 `reason_by_ticker`·`execution_plan`과 `preview_decision`·`preview_plan`을 같은 결정·계획으로 맞춘다. 1순위 Skip이면 다음 후보가 심사 패널과 매수 지시에 같이 오르고, 2순위까지 Skip이면 그다음 후보가 오른다. Skip을 해제하면 원래 후보가 돌아오고 밀려났던 차순위는 목록과 지시서에서 빠진다. 필터 뒤 후보가 없고 거부 행만 남으면 「조건을 충족하는 추가 후순위 후보가 없습니다.」를 보여 준다.
- **후보 차트 공백**: Skip으로 새 티커가 생기면 세션 가격 패널에 없는 종목만 받아 합친다. 이미 받은 종목은 다시 받지 않는다. 그래도 열이 없으면 차트를 조용히 건너뛰지 않고 「차트 데이터를 불러오지 못했습니다 (티커) — 잠시 후 새로고침하거나 HTS/외부 차트로 확인하세요.」를 보여 준다. 후보 차트 계약(3개월 창, 종목명 캡션, `hover_label`)은 유지한다.

### 테스트

- `test_candidate_skip_panel`: TOP Skip 시 NXT가 후보와 예약매수에 등장 · TOP·NXT Skip 시 TRD · NXT Skip 해제 시 NXT 복귀·TRD 이탈 · 전부 Skip이면 후보 없음·거부 행 유지 · 계획에만 있는 NEW_ENTRY/READMIT 병합.
- `test_app_v6_smoke`: v6.1.9 · Skip 뒤 미리보기 동기화 · 빠진 차트 데이터 캡션 · 패널에 없는 티커만 추가 로드.

### 문서

- README · OPERATOR_MANUAL · HARNESS_RULES · `.cursorrules` · TODO · `app.py`를 v6.1.9에 맞춤. Skip하면 차순위 후보가 심사 패널과 지시서에 같이 오른다고 운용 매뉴얼에 적음.

## [6.1.8] - 2026-12-25

### 수정

- **미체결 매수 예약 슬롯**: 0632/9453에 살아 있는 매수 예약 중 원장에 없고 제외 시장이 아닌 종목은 IN 슬롯을 차지한다. 같은 종목을 다시 고르지 않고, 슬롯 합이 25를 넘지 않는다. Step 5 뒤에도 원장에 없으면 신규 편입과 같이 `shares=0` IN placeholder를 둔다.
- **강제순환 재실행 가드**: 같은 결정 as-of이거나, as-of는 지났지만 KR·US 시장 기준일이 둘 다 늘지 않으면 Step 4를 건너뛴다. 건너뛰거나 오늘 이미 강제청산한 종목은 같은 날 재편입하지 않는다. Skip dry-run은 확정 전에 Step 4를 다시 계산하고, 확정 취소는 pre 원장 meta를 되돌려 Step 4가 다시 동작한다. 옛 원장에 meta 키가 없어도 이전과 같이 동작한다.

### 테스트

- `test_force_circulation_guard`: 같은 날 두 번째 실행 · 오후 KR as-of 갱신 · 주말 정체 시장 as-of · 다음 세션 해제 · 같은 날 READMIT 차단 · 확정 취소 복원 · 빈 meta와 `market_asof=None` 패리티.
- `test_app_v6_smoke`: v6.1.8 · 정합 요약은 미체결 매수 슬롯·강제순환 건너뜀 문구를 해당할 때만 표시.

### 문서

- README · OPERATOR_MANUAL · HARNESS_RULES · `.cursorrules` · TODO · `app.py`를 v6.1.8에 맞춤. 같은 날 재정합은 강제순환을 다시 하지 않고, 미체결 매수 예약이 슬롯을 차지한다고 운용 매뉴얼에 적음.

## [6.1.7] - 2026-12-25

### 수정

- **신규 후보 종목명**: 캐시·HTS·원장에 이름이 없는 신규 편입 후보(예: BB, BBNX)는 티커만 보이던 것을, 빠진 티커만 Yahoo `shortName`/`longName`으로 조회해 채운다. 성공한 이름은 `symbol_names_cache.json`에 merge·atomic으로 저장한다. 빈 값·티커와 같은 이름은 덮어쓰지 않는다. 조회 실패는 건너뛰고 티커 fallback을 유지한다. 보유 종목은 기존처럼 `ATEN(A10 네트웍스)` 이중 표기를 유지한다. 후보·거부 행 캡션은 `**{cand}** · {raw_name}` 형식 그대로다. 이미 이름이 있거나 이번 세션에서 조회를 시도한 티커는 체크박스 클릭 재실행에서 네트워크를 치지 않는다 (`@st.cache_data(ttl=21600)` · `name_lookup_attempted`).

### 테스트

- `test_ticker_names`: fetcher는 빠진 BB/BBNX만 호출하고 ATEN은 건너뜀 · 저장 후 재로드 · fetcher 예외 시 기존 맵 유지 · 티커와 같은 조회 결과는 저장하지 않음.
- `test_candidate_name_fill`: 후보·Skip·예약매수 심볼 수집 · pytest `import app`는 이름 조회·캐시 쓰기를 건너뜀 · Streamlit 실행 가정 시 빠진 티커만 한 번 조회하고 시도한 티커는 재조회하지 않음.
- `test_app_v6_smoke`: v6.1.7 · 후보/지시서에서 `_fill_missing_display_names` · 캡션 형식 유지.

### 문서

- README · OPERATOR_MANUAL · HARNESS_RULES · `.cursorrules` · TODO · `app.py`를 v6.1.7에 맞춤. 신규 후보 이름이 없으면 한 번 조회해 지시서·후보 캡션에 붙인다고 운용 매뉴얼에 적음.

## [6.1.6] - 2026-12-25

### 수정

- **분할매도 경과일**: `run_daily_decision`이 호출될 때마다 `liquidation_days_passed`가 오르던 문제를 고친다. 같은 날 재확정, 0632/9453에 살아 있는 매도 예약, 해당 시장 as-of가 진행되지 않은 경우에는 경과일을 올리지 않는다. 시장별 as-of는 `market_asof`(`KR`/`US`)를 쓰고, 없으면 결정 `asof`를 쓴다. 원장에 `last_liq_asof`를 두고, 같은 시장 as-of로 다시 부르면 일일 주수는 `max(0, days-1)`로 계산해 19일째가 20일째 잔여 전량으로 뛰지 않게 한다. 실제 청산 의도(qty>0 또는 target_value)가 나갈 때만 경과일을 올리고, 그때 `last_liq_asof`를 해당 시장 as-of로 둔다. 재편입과 신규 OUT은 `last_liq_asof`를 None으로 되돌린다. 옛 JSON에 필드가 없으면 None으로 읽는다.
- 콕핏의 첫 정합 미리보기, F5 복원, Skip 재계산, 최종 확정, 확정 취소 재계산은 `market_asof={"KR": kr_asof_date, "US": us_asof_date}`(없으면 오늘)와 `open_reservations`를 넘긴다.

### 추가

- `scripts/repair_liquidation_days.py`: OUT `SELL_TREND`/`SELL_FORCE`의 경과일을 시작·현재 주수와 `ops_performance` 주수 감소로 추정한다. 기본은 dry-run이며 원장을 쓰지 않는다. `--apply`는 timestamp `.bak` 백업 뒤 기록한다. `last_liq_asof` 기본값은 None이고, 직전 체결일을 출력하며 `--set-last-asof`로 지정할 수 있다.

### 테스트

- `test_liquidation_days_asof`: 같은 market_asof 세 번 확정 시 경과일 1회 · KR만 as-of 진행 시 KR만 +1 · 293490.KQ 예약 매도는 미증가 · 18일→첫 확정 19 뒤 같은 as-of 재호출은 분할 유지 · 재편입 시 last_liq_asof 리셋 · 옛 JSON 로드.
- `test_repair_liquidation_days`: dry-run 미기록 · apply 백업·기록 · 소형 종목 클램프.

### 문서

- README · OPERATOR_MANUAL · HARNESS_RULES · `.cursorrules` · TODO · `app.py`를 v6.1.6에 맞춤. 같은 날 재확정은 분할 경과일을 올리지 않는다고 운용 매뉴얼에 적음.

## [Unreleased]

### 정리

- `run_daily_batch.py`: v6.0.11에서 스냅샷 `R_1M`이 native Close 21행 비율로 바뀐 뒤 남은 미사용 `returns_pct` import 제거. 동작·SemVer 불변.

### 문서

- **MD→코드 전수 정합 (v6.0.8+)**: README에서 레거시 Radar(가속보드·RV맵·탐색 UI)·활성 FMS 재보정
  절차·IRP 유니버스 서술을 제거하고 4탭 콕핏·HTS 6슬롯·`run_daily_batch`·ops_performance·continuity로 교체.
- `docs/OPERATOR_MANUAL.md`: 1차 업로드 “4파일” → **6파일**(0621·0655·0632·9453·8570·9380).
- `docs/README_BATCH.md`: 일일 배치/`state/` 출력 기준으로 재작성 (IRP·`scan_results_*` 제거).
- `docs/README.md` · `CONTRIBUTING.md` · `DEPLOYMENT.md` · `scripts/README.md`: 삭제된
  `FMS_RECALIBRATION_WORKFLOW` 링크·`watchlist_irp` 커밋 규칙·IRP 유니버스 재생성 문구 정리.
- `.cursorrules` · `HARNESS_RULES.md`: `run_scan_batch` deprecated · 재보정 문서 삭제 반영 (SemVer 미범프).

## [6.1.5] - 2026-12-25

### 추가

- **확정 취소**: 「2-b. 지시서 최종 확정」에서 이미 확정된 날에는 **`[확정 취소 (다시 검토)]`** 가 보인다. 누르면 `audit/inputs/<날짜>/runN/portfolio_state_pre.json`을 `state/portfolio_state.json`에 그대로 되돌리고, 기존 audit run 파일은 지우지 않는다. `state/ops_performance/YYYY-MM.jsonl`에는 원래 `commit` 줄을 남긴 채 `event="commit_cancel"` · `cancelled_run_id` 한 줄을 붙인다. 세션은 `committed=False`, `verify_result=None`, `plan_seq`+1, `checked_ids=[]`가 되고 `rejected_tickers`는 유지한다. 이어서 복원된 원장과 현재(또는 디스크의 1차) HTS로 `dry_run=True` 미리보기를 다시 만든다. 후보 패널이 다시 펼쳐지고 「지시서 최종 확정」이 켜지며, 다음 확정은 `next_run_id`로 다음 run을 받는다. 이행 검증 항목이 있거나 `portfolio_state_pre.json`이 없으면(다른 PC 연속성 복원 등) 버튼을 잠그고 짧은 안내를 보여 준다.
- **Skip 후보 유지**: Skip하면 해당 종목은 `HUMAN_REJECTED`가 되어 기존 후보 목록에서 빠지지만, 세션 `rejected_tickers`에 있으면 패널 아래에 취소선 **「종목명 · 거부됨」** 으로 남고 Skip은 켜진 채로 둔다. 차트는 접힌 **「차트 다시 보기」** 에 넣는다. Skip을 끄면 `rejected_tickers`에서 빼고 dry-run을 다시 돌려 원래 후보와 차순위 대체를 복원한다. 후보가 모두 Skip되어도 패널은 남는다. 후보 가격은 v6.1.4와 같이 세션 패널 캐시를 재사용한다.

### 테스트

- `test_commit_cancel`: 원장 바이트 복원 · audit 유지 · `commit_cancel` append · 세션 uncommit/plan_seq/checked_ids/rejected_tickers · 검증 결과·pre 스냅샷 없음 가드.
- `test_candidate_skip_panel`: Skip 뒤 거부 행 표시 · 전부 Skip해도 패널 · Skip 해제 시 원래 후보 복원.
- `test_ops_performance`: `commit_cancel` 행이 기존 reader/export를 깨지 않음.
- `test_app_v6_smoke`: v6.1.5 · 확정 취소 버튼 · 거부됨 행.

### 문서

- README · OPERATOR_MANUAL · HARNESS_RULES · `.cursorrules` · TODO · `app.py`를 v6.1.5에 맞춤. 확정 취소 조건과 Skip 뒤 거부 행이 남는다고 운용 매뉴얼에 적음.

## [6.1.4] - 2026-12-25

### 수정

- **후보 차트 배치 캐시**: 「2. 신규 · 재편입 후보 심사」가 종목마다 `build_prices_krw_from_symbols`를 호출하던 경로를, Tab 2와 같은 `_cached_portfolio_prices_krw`(6시간 메모리 캐시) 한 번 호출로 바꿨다. 루프 안에서는 `cand_prices[cand]`만 자른다. Skip으로 후보 집합이 줄어도 세션에 쌓아 둔 패널에서 이미 받은 종목을 다시 받지 않는다.
- **지시서 체크박스 1회 렌더**: `_render_checklist_block`의 `st.checkbox`에 `on_change`를 붙여, 스크립트가 다시 돌기 전에 `checked_ids`를 저장한다. 클릭마다 `st.rerun()`으로 전체 스크립트가 두 번 돌던 경로를 제거했다. 위젯 키 `chk_{plan_seq}_{item_id}`, F5 체크 유지, 새 정합 시 체크 해제는 그대로다.
- **확정 뒤 후보 패널**: `committed`이면 「2. 신규 · 재편입 후보 심사 (확정됨 — 펼쳐서 보기)」를 접힌 expander로 두고 Skip을 잠근다. Streamlit expander는 접혀 있어도 본문을 실행하고, 펼치기는 서버 재실행이 아니라서 차트 생성 자체는 캐시 히트로 유지한다. `@st.fragment`는 `requirements.txt`의 `streamlit>=1.28.0`과 세션 동기화 위험 때문에 넣지 않았다.

### 테스트

- `test_app_v6_smoke`: v6.1.4 · 후보 구간이 종목별 uncached `build_prices_krw_from_symbols`를 호출하지 않고 `_cached_portfolio_prices_krw`를 쓰는지 · 체크박스가 `on_change` 콜백을 쓰는지.

### 문서

- README · OPERATOR_MANUAL · HARNESS_RULES · `.cursorrules` · TODO · `app.py`를 v6.1.4에 맞춤. 확정 뒤 후보 심사는 접힌 패널이고, 지시서 체크는 한 번의 화면 갱신으로 저장된다고 운용 매뉴얼에 적음.

## [6.1.3] - 2026-12-23

### 수정

- **같은 날 오후 재정합 체크리스트**: 아침 정합 뒤 지시서에서 체크한 예약 매도(예: `293490.KQ` 8주)가, 오후 새 HTS CSV로 다시 정합해도 같은 종목·같은 주수가 나오면 체크된 채로 남던 문제를 고친다. 세션에 `plan_seq`를 두고, `[정합 및 지시 분석 실행]`이 새 `execution_plan`을 만들 때마다 세대를 올리며 `checked_ids`를 비운다. 체크박스 키는 `chk_{plan_seq}_{item_id}`라 이전 라운드의 Streamlit 위젯 상태가 새 라운드로 넘어가지 않는다. `checklist_item_id` 형식은 그대로다.
- **F5·확정 재렌더 유지**: 브라우저 새로고침(`_rehydrate_preview_from_disk`)과 「2-b. 지시서 최종 확정」 뒤 재렌더는 `plan_seq`를 올리지 않고, 진행 중인 라운드의 체크를 유지한다. 옛 세션 JSON에 `plan_seq`가 없으면 0으로 읽는다.
- **후보 Skip**: 「2. 신규·재편입 후보 심사」 Skip은 세대를 올리지 않는다. 새 계획에 남은 항목의 체크는 유지하고, 계획에서 빠진 항목의 `checked_ids`와 남은 `chk_*` 키만 지운다.

### 테스트

- `test_session_store`: 같은 종목·8주 `SCHEDULED_LIQ` 체크 후 bump → `checked_ids` 비움 · `chk_1_...` vs `chk_2_...` · 같은 `plan_seq` 저장/로드 유지 · 옛 JSON `plan_seq`=0.
- `test_app_v6_smoke`: v6.1.3 · 재정합만 bump · F5/확정은 bump 없음 · Skip은 영향 항목만 무효화.

### 문서

- README · OPERATOR_MANUAL · HARNESS_RULES · `.cursorrules` · TODO · `app.py`를 v6.1.3에 맞춤. 새 정합은 이전 체크를 지우고, F5는 현재 라운드 체크를 유지한다고 운용 매뉴얼에 적음.

## [6.1.2] - 2026-12-22

### 수정

- **외화 자동 RP 가용현금**: 영업일 16:00~다음 영업일 01:00에 미래에셋이 USD 현금을 `외화예탁금 자동매수형(RP)(USD)`로 자동매수하면, 그 구간의 0655 D+2 추정현금성자산에서 해당 금액이 빠질 수 있다. 0621의 자동매수형 RP(`자동매수형` 이름 또는 `USDRP*` 코드) 평가금액을 `auto_rp_cash_krw`로 합산해 `available_cash_krw = 0655 + auto_rp_cash_krw`로 둔다. 01:00 자동매도 뒤 행이 없거나 평가가 0이면 기존 0655-only와 같다. 일반 수동 외화RP·외화채권·USD 통화행·2563은 계속 제외한다. 가용현금이 부족해 보여 매수가 막히거나 `SELL_FORCE`가 나가던 경로를 막는다.
- 콕핏 「1. HTS 1차 업로드 & 정합」 요약은 `auto_rp_cash_krw > 0`일 때만 `(외화자동RP +N원 포함)`을 붙인다.

### 테스트

- `test_hts_parser`: USDRP838 포함, 행 없음/평가 0, 수동 외화RP·채권·USD·2563 제외.
- `test_app_v6_smoke`: v6.1.2 · 요약 문구.

### 문서

- README · OPERATOR_MANUAL · HARNESS_RULES · `.cursorrules` · TODO · `app.py`를 v6.1.2에 맞춤.

## [6.1.1] - 2026-12-21

### 수정

- **P1-2 결정 스냅샷 raw Close**: `run_daily_batch.build_snapshot_frame`의 `MED3`/`EMA20`/`EMA50`(및 같은 시계열의 `EMA200`)을 OHLC raw Close로 계산한다. FMS 스코어링은 Adj Close를 유지한다. 스냅샷 `Close`/`Low`는 raw다. Adj Close와 raw Close가 갈라지는 날에도 트레일·Group 1은 raw Close 단위를 쓴다. OHLC Close가 없을 때만 기존 native Adj 패널로 MED3/EMA 스케일을 유지하고, 스냅샷 `Close`는 NaN이다.
- **P1-1 / P1-4 동작 유지**: MED3는 당일 완료 종가를 포함한다(감시주문은 다음 세션용). 원장 `entry_date`는 콕핏 초기화일이라 매수일 필터를 적용하지 않는다. 콕핏 정합 `prior_snapshot`은 None이다. 연결하면 부분 매도를 트레일 체결로 오인할 수 있고, 야간 체결은 0621 정합이 처리한다.

### 테스트

- `test_snapshot_native_currency` · `test_daily_batch_offline` · `test_live_btm_parity`: Adj Close와 raw Close가 갈라져도 MED3/EMA20/EMA50이 raw Close인지.
- `test_app_v6_smoke`: v6.1.1.

### 문서

- README · OPERATOR_MANUAL · HARNESS_RULES · `.cursorrules` · TODO · `app.py`를 v6.1.1에 맞춤. P1-1/P1-4 운용 주석을 `app.py`와 운용 매뉴얼에 기록.

## [6.1.0] - 2026-12-21

### 변경

- **T2 트레일 재무장 (BackTestMomentum v2.1.0)**: 첫 트레일 발화는 v6.0.12와 동일하다.
  확인된 부분 체결에서 그날 쓴 HWM을 `PositionState.prev_hwm`에 저장하고 HWM을 그날 MED3로
  리셋한다. 비무장 동안 HWM은 MED3를 계속 추적한다. 재무장은 `MED3 > prev_hwm`
  (같으면 안 됨) **그리고** `MED3 >= avg_price * 1.10`. 재발화 시 `prev_hwm`은 그날
  발화 HWM으로 바뀐다. `trailing_sold`는 트레일 이후에도 True라서 추가매수는 전량 청산
  전까지 막힌다. 감시주문 등록은 `trailing_armed and shares > 0`이며 `trailing_sold`가
  아니어도 재무장 포지션은 REGISTER 할 수 있다. 전량 청산은 `prev_hwm`과 트레일 상태를
  지운다. `prev_hwm`이 없는 옛 `trailing_sold` 원장은 현재 HWM으로 채우지 않고 전량
  청산 전까지 잠근다. 옛 JSON은 `prev_hwm` 누락 시 None으로 로드한다.
- P1-1 MED3 시점, P1-2 Adj vs raw, P1-3 당일 하드스톱 슬롯 반환, P1-4 `prior_snapshot`은
  유지한다. 연속성 ZIP 형식·포함 파일은 그대로다.

### 테스트

- `tests/unit/test_t2_trailing_rearm.py`: 첫 발화·`prev_hwm`·동일 MED3 비재무장·돌파 재무장·
  비무장 HWM 추적·추가매수 잠금·재무장 감시주문·`prev_hwm` 없는 잠금·옛 JSON 로드·전량 청산.
- `tests/contract/test_live_btm_parity.py`: T2 계약(첫 발화, 재무장 감시, 잠금, 하드스톱 슬롯).
- `test_state_reconciler`: 확인 체결 시 `prev_hwm` 저장.
- `test_app_v6_smoke`: v6.1.0.

### 문서

- README · OPERATOR_MANUAL · HARNESS_RULES · `.cursorrules` · TODO를 v6.1.0 T2 재무장에 맞춤.

## [6.0.12] - 2026-12-20

### 수정

- **9380 USD 감시가**: `hts_parser.normalize_number`가 카이로스 `이하조건`의 `USD 17.8500` 형식을
  숫자로 읽는다. `₩`·`$`·천 단위 공백 등 기존 KRW/기호 형식은 그대로다. 같은 파서를 쓰는
  2차 이행 검증과 다음 정합에서, 감시가·주수가 맞는 주문은 `MISMATCH`/`MODIFY`가 되지 않는다.

### 테스트

- `test_hts_parser`: `USD 17.8500` · `KRW` 접두 · 9380 USD `이하조건` 파싱.
- `test_order_planner_and_verifier`: USD 감시가 파싱 뒤 `AUTO_ORDER_OK`, 다음 정합에서 `MODIFY` 없음.
- `test_app_v6_smoke`: v6.0.12.

## [6.0.11] - 2026-12-20

### 수정

- **VOO 지수 게이트 FX 1회**: KRW 패널의 VOO에 USD/KRW를 다시 곱하지 않는다. `102110.KS`는 기존 KRW 시계열을 유지한다.
- **OHLC 결측 Close**: US OHLC Close가 없으면 `Close`를 KRW 종가로 바꾸지 않고 NaN으로 둔다. 하드스톱과 Group 1은 해당 종목을 건너뛴다.
- **R_1M**: native Close 21행 비율. KRW 패널·FX 경로 수익을 쓰지 않는다.
- **빈 당일 breadth**: 오늘 유니버스·breadth 점수가 비면 이력 마지막 행을 재사용하지 않고 `BRAKE_ZERO`.
- **US 0621 FX 결측**: implied FX가 없거나 0 이하이면 USD 명목을 `cost_basis_krw`에 넣지 않고 `us_missing_fx` 경고를 남긴다.

### 테스트

- `tests/contract/test_live_btm_parity.py`: VOO FX 1회, OHLC 결측 Close·하드스톱·G1, native R_1M, 빈 당일 breadth, US 0621 FX 결측.
- `test_app_v6_smoke`: v6.0.11.

## [6.0.10] - 2026-12-20

### 수정

- **미국 스냅샷 통화 정합**: `run_daily_batch.build_snapshot_frame`의 `MED3`/`EMA20`/`EMA50`/`EMA200`을
  OHLC `Close`/`Low`와 같은 native 가격 패널에서 계산한다. FMS·Tradeable 입력과 `Close_KRW`/`FX_to_KRW`는
  기존 KRW 패널을 유지한다. OHLC가 없으면 `Close`를 KRW 종가로 대체하는 기존 폴백은 그대로다.
  트레일 무장·발동·Group 1 비교는 스냅샷 통화가 맞춰진 뒤 native 단위로 동작한다.
  `trailing_sold` 재무장 정책은 변경하지 않는다.

### 테스트

- `test_snapshot_native_currency`: 미국 픽스처 `avg_price=100`, `Close=102`, `Low=99`, `FX=1350`,
  `Close_KRW=137700`에서 MED3/EMA가 USD 스케일인지, 정상 상승이 오무장·오발동·Group 1이 아닌지, KR 동작이 유지되는지.
- `test_daily_batch_offline`: 오프라인 배치 US `MED3` native · `Close_KRW` 유지.
- `test_app_v6_smoke`: v6.0.10.

## [6.0.9] - 2026-12-17

### 수정

- **2차 이행 검증 1차 잔고**: 지시 확정 뒤에도 아침 0621·0655를 `preview_parse`로 복원한다.
  확정 시 아침 보유 주수를 세션·원장에 남기고, 1차를 못 구하면 2차 잔고로 대체하지 않고 검증을 중단한다.
  매도는 주수 감소를 먼저 보고, 감소가 없을 때만 열린 매도 예약을 본다. 체크박스는 판정에 쓰지 않는다.
- **후보 심사 차트 기간·종목명**: 신규·재편입 후보 차트의 가격 로드와 차트 창을
  포트폴리오 세부 기본과 같은 `DEFAULT_CHART_PERIOD`(3M)로 맞춘다. 헤더는
  `이름 (티커)`, 캡션은 `티커 · 이름`, 호버는 포트폴리오 세부와 같은
  `display_name_for_symbol`을 쓴다. 후보 패널에 기간 셀렉트는 추가하지 않는다.

### 테스트

- `test_order_planner_and_verifier`: 장중 일부 매도 · 금액 슬라이스 · 전량 매도 ·
  1차 부재 시 `resolve_verify_pre_parse`.
- `test_session_store` / `test_ops_performance`: `pre_holdings` 라운드트립.
- `test_charts_smoke`: `slice_prices_for_period(..., "3M")` 63봉.
- `test_pack_ops_continuity`: 세션·성과 원장 JSON의 `pre_holdings`가 ZIP에 포함.
- `test_app_v6_smoke`: 후보 3M·종목명 · 2차 검증 1차 잔고 중단 문구 · v6.0.9.

## [6.0.8] - 2026-12-15

### 수정

- **세부 종목 selectbox 이중 초기화 경고**: `detail_selectbox`에 `index=`와
  `st.session_state[DETAIL_SELECT_KEY]`를 동시에 넣어 Streamlit이 내던
  dual-init 경고를 제거. 선택은 session_state만 사용 (`index=` 생략).

### 테스트

- `test_app_v6_smoke`: `index=detail_idx` 부재 · `key=DETAIL_SELECT_KEY` · v6.0.8.

## [6.0.7] - 2026-12-15

### 수정

- **세부 종목 내비 Streamlit 오류**: v6.0.6에서 셀렉트를 버튼 앞으로 옮긴 뒤 ▲/▼/⏬가
  위젯 생성 후 `st.session_state.detail_selectbox`를 수정해
  `StreamlitAPIException`이 나던 회귀를 수정. 내비는 `on_click` 콜백으로
  위젯 인스턴스화 **이전**에 상태를 갱신 (`detail_nav_symbol` + `_on_detail_nav`).

### 테스트

- `test_detail_view_atom`: `detail_nav_symbol` prev/next/end · 빈 옵션 · 알 수 없는 action.
- `test_app_v6_smoke`: `on_click=_on_detail_nav` · 버튼 본문에서 `DETAIL_SELECT_KEY` 직접 대입 금지 · v6.0.7.

## [6.0.6] - 2026-12-15

### 수정

- **세부 종목 컨트롤 정렬**: `세부 종목` 제목을 행 위로 분리하고, 셀렉트와 ▲/▼/⏬를
  한 줄에 배치 (`label_visibility="collapsed"` + `columns(..., vertical_alignment="bottom")`).
  셀렉트 라벨이 위쪽을 차지해 버튼과 세로로 어긋나던 문제를 해소.

### 테스트

- `test_app_v6_smoke`: collapsed label · bottom vertical_alignment · v6.0.6 문자열.

## [6.0.5] - 2026-12-15

### 수정

- **보유 비교 · 세부 (포트폴리오 탭)**: v5 구성에 가깝게 UX 복원.
  - 비교 차트: 수평 레전드가 플롯을 덮지 않도록 시리즈 수에 비례한 상단 여백 +
    표시명 레전드(호버는 `이름 (티커)`).
  - 세부 종목: FMS 내림차순 정렬, 셀렉트 라벨 `[01] 이름 (티커)`, ▲/▼/⏬ 내비,
    보유 전체 공유 y-range(유한 FMS), DetailViewAtom 세션 캐시.
  - 가격 패널 `@st.cache_data`로 티커 전환 시 재다운로드 생략.
  - 기본 차트 기간 **3M** (기존 6M).

### 테스트

- `test_charts_smoke` (레전드 여백 · FMS 정렬 · 옵션 라벨 · 기본 3M) ·
  `test_app_v6_smoke` 포트폴리오 탭 계약 문자열.

## [6.0.4] - 2026-12-15

### 수정

- **HTS 슬롯 오탐**: 실제 Kairos **0632** 수출본은 `거래소=KRX`·`주문실행기간`을 갖고
  종목코드가 없어도 **국내 예약**이다. 기존 검증기는 bare `거래소` 컬럼을 해외(9453)
  전용으로 취급해 오차단했다. 거래소 **셀 값**·KR/US 전용 헤더로 분리.
- **빈 9380**: 해외 자동주문 헤더만 있는 CSV(`거래소`, `종목코드`)를 8570과 동점으로
  오차단하지 않도록 헤더 지문 보강.

### 테스트

- Kairos 형태 fixture: `0632_reserve_kr_kairos` · `9453_reserve_us_kairos` ·
  `9380_auto_us_kairos_empty` · `8570_auto_kr_kairos` + `test_hts_slot_validate` 회귀.

## [6.0.3] - 2026-12-15

### 수정

- **HTS 업로드 슬롯 검증**: 1차·2차 업로드에서 잘못된 슬롯/유사 파일(0632↔9453,
  8570↔9380 등)을 fail-closed로 차단 (`strategy/hts_slot_validate.py`).
- **예약 CSV (0632/9453)**: Kairos `주문실행기간`(종료일)·`최종주문일`/`예약실행일`/
  `주문일자` 우선, 접수·등록일 후순위; 당일 실행 창의 정상 예약은 open(재지시 억제),
  과거 실행 창은 open 아님 (`reservation_net` asof).
- **매수 게이트 재개**: 의사결정은 배치 레짐의 live gate만 사용 — 세션에 남은
  `BRAKE_ZERO`로 매수가 멈춘 채로 남지 않음.

### 테스트

- `test_hts_slot_validate` · 예약일/취소/과거일 · `test_buy_gate_resumes_after_prolonged_brake_zero`.

## [6.0.2] - 2026-12-15

### 추가

- **운용 성과 원장** (`strategy/ops_performance.py`): 지시 확정·이행 검증 시
  `state/ops_performance/YYYY-MM.jsonl`에 append-only lean 기록
  (현금/슬롯, 게이트, 지시 사유·주문, FMS/Tradeable 패널, verify 결과, 배치 메타).
  Gemini 등 외부 분석용. `audit/`(PII)와 분리.
- **분석 ZIP 다운로드** (탭 「배치 · 연속성」): 기간 선택 → `pack_ops_performance_range`
  로 해당 JSONL을 하나의 ZIP으로 받음 (빈 달 조용히 스킵).
- Continuity: `CONTINUITY_GLOBS`에 `state/ops_performance/*.jsonl` 등록.
- 테스트: `test_ops_performance` · `test_pack_ops_continuity` 라운드트립 확장.

### 문서

- `HARNESS_RULES.md` Ops-state field guidance · `OPERATOR_MANUAL` · `DEPLOYMENT`.

## [6.0.1] - 2026-12-15

### 수정

- **연속성 복원 후 0621·0655 안내**: ops handoff ZIP이 `state/uploads`를 제외하는 것은
  의도(PII). 복원 직후 `[정합 및 지시 분석 실행]`의 필수 오류·2-b 경고를
  「재업로드 필요」와 「오늘 저장본으로 재실행 가능」으로 분기 (`ui/hts_upload_gate.py`).
- **콕핏 탭**: 상단 상태 메트릭은 유지하고, `[배치 강제 실행]`·운용 스냅샷/복원을
  새 탭 **「배치 · 연속성」** 으로 이동 (4탭).

### 문서

- `docs/OPERATOR_MANUAL.md` · `docs/DEPLOYMENT.md`: 탭 위치·복원 후 HTS 재업로드 절차 반영.

## [6.0.0] - 2026-12-13

### 추가 (정식 릴리스 · Phase 3-4)

- **`docs/OPERATOR_MANUAL.md`**: 매일 06:30/08:30/장중·저녁 기계적 운용 절차서(한글).
- 리허설 안정화: Kairos 0655 wide(D+2×추정현금성자산) · 0621 `종목번호`/`보유량` 파서,
  배치 LinAlg 격리 채점·브레드스 resume, 지시서 **코드(이름)** 이중 표기·가격 일반 숫자,
  소액 청산 주수 환산 문구, 새로고침 후 확정 버튼 복원, 검증기 `sold 0.0` 오판 수정.
- BTM 교차 감사 CLI: `src.logic` import · `PositionStatus` 정합.

### 추가 (Phase 3-3, rc에서 승격)

- **`app.py` 3탭 실행 콕핏**: 오늘의 실행 · 포트폴리오 현황 · 이력/감사/설정.
  레거시 가속보드·RV맵·모멘텀표·Finviz 탐색 UI 제거.
- **`ui/charts.py`**: Rebased 비교 · 세부(MED3/EMA) · Drawdown Plotly 빌더 (Streamlit 비의존).
- **`ui/session_store.py`**: `state/sessions/<date>.json` 체크리스트·거부·확정 복원.
- **`strategy/audit_report.py`**: 이행률 · 슬리피지 bp(20bp 경보) · 게이트/소수 무결성 ·
  `INTENDED_OVERRIDE` / `ENGINE_DRIFT` 패리티 분류.
- **`scripts/audit_live_vs_backtest.py`**: BTM `ChampionStrategyEngine` 교차 감사 CLI.
- 테스트: `test_charts_smoke` · `test_session_store` · `test_audit_report` ·
  `test_audit_live_vs_backtest` · `test_app_v6_smoke`.

## [6.0.0-dev] - 2026-12-13 (Phase 3-1 · 3-2)

### 추가 (Phase 3-2)

- **`strategy/models.py`**: `PositionState` / `PortfolioState` / `OrderIntent` / `ExecutionPlan` /
  `HtsParseResult` / reason codes · `BUY_PRICE_CAP_SLACK_KRW`.
- **`strategy/hts_parser.py`**: Mirae Kairos 6 CSV (0621/0655/8570/9380/0632/9453), cp949→utf-8,
  소수·채권/RP ignore, D+2 현금·equity 조립.
- **`strategy/state_reconciler.py`**: 물리 잔고 ↔ ledger (init / vanish / HWM / missed trailing).
- **`strategy/decision_engine.py`**: BTM Steps 1–5 순수 일일 의사결정 (hard stop · trail ·
  FMS trend · +90k · force G1/G2 · 20d liq · reject cascade). 디스크 미기록.
- **`strategy/order_planner.py` / `verifier.py`**: 4블록 실행계획 · KRX tick · 8570/9380
  REGISTER/MODIFY/DELETE · 2nd-upload 검증 상태.
- **`strategy/audit_logger.py`**: Layer-1 `audit/inputs/<date>/runN/` (SHA-256, 불변) ·
  Layer-2 `audit/traces/<date>_runN.jsonl` append-only.
- 픽스처/테스트: `tests/fixtures/hts/` · `test_hts_parser` · `test_state_reconciler` ·
  `test_v2_decision_engine` · `test_order_planner_and_verifier` · `test_audit_logger`.

### 추가 (Phase 3-1)

- **`strategy/` 순수 패키지**: `ChampionRules` (v2.0.0), `completed_bars` (KST 장중봉 절단),
  `regime` (breadth_trend + 지수 SMA 게이트, BackTestMomentum 경계 일치).
- **`run_daily_batch.py`**: US+KR 일일 배치, 보유 티커 합집합, completed-bars 가드,
  전 종목 스냅샷(`Tradeable=False` 보존), `state/breadth_history.csv` 공백 백필
  (패널 유효 거래일만; 휴장 빈 행 금지), 레짐 JSON · parquet · `latest_meta.json`.
- 계약/단위: `test_no_network_in_strategy`, `test_completed_bars`, `test_v2_regime`,
  `test_daily_batch_offline`.

### 제거

- **`calibration/`** · `calibration_utils.py` · 루트 `fms_recalib_*` · `docs/FMS_RECALIBRATION_WORKFLOW.md`
  및 calibration 전용 단위 테스트.
- **IRP 모드**: `watchlist_irp.csv`, `korean_etf_univers.csv`, 계좌 모드 IRP UI/배치 분기.

### 변경

- `run_scan_batch.py` → `run_daily_batch` thin deprecation wrapper; `run_batch_manual.bat` 단일 호출.
- `.gitignore`: `state/`, `audit/`.
- `hongkong_universe.csv`는 디스크·SOURCE.json 동기화용으로 유지; 일일 배치/전략 런타임은 `.HK` 제외.
- FMS SSOT (`core/fms*`, `indicators`, `tradeability`, `universe_policy`) 및 KR/HK 정책 CSV **무수정**.

### 검증

- `python -m pytest -q` 통과 · `check_momentum_sync.py --strict-fms` → IN SYNC.

## [5.3.0] - 2026-12-07

### 제거 (실전 안정판 정리)

- **모멘텀 테이블 `적립/편출` 컬럼 제거**: UI 전용 액션 라벨 기능 전체 삭제 (`app.py` 표 컬럼·도움말 문단).
- **상수·함수 제거**: `config.FMS_ACTION_CUT_{HIGH,MID,EXIT}` · `FMS_ACTION_LABEL_{HIGH,MID}`,
  `adapters.ui_data_bundle`의 `MOMENTUM_ACTION_COL` · `FMS_ACTION_*` · `classify_fms_action` · `build_fms_action_series` ·
  `format_detail_view_caption` · `_as_bool_tradeable`.
- **세부보기 캡션 복원**: `종목코드 · 종목명` 형식 (FMS·적립/편출 표시 없음; `st.caption(f"**{atom.symbol}** · {atom.display_name}")`).

### 변경

- `momentum_table_column_order`: 액션 분기만 제거. 순서는 `Symbol` → `FMS` → 영향도순 피처 → `ΔFMS_1D`/`ΔFMS_5D` → `Tradeable` → `Filter_Status` → 나머지 정렬.
- `symbols_for_detail_chart_scale` docstring 중립화 (동작 불변: 유한 FMS 기준, `Tradeable` 제외 금지).
- 데드코드: `app.py` 미사용 import `save_watchlist` 제거, placeholder 없는 FMS 도움말 문자열의 `f` 접두사 제거.

### 유지 (변경 없음)

- 레버리지/인버스 정책 (`core/universe_policy.py`) · 감사 하네스 · 리포트 하네스 · KRX 스냅샷 · 국내/홍콩/미국 유니버스 CSV.
- FMS 수식·`Tradeable`/`Filter_Status` 분리·스캔 저장/로드(`tradeable_only`)·골든 순위.

### 검증 하네스

- `tests/unit/test_momentum_table_action.py` 삭제 → 보존 대상 2건을 `tests/unit/test_ui_table_and_scale.py`로 이동
  (`test_detail_chart_scale_includes_not_tradeable_finite_fms`, `test_momentum_table_column_order_exact`).
- `tests/unit/test_detail_view_atom.py`: 캡션 테스트(`test_format_detail_view_caption_includes_fms_and_action`) 및 미사용 import 제거.
- 검증: 전체 pytest 364 passed / 1 skipped · `harness.run_fms_snapshot` 골든 순위 불변 ·
  `harness.report_universe_leveraged_inverse` 위반 0건 · app/batch import 해석 OK (하네스 모듈 미로드).

## [5.2.2] - 2026-12-06

### 변경

- **모멘텀 테이블 `적립/편출` 적립 금액 상향**: 기존 20만 구간 → **30만**, 기존 30만 구간 → **50만**.
  FMS 컷(7.5 / 4.5 / 0.75)과 분류 우선순위는 불변.
- **상수 명명 변경 (금액 비포함)**: 금액은 이후 바뀔 수 있으므로 구간을 순위로 명명.
  - `config.FMS_ACTION_CUT_300K` → `FMS_ACTION_CUT_HIGH` (7.5), `FMS_ACTION_CUT_200K` → `FMS_ACTION_CUT_MID` (4.5)
  - 금액 라벨 단일 출처: `config.FMS_ACTION_LABEL_HIGH = "50만"`, `FMS_ACTION_LABEL_MID = "30만"`
  - `adapters.ui_data_bundle.FMS_ACTION_300K/200K` → `FMS_ACTION_HIGH/MID` (config 라벨 참조)
  - `classify_fms_action` / `build_fms_action_series` 키워드 `cut_300k/cut_200k` → `cut_high/cut_mid`
  - `app.py` 도움말은 config 값을 f-string으로 참조.

### 검증 하네스

- `tests/unit/test_momentum_table_action.py` (라벨 config 출처·kwarg 오버라이드·경계), `tests/unit/test_detail_view_atom.py`.
- v5.2.1 감사 스크립트를 하네스로 자산화: `harness/audit_backtest_buys_leveraged_inverse.py` (LIVE, BackTestMomentum
  스냅샷 읽기 전용, 3 workers + 백오프, `--cache-json`) + `tests/unit/test_audit_backtest_buys.py` (순수 헬퍼 오프라인).

## [5.2.1] - 2026-12-06

### 수정

- **미국 레버리지/인버스 큐레이션 누락 보완**: BackTestMomentum 과거 백테스트(스냅샷 1,209개,
  `events.new_buys` 미국 티커 955개)를 감사해 정책이 놓친 L&I 3개를 `CURATED_US_LEVERAGED_INVERSE`에 추가.
  `screened_universe.csv`는 `Symbol`만 있어 이름 규칙이 적용되지 않으므로 curated 누락이 곧 편입이었다.
  - `CHAU` — Direxion Daily CSI 300 China A Share Bull 2X Shares (ETF, Trading--Leveraged Equity) · international/country
  - `CWEB` — Direxion Daily CSI China Internet Bull 2X Shares (ETF, Trading--Leveraged Equity) · international/country
  - `SJB` — ProShares Short High Yield (ETF, Trading--Inverse Debt) · rates
- 감사 방법: yfinance `quoteType`/`longName`/`category`(Morningstar) 조회 → ETF 54개 중 정책 통과(미차단) 24개는
  전부 1배 상품(ARKK, QQQ, TLT, UNG 등; `Trading--*` 카테고리 0건). 조회 불가 6개(BLD, CCRN, FARM, ITRM, JHG, SEM)는
  모두 일반 주식. 추가 누락 없음.

### 검증 하네스

- `tests/unit/test_leveraged_inverse_policy.py`: 큐레이션 파라미터에 3개 추가, 이름 규칙 교차 확인,
  일반 주식 유사 티커(INVH, LEVI, GPRO, PROK, FLEX, IMAX) 오탐 방지 케이스 확장.
- `core/universe_policy.py`의 시그니처·근거 계층·규칙 불변 (frozenset 추가만). 편출 컷 0.75·KRX 스냅샷·KR/HK CSV 불변.

## [5.2.0] - 2026-12-06

### 변경

- **레버리지/인버스 ETF 전면 제외 (미국·한국·홍콩)**: 롱숏·곱버스 포함. 정책 SSOT
  `core/universe_policy.py` (`is_leveraged_or_inverse_etf` / `filter_leveraged_or_inverse`).
  구 `universe_utils.is_leveraged_or_inverse_etf` 휴리스틱은 삭제 (호출처 없음; 로더는
  `universe_utils._exclude_leveraged_inverse`로 정책 데이터를 주입). 근거 계층(먼저 일치 우선):
  KRX `추적배수`≠`일반` → HKEX L&I 코드대(7200–7399 / 7500–7599 / 7700–7799 / 87200–87399)
  → 미국 curated/스냅샷 티커 → 한글 키워드(레버리지·인버스·곱버스·숏·N배) → 펀드 문맥 영문 규칙
  (Finviz `Industry == 'Exchange Traded Fund'` 등 `is_fund is not False`일 때만).
- `CURATED_US_LEVERAGED_INVERSE`에 과거 상장폐지 대표 L&I 포함 (TVIX, XIV, ZIV, UGAZ, DGAZ, GASL, GASX, JDST,
  UWTI, DWTI 등; BackTestMomentum 과거 구간 이식 대비). VXX/VIXY는 1배 변동성 ETN/ETF로 제외하지 않음.
- 로더 방어 필터: `load_universe_file`(FREE US/KR/HK + IRP) · `load_korean_universe`, Finviz 갱신 4단계.
- **`적립/편출` 편출 컷**: `config.FMS_ACTION_CUT_EXIT` 1.5 → **0.75** (컷 7.5/4.5/0.75).

### 수정

- 구 휴리스틱 오탐 제거: `PRO`/`INV`/`LEV` 부분문자열(Properties/Products/Procter/Progressive …),
  `\d+X` 패턴의 KRX 영숫자 코드(`0112X0.KS` 등) 오차단.

### 추가

- `policy_data/krx_etf_tracking_multiple.csv` (컬럼 `Symbol,Name,TrackingLabel,MarketScope,AsOf`) +
  `core/krx_universe.py`, `scripts/build_krx_etf_tracking_multiple.py`,
  `scripts/build_korean_etf_universes_from_krx.py` (KRX [13104] CSV 입력).
- 국내 ETF 유니버스 재생성: `korean_etf_univers.csv`(IRP) 955→1090행, `korean_universe.csv`
  862→933행 (주식 350행 보존; 국내 인버스 16 + 롱숏 2 + 폐지 22 제거, 과거 수동 제외 9개 재포함).

### 검증 하네스

- `tests/unit/test_leveraged_inverse_policy.py`, `tests/unit/test_universe_loader_leveraged_inverse.py`,
  `tests/contract/test_universe_csv_no_leveraged_inverse.py`, `tests/unit/test_momentum_table_action.py`(0.75 경계)
- `harness/report_universe_leveraged_inverse.py`: 유니버스 CSV 오프라인 제외 리포트 (`--demo` 엣지 케이스; 위반 시 exit 1)
- FMS 수식·골든 순위 불변 (`python -m harness.run_fms_snapshot` 동일 출력)
- 출처: HKEX 증권 번호 대역(SCAP), KRX [13104] ETF 추적배수, Morningstar 카테고리, Finviz Industry.
- 참고: yfinance 0.2.65에는 `ETFQuery`가 없고 `FundQuery`는 뮤추얼펀드만 반환해, 미국 Morningstar 스냅샷
  (`policy_data/us_leveraged_inverse_etfs.csv`)은 미생성 (`scripts/build_us_leveraged_inverse_snapshot.py`는
  `ETFQuery` 지원 버전에서만 동작, 아니면 exit 2). 로더는 파일 존재 시에만 사용 (fail-open), 현재는 curated 목록만 적용.

## [5.1.3] - 2026-12-05

### 추가

- **세부 보기 캡션**: 종목코드·종목명 옆에 `FMS`와 `적립/편출` 상태 표시
  (`format_detail_view_caption`, atom의 `fms_row` 기준).

### 검증 하네스

- `test_detail_view_atom.test_format_detail_view_caption_includes_fms_and_action`

## [5.1.2] - 2026-12-05

### 수정

- **세부보기 공유 y-range**: `Tradeable=False`(적립중단) 종목을 스케일에서 빼던
  잔존 `-999` 대체를 제거. 유한 FMS면 Rebased/Drawdown 공통 스케일에 포함
  (`symbols_for_detail_chart_scale`).

### 검증 하네스

- `test_momentum_table_action.test_detail_chart_scale_includes_not_tradeable_finite_fms`
- work-plan: `docs/work-plans/2026-12-05-detail-chart-scale-tradeable.md`

## [5.1.1] - 2026-12-05

### 추가

- **모멘텀 테이블 `적립/편출` 컬럼**: 순수 FMS(+Tradeable)로 `30만` / `20만` /
  `적립중단` / `편출` 표시. `FMS` 바로 다음(2번째) 컬럼.
- 임계치 `config.FMS_ACTION_CUT_{300K,200K,EXIT}` (7.5 / 4.5 / 1.5); 분류 헬퍼는
  `adapters/ui_data_bundle.classify_fms_action` (반올림 전 FMS 기준).
- `Tradeable=False`이고 FMS≥exit 컷이면 `적립중단` (고FMS 실격 종목 오편출 방지).

### 검증 하네스

- `tests/unit/test_momentum_table_action.py` — 경계값 · Tradeable · 컬럼 순서
- work-plan: `docs/work-plans/2026-12-05-momentum-table-action.md`

### 문서

- `docs/README_BATCH.md`: v5.1 Tradeable 저장 필터 · watchlist 제외 집합 정책 동기화
- `docs/README.md` work-plans 포인터 · `FMS_RECALIBRATION_WORKFLOW` Tradeable 경계 문구

## [5.1.0] - 2026-12-05

### 변경

- **FMS / 거래적합성 분리**: 거래적합성 실격 시 `FMS = -999` 덮어쓰기를 폐기.
  `FMS`는 항상 순수 `alive_pullback` 절대 점수. 신규 컬럼 `Tradeable` (bool) +
  기존 `Filter_Status`로 신규 매수·배치 후보 적합 여부만 표현.
- **배치 저장/로드**: `save_scan_results` / `load_latest_scan_results`에
  `tradeable_only=True`(기본) — `FMS >= threshold` AND `Tradeable == True`.
  CSV `Tradeable` NaN은 fail-closed(`False`). 구 CSV는 `Filter_Status`/`FMS!=-999` 폴백.
- **배치 watchlist**: 실격 종목을 관심종목에서 빼 스캔 대상으로 재유입시키던 로직 제거.
  관심종목 전체가 스캔 제외 집합으로 유지.
- **ΔFMS**: `d1`/`d5` 스냅샷은 `ohlc_data=None`으로 순수 FMS만 계산 (tradeability 중복 생략).
- `alive_pullback` 수식·동결 파라미터·TR/MED3 임계값은 **불변**.

### 검증 하네스

- `test_fms_scoring`: CRASHY `Tradeable=False` · 순수 FMS 유한 · OHLC 유무 FMS 동일
- `test_fms_alive_pullback_production`: `disqualified_symbols` no-op
- `test_scan_results_tradeable_filter`: save/load 격리 · NaN fail-closed · 구 CSV 폴백
- `test_batch_ui_fms_paths` / `harness.compare_batch_ui_fms`: Tradeable 일치
- work-plan: `docs/work-plans/2026-12-05-decouple-fms-tradeable.md`

## [5.0.15] - 2026-11-16

### 변경

- **반복적 하방리스크 기준**: 종가 **SMA5**(5일 평균) → **MED3**(3일 종가 중앙값).
  `(low / MED3(close)_t) - 1 < -7%` × ≥4일/20d → FMS=-999 (shift 없음).
  치명적 변동성(TR) 규칙·alive_pullback FMS 수식은 불변.
- **MED3 SSOT**: `core.indicators.rolling_close_median` — 거래적합성 + 세부보기 차트 공유.
  디버그 필드 `sma5` → `med3`, 실격 문구 `MED3대비`.

### 검증 하네스

- `test_tradeability` / `test_tradeability_debug_info`: MED3 −10%×4 실격 · −6%×4 통과 · `med3` 필드
- `test_fms_scoring`: CRASHY→-999 · 골든 순위 유지
- `test_detail_chart_med3` / `test_indicators`: core≡adapters re-export
- work-plan: `docs/work-plans/2026-11-16-tradeability-med3-downside.md`

## [5.0.14] - 2026-11-16

### 변경

- **세부 보기 차트 추세선**: Rebased(100) 오버레이 `5일 MA`(5거래일 단순이동평균) →
  **MED3**(3일 종가 중앙값, `rolling(3).median()`). 표시명·호버·변수명(`med3`) 동기화.
  UI 차트 전용; production FMS(`alive_pullback`)·거래적합성 SMA5 하방리스크는 당시 불변
  (하방리스크 MED3 전환은 v5.0.15).

### 검증 하네스

- **신규 UI**: `adapters/ui_data_bundle.rolling_close_median` + `tests/unit/test_detail_chart_med3.py`
  (3일 중앙값 · leading NaN · SMA5 mean과 비동일)
- **FMS/필터 회귀(공식 변경 없음)**: `test_fms_scoring` · `test_tradeability` ·
  `test_tradeability_debug_info` · `test_detail_view_atom`
- work-plan: `docs/work-plans/2026-11-16-detail-med3-overlay.md`

## [5.0.13] - 2026-10-19

### 수정

- **FREE 배치 유니버스 갱신 0건**: Finviz 스크리너가 `table.screener_table` / `#pageSelect` 대신
  `div.fv-table` 그리드를 쓰면서 `finviz_screener_view_resilient`가 페이지 수 0으로
  빈 프레임을 반환하고, `update_universe_file`이 「스크리닝 결과가 비어있습니다」로 종료했다.
  필터 조건은 그대로이며 같은 조건의 실측 총건수는 약 470개였다.
- 총건수는 `.fv-table_toolbar-count`의 `#1 / N Total` (레거시 `.count-text` 유지).
  `pageSelect`가 없으면 `ceil(N / 20)`. 행은 `.fv-table_row`에서 읽고 티커는 `data-ticker`.
  컬럼명은 기존 Overview와 같다 (`Change %` → `Change`, 숫자 열은 `number_covert`).
  레거시 `screener_table` 페이지는 기존 `overview._parse_table` 경로를 유지한다.
- UI 조회·관심종목 추가·시세는 Finviz HTML을 읽지 않는다 (배치 결과 CSV · yfinance).
  수동 실측 `scripts/analyze_prefilter_impact.py --sample`만 라이브러리 `screener_view`를
  쓰고 있어 같은 그리드 파서로 교체했다. 건수 조회는 `parse_finviz_total_count`를 공유한다.

### 검증 하네스

- `tests/unit/test_finviz_screener_pagination.py`: toolbar 총건수 · pageSelect 없는 페이지 수 ·
  그리드 2페이지 결합 · `data-ticker` · `Price`/`Change` 타입 · 레거시 partial fallback
- work-plan: `docs/work-plans/2026-10-19-finviz-screener-grid.md`

## [5.0.12] - 2026-10-05

### 변경

- **반복적 하방리스크 기준**: SMA20(전일·`shift(1)`) → **SMA5(최신 가용 Close, shift 없음)**.
  `(low / SMA5(close)_t) - 1 < -7%` 인 날이 최근 20거래일 중 **≥ 4일**이면 실격(FMS=-999).
  패널에 당일 Close가 있으면 당일 포함, 없으면 마지막 가용일까지(장중/마감 분기 없음).
  치명적 변동성(63일 TR/prev_close > 30%) 규칙은 불변.
- **디버그 상세**: 하방 실격일 필드 `sma20_prev` → `sma5`.

### 검증 하네스

- `test_tradeability` / `test_tradeability_debug_info`: SMA5 계약 · mild(-6%) 미실격 · `sma5` 필드
- `test_fms_scoring`: CRASHY → -999 · 골든 순위 유지
- work-plan: `docs/work-plans/2026-10-05-tradeability-sma5-downside.md`

## [5.0.11] - 2026-10-05

### 변경

- **반복적 하방리스크 기준**: `(low / prev_close) - 1 < -7%` →
  `(low / SMA20(close)_{t-1}) - 1 < -7%` (전일까지의 종가 단순이동평균).
  최근 20거래일 중 **≥ 4일**이면 실격(FMS=-999)은 동일.
  치명적 변동성(63일 TR/prev_close > 30%) 규칙은 불변.
- **디버그 상세**: 하방 실격일 필드 `prev_close` → `sma20_prev` (기준값과 일치).

### 검증 하네스

- `test_tradeability` / `test_tradeability_debug_info`: SMA20_prev 계약 +
  prev_close-only 경계(급상승 경로에서 하방 실격 없음)
- `test_fms_scoring`: CRASHY → -999 · 골든 순위 유지
- work-plan: `docs/work-plans/2026-10-05-tradeability-sma20-downside.md`
- `python -m pytest tests/unit/test_tradeability.py tests/unit/test_tradeability_debug_info.py tests/unit/test_fms_scoring.py`

## [5.0.10] - 2026-09-22

### 제거

- **NAIVE_KELLY_20D 전면 제거**: `core.indicators.naive_kelly` · 모멘텀 테이블 컬럼 ·
  사이드바 정렬 옵션 · 관련 테스트(`test_naive_kelly.py`). FMS/`alive_pullback`·기타 표 컬럼 불변.

### 검증 하네스

- `test_fms_scoring`: `NAIVE_KELLY_20D` 부재 assert · FMS 골든 순위 유지
- `python -m pytest`

## [5.0.9] - 2026-09-22

### 변경

- **정렬 기본값 복원**: 사이드바 정렬 기준 기본을 다시 **FMS(현재)** 로 두고,
  선택 순서를 `FMS(현재)` → `나이브 켈리(20D)` → ΔFMS → 1M으로 조정.
  `momentum_now_and_delta` 기본 인덱스 정렬도 FMS 내림차순으로 복원.

## [5.0.8] - 2026-09-22

### 변경

- **모멘텀 테이블 (v5.0.7 병합)**: 표 전용 `R_1W` / append `R_4M` / `R_YTD` 제거.
  `NAIVE_KELLY_20D` = mean/var(20d daily returns); 기본 정렬·컬럼 순서
  `FMS` → 켈리 → alive_pullback 영향도순. Kelly는 FMS 입력이 아님.
- **관심종목 재평가 UI 제거**: 미사용 제거 제안 패널 + 앱 전용
  `get_button_states` / `calculate_fms_for_batch` 래퍼 삭제.
  배치 CLI·하네스의 `analysis_utils.calculate_fms_for_batch`는 유지.
- **도구 및 도움말**: 「데이터 캐시 초기화」를 FMS 도움말 **위**로 이동.
- **Dead code**: 소비자 없는 `core.indicators.ytd_return` 및 YTD min-period(252d) 요구 제거.

### 검증 하네스

- `tests/unit/test_naive_kelly.py` — mean/var · 영분산 · 단기 · native as-of
- `test_fms_scoring` / `test_fms_cash_like_gate` — FMS 골든은 값 기준; 기본 정렬=켈리
- 전체 `python -m pytest` · `app.py` / `run_scan_batch.py` import 스모크
- work-plan: `docs/work-plans/2026-09-22-momentum-table-naive-kelly-ui.md`

## [5.0.7] - 2026-09-22

> 동일 세션에서 v5.0.8로 흡수됨. 상세는 [5.0.8] 참고.

## [5.0.6] - 2026-08-13

### 수정

- **최근 IPO가 「데이터 부족」으로 UI 탈락**: LBRX·VIA(2025-09 상장, Yahoo ~11개월)를
  관심종목에 넣으면 경고 후 보드에서 사라짐. 다운로드 실패가 아니라
  `harmonize_calendar`가 **유니온 2y 달력 길이** 대비 non-NaN 비율을 재서
  coverage≈0.46 < 0.5로 제외한 것 (v5.0.5 ITGR 캐시 period 이슈와 별개).
- coverage 분모를 컬럼 native span `[first_valid, last_valid]`로 변경.
  상장 전 leading NaN·다른 시장 trailing NaN은 분모에서 제외. all-NaN은 계속 드롭.

### 검증 하네스

- `tests/unit/test_native_asof_calendar.py` — 2y 피어 + 230d IPO 유지 · 피어 FMS 불변 · all-NaN 드롭
- `tests/unit/test_batch_ui_fms_paths.py` — UI/배치 경로 모두 late-listing 유지
- 전체 `python -m pytest`
- work-plan: `docs/work-plans/2026-08-13-ipo-native-span-coverage.md`

## [5.0.5] - 2026-08-08

### 수정

- **배치 1y 캐시 HIT → UI 2y 요청 불일치**: 배치 write-through는 `period=1y`인데
  UI `calculate_minimum_data_period`는 `2y`를 요청. date-only HIT가 짧은 시계열을
  그대로 쓰면, 이미 2y인 관심종목과 concat 시 leading NaN으로 coverage&lt;0.5 →
  「데이터 부족으로 표시되지 않습니다」(예: ITGR).
- `cache_covers_request`: 저장된 period/바 수가 요청 period보다 짧으면 **period miss**
  로 full 재다운로드 (warm probe 생략).

### 검증 하네스

- `tests/unit/test_price_cache_freshness.py` — period rank/bar floor · 1y→2y refresh
- UI: ITGR를 1y 캐시 상태로 두고 관심종목 로드 → 경고 없이 가속보드/비교차트 표시,
  캐시 period `2y`/501 bars로 승격

## [5.0.4] - 2026-08-08

### 수정

- **배치 캐시 probe 과호출**: `CachingMarketDataAdapter`가 매 요청마다 전 심볼에
  5d probe를 수행해 Yahoo 호출이 약 2~4배(가격 probe+full + OHLC probe+full)로
  늘어, 유니버스 앞쪽 **미국 청크가 레이트 리밋에 먼저 실패**하고 뒤쪽 한국/홍콩만
  남는 부작용 (신규 종목 탐색에 USA 없음).
- **cold path는 probe 생략**: 디스크에 없는 심볼은 바로 full period 다운로드.
  probe는 **이미 캐시된(warm) 심볼만** 대상으로 함.

### 검증 하네스

- `tests/unit/test_price_cache_freshness.py` — cold path probe=0 · warm HIT
- `python -m harness.smoke_multi_market_batch` — LIVE USA+KOR+HKG
- `python -m harness.smoke_usa_first_batch` — LIVE USA-선행 중규모 배치
- 로컬 운영형 FREE 풀 배치 + UI 신규탐색에서 USA 복구 확인
- work-plan: `docs/work-plans/2026-08-08-cache-probe-warm-only.md`

## [5.0.3] - 2026-08-08

### 추가

- **세부보기 DetailViewAtom**: 티커·표시명·가격 시계열·FMS 행을 원자 객체로 결합.
  라벨/차트가 어긋나면 fail-closed(에러 배너, 차트 미표시).
- **UI 세션 번들 메모**: 동일 패널 지문에서 `momentum_now_and_delta` 재계산 생략
  (세부보기 종목 전환 체감 지연 완화).
- **공유 디스크 캐시** (`cache/market_data/`): 배치·UI가
  `CachingMarketDataAdapter` + last-bar probe로 HIT/MISS 판정.
  같은 calendar date면 HIT(장중 미세 갱신 무시); probe 실패 시 캐시 유지(stale HIT).

### 변경

- `app.py` `download_prices` / `download_ohlc_prices` / `download_fx` → 캐시 어댑터 위임
  (`@st.cache_data` TTL 6h 유지).
- `calculate_fms_for_batch` 기본 `market_data` = 캐싱 YFinance 어댑터(write-through).
- 캐시 초기화 버튼: Streamlit + 세션 번들/Atom + 디스크 캐시 동시 삭제.

### 검증 하네스

- `tests/unit/test_ui_panel_fingerprint.py`
- `tests/unit/test_detail_view_atom.py`
- `tests/unit/test_price_cache_freshness.py`
- 전체 `python -m pytest`

## [5.0.2] - 2026-08-07

### 수정

- **다국가 캘린더 trailing ffill 오염**: `harmonize_calendar`가 공통 B-day로 전 컬럼을
  연장 ffill하면서, 다른 시장만 열린 날에 가짜 평봉이 생기고 `SEG_*` 창이 밀리던 문제
  (ITGR: UI FMS ≈10.24 vs 배치 ≈5.15).
- **종목별 native as-of**: reindex/ffill 전 컬럼 `last_valid_index`를 저장하고, 그 날짜
  **이후는 NaN 복원**. 시장/classify 분기 없음 — US·KR·HK·JPN·향후 시장 대칭.
- `returns_pct` / `last_vol_annualized` / `ytd_return`도 패널 전역 `iloc[-1]` 대신
  컬럼별 last valid에서 평가.
- `harmonize_calendar` / `align_bday_ffill` SSOT를 `core/indicators.py`로 이동;
  `analysis_utils`·`app.py`는 re-export/import.

### 검증 하네스

- `tests/unit/test_native_asof_calendar.py` — KR선행·US선행·3시장(HK) clip + FMS 불변
- `tests/unit/test_indicators.py` — native-asof `returns_pct` · core≡analysis_utils 셔임
- `tests/unit/test_batch_ui_fms_paths.py` — trailing as-of 보존 + 경로 FMS 일치
- 푸시 전: `python -m pytest` · `python -m harness.run_fms_snapshot` · app/batch import 스모크

## [5.0.1] - 2026-08-05

### 변경

- **배치 CLI**: v4.7 “관심종목 reference ≥2 아니면 relative-FMS 중단” 게이트 제거.
  v5.0 절대 `alive_pullback`에서는 reference가 점수에 쓰이지 않으므로, 관심종목이
  비어 있어도 유니버스 스캔을 계속한다 (관심종목은 스캔 제외·거래적합성 걸러내기용).
- **운영 수용**: v5.0 FMS 추가 잔차/재피팅 라운드·배치↔UI 패널 경로 강제 통일·사전필터
  변경은 보류 (명시적 pain 발생 시에만 재개).

### 검증 하네스

- `harness/compare_batch_ui_fms.py` — 동일 시점(동일·mirror-io 다운로드)에서
  UI(coverage=0.5) vs 배치(coverage=0.9) 패널 경로의 dFMS 실측
  - LIVE 24종(미·한·홍·일): max|d|≈0.01–0.014, 순위상관 1.0, `|d|≥0.1` = 0
  - 오프라인: 정렬 패널 bit-identical; coverage 0.5 vs 0.9 심볼 드롭 계약
- `tests/unit/test_batch_ui_fms_paths.py` — 경로 빌더·coverage 계약 (네트워크 없음)
- `docs/README_BATCH.md` — v5.0 절대 FMS 동작으로 동기화
- 푸시 전: `python -m pytest` · `python -m harness.compare_batch_ui_fms --offline` ·
  app/batch import 스모크

## [5.0.0] - 2026-08-02

### 변경

- **FMS 원점 재피팅 production 승격**: 정답셋 `cal_fms_20260730_190637`(n=147, 3M)에서
  NL 규칙 → 비중첩 SEG_* / 잔차 피처 → 비선형 family MC 경쟁으로 고른
  **`alive_pullback`** 수식을 production SSOT로 승격
- 관심종목 상대 Z-score / 현금성 양의 보너스 게이트는 production 경로에서 제거
  (절대 경로 점수; `R_3M` softplus 바닥 + `STALE_AFTER_RUN` / jump-share 패널티)
- `STALE_AFTER_RUN`은 최근 수익이 약할 때만 적용되어 중간 조정 후 회복 경로를 과도 감점하지 않음
- 거래적합성 필터 `FMS=-999` 유지
- 레거시 sparse-linear + cash gate는 `score_legacy_sparse_fms_features`로 하네스 보존
- 잔차 차트 스크립트를 symbol-gap CSV 스키마와 호환되도록 수정

### 검증 하네스

- `tests/unit/test_nonlinear_mc_features.py` — SEG_* · MID_DIP · STALE 게이트 · family 등록
- `tests/unit/test_fms_alive_pullback_production.py` — 동결 파라미터 · calibration/core 수식 parity · `-999`
- `tests/unit/test_fms_scoring.py` — 골든 순위 · reference 불변(절대 점수)
- `tests/unit/test_fms_cash_like_gate.py` — **레거시** sparse+gate 회귀
- `tests/unit/test_market_data_port.py` — 배치 reference 불변
- CLI: `python -m calibration.fms_recalib_plot_residuals`
- 전체 `tests/unit` + `tests/contract` pytest 통과

## [4.7.0] - 2026-07-30

### 변경

- **FMS 상대평가 의미 복원**: 10축 가중치는 유지하고 Z-score 기준을 고정 development 통계에서
  현재 계좌모드 관심종목의 median/mean/std로 변경
- 앱은 현재 관심종목끼리 비교; 배치는 신규 후보를 현재 계좌 관심종목 reference와 비교
- reference 미지정 시 target panel을 자기 reference로 사용
- self-reference 재평가는 outer chunk별 normalization을 금지하고 전체 watchlist를 한 기준으로 사용
- 신규 탐색은 유효 관심종목 reference가 2개 미만이면 중단
- 유효 reference가 2개 미만이거나 표준편차가 0인 축은 상대 정보가 없으므로 기여도 0
- 현금성 양의 보너스 게이트와 거래적합성 `FMS=-999`는 유지
- `FMS ≥ 0` 의미를 고정 절대 기준에서 “현재 관심종목 대비 상대 우위”로 변경

### 검증 하네스

- reference panel 변경 시 FMS 변경, 미지정 시 자기 reference와 동일
- 축별 자기-reference ungated 기여 평균 0, zero-variance 축 기여 0
- 배치 `FixtureAdapter`와 직접 scorer parity, feature-frame/snapshot parity 유지
- 80종 패널: 양수 42 / 음수 38, Spearman 0.8917 → 0.8933
- 전체 pytest 및 수동 snapshot/cash-gate 하네스
- 푸시 전 정리: cash fixture 생성기 → `scripts/fixtures/`; 손상된 `scan_results/.gitkeep`
  복구; production docstring·하네스 README·SSOT 문서 동기화

## [4.6.1] - 2026-07-30

### 수정

- **현금성 ETF FMS 과대평가**: v4.6.0이 저수익·초저변동·고R² 경로에 무위험형 품질 보너스를 과도하게 부여하던 문제
  - `cash_like_strength = low_return(R_3M) × ultra_low_vol(Vol20_Ann) × high_smooth(R2_3M)`
  - `R_3M`을 제외한 품질 축의 **양의 기여분만** `(1 - strength)`로 축소 (감점·`R_3M` 항 불변)
  - 경계: R_3M 1%~5%, Vol20_Ann 0.5%~3%, R2_3M 0.95~0.99 (`smoothstep`)
  - SSOT: `core/fms_features.py` (`cash_like_strength`, `production_axis_contributions`)

### 검증 하네스

- `tests/unit/test_fms_cash_like_gate.py` — 현금성 억제 · 장기채/주식 불변 · 경계 연속성 · 골든 순위
- `tests/fixtures/cash_like_paths_prices_krw.csv` + 생성기
- `harness/compare_cash_like_gate.py` — old/new 기여분·영향 비교
- 80종 캘리브레이션 패널: FMS bit-identical (Spearman/inversion 불변)
- 푸시 전: `python -m pytest` · `python -m harness.run_fms_snapshot`

## [4.6.0] - 2026-07-29

### 변경

- 최신 완료 재보정 세션 하나를 `saved_at` 기준으로 선택하고 manifest/hash/audit split 고정
- production FMS를 benchmark로만 사용하며 0점에서 sparse/GAM/제한 상호작용 후보 피팅
- nested holdout·bootstrap·LOO·review label variants와 잔차 차트 검토 추가
- one-standard-error 규칙으로 선택한 10개 축 sparse-linear 모델을 production으로 승격
- 승인 fit의 median/mean/std 고정 정규화와 Z-score ±4 clip으로 peer-set 구성 변화에 대한 점수 안정성 확보
- `core/fms_features.py` 순수 feature/scorer를 앱·배치·feature-frame 공용 SSOT로 연결
- 기존 거래적합성 필터의 `FMS=-999` 및 ΔFMS 경로 유지
- 재보정 워크플로우·README·HARNESS_RULES·TODO·좌측 도움말을 v4.6.0 수식에 맞게 동기화
- 푸시 전 정리: unreachable legacy `_mom_snapshot` 본문·미사용 peer 가중치·미사용 zscore 헬퍼 제거,
  app 중복 지표 헬퍼 정리, `DEFAULT_FMS_THRESHOLD=0.0`을 배치 저장 임계값에 연결,
  LIVE 상대순위 점검을 `harness/check_relative_ranks.py`로 이동, 승격 증거 파일 tracked / legacy incremental JSON gitignore

### 검증 하네스

- `tests/unit/test_fms_scoring.py` — 골든 순위 · `-999` · **reference_panel 불변**
- `tests/unit/test_fms_features.py` / `test_fms_recalib_parity.py` / `test_calibration_session.py`
- legacy 회귀 유지: `test_fms_recent_continuation` / `test_fms_params` / `test_fms_vol_tune_params`
- 수동: `python -m harness.run_fms_snapshot` · `python -m harness.check_relative_ranks`
- 푸시 전: `python -m pytest` · app/batch import 스모크

## [4.5.1] - 2026-07-29

### 변경

- **FMS 최근 우상향 가중 튜닝** (계단식 상승 후 평탄 vs 꾸준한 1M 우상향)
  - `r1_bad` 면제: R_1M>30%라도 `R_10D>0` AND `EMA20_SLOPE_10D>0`이면 이벤트 급등 감점 제외
  - 조건부 R_1M quality R²: 하드컷 0.85 → **0.80 중심 smoothstep** (`_r1_quality_weight`)
  - `w_recent` +25% (0.183→0.229), `w_ema_shape` +15% (0.388→0.446); R_3M/R_4M/vol/dd 가중 유지
  - SSOT 헬퍼: `_r1_conditional_series` — feature-frame + `_mom_snapshot` 동시 적용
  - UI: 좌측 [도구 및 도움말] FMS 설명 — soft quality / continuation 면제 / 단기 연속 축 반영

### 검증 하네스

- `tests/unit/test_fms_recent_continuation.py` — soft quality / continuation exemption / stale vs recent 순위
- 기존 골든 순위 `TREND_UP > MILD_UP > FLAT > CRASHY(-999)` 유지
- 푸시 전: `python -m pytest` · `python -m harness.run_fms_snapshot` · app/batch import 스모크

## [4.5.0] - 2026-07-28

### 추가

- **FREE 모드 홍콩 유니버스**: `hongkong_universe.csv` (HSI·HSCEI·HSTECH 구성종목 합집합, 108종, 수동 관리)
  - `load_universe_file(FREE)` = screened_universe + korean_universe + hongkong_universe
  - IRP 모드는 변경 없음 (국내상장 ETF만)
- **홍콩 KRW 환산 경로**: `classify` `.HK → HKG`; `HKDKRW = USDKRW / HKDUSD` (`HKD=X`)
  - `build_prices_krw` / 배치 FMS / `MarketDataPort.get_fx()` 4-tuple FX 일관 적용
- **Finviz 페이지네이션 복원력**: `finviz_screener_view_resilient()` — 페이지별 타임아웃·재시도·부분 결과 fallback
  - 마지막 페이지(54/55) hang 회귀 방지; `update_universe_file` 경로 교체
- **배치 CLI**: `--skip-universe-update` (개발·재스캔용; Finviz 갱신 생략)
- **유니버스 재생성 스크립트**: `scripts/build_hk_universe_from_indices.py` (LIVE; 운영 미import)

### 검증 하네스

- `tests/unit/test_hk_classify.py` — `.HK → HKG`
- `tests/unit/test_hk_fx_conversion.py` — HKD→KRW FX 경로
- `tests/unit/test_hk_universe_loader.py` — FREE 병합 / IRP 제외
- `tests/unit/test_finviz_screener_pagination.py` — Finviz 재시도·partial fallback
- `tests/unit/test_market_data_port.py` — 4-tuple FX 계약
- `tests/contract/test_prefilter_not_stricter_than_local.py` — `finviz_screener_view_resilient` 사용 계약

## [4.4.9] - 2026-07-27

### 수정

- **음수 Adj Close 글리치로 FMS 폭증 방지** (`381560.KS` 등): Yahoo가 장기간 음수 Adj Close 후
  정상 가격으로 점프하는 티커에서 EMA50이 오염되어 `AboveEMA50`·FMS가 수십~백 단위로 폭증하던
  문제를 수정. 스코어링 진입점에서 비양수 가격을 NaN 마스킹 (`mask_non_positive_prices`)
- 회귀 테스트: `test_negative_adj_close_history_does_not_inflate_fms`, `test_mask_non_positive_prices_*`
- 진단 스크립트: `harness/diagnose_fms_outlier.py` (LIVE 수동 점검)

## [4.4.8] - 2026-07-20

### 변경

- **세부보기 Drawdown y축 통일**: 상단 Rebased 100 차트와 동일하게, 선택 기간 기준 관심종목 전체
  Drawdown(%) 최소·최대로 하단 그래프 y-range 고정 (FMS=-999 종목은 스케일 계산 제외)
- **UI**: 좌측 [도구 및 도움말] `관심종목 초기화` 버튼 제거 (실수 초기화 방지)
- **운영 데이터 커밋 SSOT**: `watchlist_free.csv` / `watchlist_irp.csv` / `screened_universe.csv`는
  코드 전용 커밋에서도 **항상 포함** (`.cursorrules`, `HARNESS_RULES.md`, `CONTRIBUTING.md`)

## [4.4.7] - 2026-07-20

### 변경

- **FMS 장기 수익률 6M→4M**
  - `R_6M`(126d) → `R_4M`(84d); params `w_r4` / `gate_r4_w` / `level_r4_hi`
  - 게이트 중심·quality·level: 복리 매핑 `(1+r)^(84/126)-1` (8%→≈5.26%, 50%→≈31.0%)
  - `gate_r4_w`: √t 노이즈 스케일 (`×√(84/126)`); `w_r4` 유지 (횡단면 Z 불변)
  - R² 창은 63d 유지 (`test_fms_horizon_map.py`)
- **사전필터 Quarter/Half Up**
  - Finviz 서버: `Quarter Up` + `Half Up` (구 Q+10%/H+20% 해제)
  - 로컬: `Perf Quarter > 0`, `Perf Half > 0` (서버·로컬·문서 일치)
  - **계약 하네스**: `test_prefilter_not_stricter_than_local` — 사전필터 exclusive floor ≤ 로컬
    (배치 early cut이 로컬보다 엄격해지는 회귀 차단; SSOT in `universe_utils`)
- 문서/UI/`config.FMS_FORMULA` / recalib 빌더·tune 스크립트 동기화

## [4.4.6] - 2026-07-20

### 변경

- **tune `fms_score` core 파라미터 주입형 통합**
  - `FmsScoreParams` / `production_fms_score_params()` — production 가중치·전이폭 SSOT
  - `score_fms_from_feature_frame(..., params=...)` — Mapping/dataclass 오버라이드 지원
  - `fms_recalib_tune_weights_and_transitions.fms_score` / `baseline_params` → core 위임 (공식 포크 삭제)
  - 계약 테스트 `tests/unit/test_fms_params.py` (default=production, 오버라이드 변화, tune 위임)

## [4.4.5] - 2026-07-18

### 변경

- **세부보기 selectbox 순정 복원**: v4.4.0에서 넣었던 검색 입력 자동 비움 CSS/JS 주입과
  `scripts/demo_focus_clear.py`를 제거. Streamlit 기본 selectbox 동작으로 되돌림
  (개선 방향은 사용 피드백 후 재결정)
- **푸시 전 정리**: 사전필터 실측 CSV → `scripts/fixtures/`; `core/fms` 내부 가중치/헬퍼
  중복 제거(모듈 상수 `_P_*` / `_smoothstep` / `_z_peer` 공유); 문서·하네스 §0을 v4.4.5로 동기화

## [4.4.4] - 2026-07-18

### 변경

- **리캘리브 공식 포크 제거**: `f_current` / `f_proposed` → `core.fms.score_fms_from_feature_frame`
  - production 참조-패널 공식의 feature→score 진입점을 `core/fms.py`에 공개
  - 계약 테스트 `tests/unit/test_fms_recalib_parity.py` (feature 스코어 = `compute_fms_snapshot` FMS)
  - tune 스크립트 baseline을 production(`f_current`)으로 고정; 파라미터 탐색용 `fms_score*`는 오프라인 전용으로 명시

## [4.4.3] - 2026-07-18

### 변경

- **`core/fms.py` 이전** (`_mom_snapshot`, `compute_fms_snapshot`, `momentum_now_and_delta`)
  - production FMS 단일 소스가 `core/fms.py`로 이동; `analysis_utils`는 identity re-export 셔임
  - 의존 헬퍼 `ytd_return` / `last_vol_annualized` → `core/indicators.py` 동반 이전
  - 기존 `test_fms_scoring.py` + 셔임 identity assert로 회귀 보호 (골든 순위·CRASHY -999 유지)

## [4.4.2] - 2026-07-18

### 변경

- **`core/tradeability.py` 이전** (`calculate_tradeability_filters`)
  - True Range 치명적 변동성 / 반복 하방리스크 / 고저가 0 대체 로직을 `core/`로 이동
  - `analysis_utils` re-export 셔임 유지; `get_filter_debug_info`는 과도기적으로 facade에 잔류
  - 단위 테스트 `tests/unit/test_tradeability.py` (CRASHY 실격, OHLC 부족, 짧은 시계열, TR/하방 엣지, 0 고저가, 셔임 identity)

## [4.4.1] - 2026-07-18

### 변경

- **`core/indicators.py` 이전** (`ema`, `returns_pct`, `r_squared_3m`)
  - 순수 지표 로직을 `core/`로 이동; `analysis_utils`는 동일 호출 가능하도록 re-export 셔임 유지
  - 단위 테스트 `tests/unit/test_indicators.py` (EMA / n-period return / R² 순위·짧은 시계열·log glitch / 셔임 identity)
- **사전 필터 유지 확정**: Finviz 현행 조건(Q+10/H+20 등) 유지 — 당분간 재론 없음

## [4.4.0] - 2026-07-17

### 추가

- **MarketDataPort / Adapter 경계 도입** (`adapters/market_data.py`)
  - `MarketDataPort` 프로토콜 + 프로덕션 `YFinanceAdapter` + 오프라인 `FixtureAdapter`
  - `calculate_fms_for_batch(..., market_data=port)` 주입 지원 — 다운로드/스코어 분리 (기본값은 기존과 동일한 YFinance 경로)
  - 계약 테스트 `tests/unit/test_market_data_port.py`: fixture 주입 배치가 직접 스코어링(`momentum_now_and_delta`)과 FMS 완전 일치, yfinance 미호출 강제
- **사전 필터 분석 도구** `scripts/analyze_prefilter_impact.py` (LIVE API, 수동 실행 전용)
  - Finviz 필터 조합별 유니버스 크기 + 경계 밴드 종목의 실측 FMS 분포 수집
- **세부보기 종목 selectbox 붙여넣기 UX 개선**
  - 드롭다운을 열면 기존 선택 텍스트가 자동으로 비워져 복사한 티커를 바로 붙여넣어 검색 가능
  - 빈 입력칸에서 Backspace 시 기존 라벨이 통째로 복원되는 BaseWeb 동작 차단
  - Streamlit(1.51) 공식 옵션 부재로 세부보기 selectbox에만 스코프 한정한 CSS/JS 주입으로 구현
    (다른 selectbox 영향 없음, 검증 데모: `scripts/demo_focus_clear.py`)

### 수정

- **배치 log RuntimeWarning 제거**: 음수/0 가격 글리치(Adj Close)가 `np.log`에 유입되어
  `invalid value encountered in log` 경고를 유발하던 문제 수정
  - `r_squared_3m`: 비양수 가격 비율을 NaN 마스킹 후 유효 지점만 회귀
  - `_mom_snapshot` / `fms_recalib_build_features`: EMA20 로그 회귀 입력 `replace(0, NaN)` → `where(> 0)`
  - 회귀 테스트: `test_non_positive_price_glitch_emits_no_log_warnings`

## [4.3.1] - 2026-07-16

### 수정

- **배치 스캔 복구 (Yahoo / Finviz)**
  - yfinance가 `YFRateLimitError`를 `shared._ERRORS`로 삼켜 재시도가 동작하지 않던 문제 수정 → 레이트리밋 감지·지수 백오프·청크 슬립·outer batching
  - Finviz Overview 티커 첫 글자 중복(`AAPL`→`AAAPL`, `OKTA`→`OOKTA`) 자동 정규화
  - Finviz `set_filter` 미적용으로 ~7k 전체 dump 후 약필터만 돌리던 문제 수정 (서버측 스크리닝 조건 적용)
  - Windows 배치 콘솔 UTF-8 설정 (`run_batch_manual.bat`)으로 cp949 `UnicodeEncodeError` 완화

### 추가

- `tests/unit/test_yf_rate_limit_retry.py`, `tests/unit/test_finviz_ticker_normalize.py`
- 배치 동작 문서 보강: delisted/`no data`는 정상 스킵, Adj Close=배당 반영 명시 (`docs/README_BATCH.md`)

### 확정

- **배당 정책:** 수익/FMS = Adj Close, 거래적합성 = raw High/Low/Close (`auto_adjust=True` 전환 안 함)

## [4.3.0] - 2026-07-16

### 추가

- **Harness Engineering 기반 검증 체계**
  - `HARNESS_RULES.md`: 관심사 분리·Mock 주입·TDD·FMS 단일 소스 원칙 (세션 시작 SSOT)
  - `TODO.md`, `docs/`(워크플로·배포·기여·배치·work-plans), `scripts/fixtures/`
  - `compute_fms_snapshot()`: DataFrame 주입형 공개 FMS 스냅샷 API (`analysis_utils`)
  - `tests/`: pytest 하네스 — 합성 KRW/OHLC fixture, 골든 순위, 거래적합성 `-999`, NaN, yfinance 미호출, `core/` 네트워크 계약
  - `harness/run_fms_snapshot.py`: fixture 기반 수동 FMS 테이블 러너
  - `scripts/fixtures/generate_synthetic_panel.py`: seed=42 합성 패널 재생성기
  - `core/` · `adapters/` · `calibration/` 패키지 스캐폴딩 (점진 마이그레이션용, 네트워크 re-export 없음)

### 변경

- 설명 문서 이동: `FMS_RECALIBRATION_WORKFLOW.md`, `DEPLOYMENT.md`, `CONTRIBUTING.md`, `README_BATCH.md` → `docs/`
- `.cursorrules`: 세션 시작 프로토콜 및 하네스 원칙·디렉터리 트리 갱신
- `requirements.txt`: `pytest>=7.4.0` 추가

### 정리

- 프로덕션(`app.py` / `run_scan_batch.py`)에 하네스 Mock·테스트 경로 비노출 유지
- `watchlist_utils` 주석 처리된 디버그 print 잔여물 제거
- `core/__init__.py`가 `analysis_utils`(yfinance)를 끌어오지 않도록 경계 분리

## [4.2.2] - 2026-04-05

### 추가

- **세부 보기 시계열**: Rebased(100) 기준 **5거래일 단순이동평균**선 표시(연한 회색 실선, 기존 EMA 색상 유지)

## [4.2.1] - 2026-03-31

### 수정

- **한국 종목 분류 확장**:
  - `.KQ`(코스닥) 심볼을 한국 종목(`KOR`)으로 분류하도록 앱/배치 공통 로직 정렬
- **한국 종목명 조회 우선순위 정리**:
  - 종목명 조회를 `symbol_names_cache.json`(캐시) 우선으로 적용
  - 캐시에 없고 한국 종목인 경우 `korean_universe.csv`, `korean_etf_univers.csv`에서 종목명 조회
  - 마지막 수단으로만 yfinance 호출 후 캐시에 저장
- **로컬 실행 동작 복원**:
  - `.streamlit/config.toml`에서 `server.headless=false`로 명시
  - `start.bat`의 백그라운드 실행/포트 대기/브라우저 강제 오픈 로직 제거, 포그라운드 `streamlit run` 방식으로 단순화

### 개선

- **한국 종목명 호환성 강화**:
  - CSV에 `.KS`만 있는 6자리 종목코드도 `.KQ` 별칭으로 함께 매핑해 코스닥 심볼 표시 누락을 완화

## [4.1.0] - 2026-03-11

### 변경

- **FMS 연속화 + 튜닝 고도화**:
  - R² 가산(0.7/0.9) 및 추세상승 게이트(5%/8%)의 계단식 불연속을 **smoothstep 전이**로 완화
  - “매끈함만으로 과대평가”를 줄이기 위해 R² 기여를 수익률 레벨에 **약하게 연동(연속형 램프)** 하도록 개선
  - Vol20 패널티 형태 튜닝: q=70% 분위수 이후 tail을 power=1.5로 적용
  - 가중치/전이폭을 정답셋 기준 **몬테카를로 튜닝**하여 설명력 지표 개선

### 개선

- **재보정 품질관리 강화**:
  - `fms_recalib_build_features.py`가 세션별 `fms_calibration_sessions/<session_id>__baseline_metrics.json`을 자동 저장
  - 정답셋이 바뀌면 지표 절대값은 의미가 없으므로, “이번 정답셋 내부”에서 current vs proposed 개선 여부만 판단하도록 워크플로우 문서 보강
- **재보정 도구 추가**:
  - `fms_recalib_tune_vol_penalty.py`, `fms_recalib_tune_weights_and_transitions.py` (튜닝용)
  - `fms_check_relative_ranks.py` (관심종목 상대순위 점검용)

## [4.0.1] - 2026-03-11

### 변경

- **FMS R² 추세상승 게이트**: 평평한 그래프(R_3M/R_6M 낮음)에서 R² 가산 억제
  - R²는 R_3M>5%, R_6M>8%일 때만 가산. 추세상승 없으면 매끄러운 평평한 그래프는 쓸모없음으로 보고 가산하지 않음
  - 검증: 역전 비율 0.2450→0.2440, Spearman ρ 0.6860→0.6891, pair_delta_error 22.63→22.50 개선

### 개선

- **FMS 검증 스크립트 단순화**: 수정 전(current) vs 수정 후(proposed)만 비교하도록 변경
  - `fms_recalib_evaluate_formulas.py`, `fms_recalib_rank_metrics.py`: old_linear/linear_v1/nonlinear_v1 히스토리 제거

## [4.0.0] - 2026-03-10

### 추가

- **새 FMS 비선형 전략 도입**:
  - 3M/6M 수익률, 3M R², EMA50 상대위치, 조건부 1M 수익률(건강한 추세에서의 가속)을 가산하고,
  - 최대 드로우다운, 20일 변동성, 이벤트성 1M 급등을 비선형 패널티로 감산하는 새로운 FMS 수식을 적용
- **FMS 재보정 기능 제품화**:
  - UI에서 A/B 그래프 비교로 정답 순서를 수집하는 “FMS 재보정” 섹션 추가
  - 스냅샷/세션/CLI 스크립트(`fms_recalib_build_features.py`, `fms_recalib_evaluate_formulas.py`, `fms_recalib_rank_metrics.py`) 기반 재보정 워크플로우 정식화

### 변경

- **FMS 설명력 개선**:
  - 기존 FMS 대비 순서쌍 역전 비율, Spearman 랭크 상관계수, 쌍별 순위차 오차 기준으로 정답셋을 더 잘 설명하도록 개선
- **세부 보기/비교 그래프 개선**:
  - 세부보기 및 FMS 재보정 A/B 비교용 가격 그래프를 Rebased 100 + 로그 스케일 + 관심종목 전체 기준 전역 고정 y축 범위로 변경

## [3.9.0] - 2025-12-14

### 추가

- **R² 기반 급등주 필터링**: FMS 공식에 3개월 로그 수익률의 결정계수(R²) 지표 추가
  - `r_squared_3m()` 함수 구현: `scipy.stats.linregress`를 사용한 R² 계산
  - 높은 R²: 안정적인 우상향 추세 (매끄러운 상승 곡선)
  - 낮은 R²: 횡보 후 급등, 계단식 급등 등 불안정한 패턴 (감점 처리)
- **scipy 의존성 추가**: R² 계산을 위한 `scipy>=1.10.0` 추가

### 변경

- **FMS 공식 전면 수정**: 급등주 필터링 강화를 위한 가중치 재조정
  - 기존: `FMS = 0.4×Z(1M수익률) + 0.3×Z(3M수익률) + 0.2×Z(EMA50상대위치) - 0.4×Z(20일변동성)`
  - 신규: `FMS = 0.2×Z(1M수익률) + 0.3×Z(3M수익률) + 0.3×Z(3M_R²) + 0.2×Z(EMA50상대위치) - 0.2×Z(20일변동성)`
  - 1M 수익률 가중치: 0.4 → 0.2 (감소)
  - 3M R² 가중치: 0.0 → 0.3 (신규 추가)
  - 변동성 페널티: -0.4 → -0.2 (완화)
- **R2_3M 컬럼 추가**: 모멘텀 테이블에 R² 값 표시 (소수점 3자리)

### 개선

- **급등주 필터링 정확도 향상**: R² 지표로 횡보 후 급등/계단식 급등 패턴 자동 감지
- **안정적 추세 종목 발굴**: 높은 R²를 가진 종목 우선 표시로 리스크 감소
- **문서 업데이트**: README.md, .cursorrules에 새로운 FMS 공식 및 R² 설명 추가

## [3.8.0] - 2025-12-09

### 추가

- **계좌 모드 지원**: 자유투자계좌(FREE)와 퇴직연금IRP(IRP) 모드 분리 지원
  - UI 사이드바 최상단에 계좌 모드 선택 라디오 버튼 추가
  - 모드 전환 시 자동으로 해당 모드의 관심종목 및 스캔 결과 로드
  - 모드별 독립적인 관심종목 파일 관리 (watchlist_free.csv, watchlist_irp.csv)
  - 기존 watchlist.csv 파일 자동 마이그레이션 (watchlist_free.csv로)
- **모드별 유니버스 스캔**:
  - FREE 모드: 미국(Finviz) + 한국(KOSPI200/KOSDAQ150/국내상장 ETF 전 종목)
  - IRP 모드: 국내상장 ETF 전 종목 (korean_etf_univers.csv)
- **모드별 배치 스캔**:
  - 배치 스캔 실행 시 현재 선택된 모드로 자동 실행
  - 모드별 스캔 결과 파일 저장 (scan_results_free_*.csv, scan_results_irp_*.csv)
  - 작업 스케줄러에서 파라미터 없이 실행 시 두 모드 모두 자동 실행
- **모드별 스캔 결과 관리**:
  - 모드별 최신 스캔 결과 파일 (latest_scan_results_free.csv, latest_scan_results_irp.csv)
  - UI에서 현재 모드에 맞는 스캔 결과만 표시

### 변경

- **watchlist_utils.py**: 모든 함수에 `mode` 파라미터 추가 (기본값: MODE_FREE)
- **universe_utils.py**: 유니버스 로드 및 스캔 결과 저장/로드 함수에 `mode` 파라미터 추가
- **run_scan_batch.py**: CLI 인자 `--mode` 추가 (기본값: FREE)
- **run_batch_manual.bat**: 모드 파라미터 전달 지원 및 파라미터 없이 실행 시 두 모드 모두 실행

### 개선

- **관심종목 자동 저장**: 추가/삭제 시 즉시 CSV 파일에 저장되도록 개선
- **하위 호환성**: 기존 watchlist.csv 파일 자동 마이그레이션으로 기존 사용자 영향 최소화
- **스캔 결과 파일 저장 위치 통일**: 모든 스캔 결과 파일이 `scan_results/` 디렉토리에만 저장되도록 개선 (루트 디렉토리 중복 저장 제거)
- **레거시 파일 정리**: 사용하지 않는 `watchlist.csv`, `scan_results/latest_scan_results.csv` 파일 및 하위 호환성 코드 제거

## [3.7.4] - 2025-11-20

### 수정

- **배치 스캔 결과 메시지 UI 개선**: + 버튼 클릭 시 메시지가 넓은 폭에 표시되도록 개선
  - 기존: 메시지가 버튼 컬럼(1/4 폭)에 표시되어 줄바꿈 발생
  - 변경: 메시지를 페이징 컨트롤 위 넓은 영역에 표시하여 가독성 향상
- **데이터 coverage 임계값 완화**: harmonize_calendar 함수의 coverage 임계값을 0.9에서 0.5로 완화
  - 신규 상장 종목이나 데이터가 일부 없는 종목도 포함 가능
  - 누락된 종목에 대한 경고 메시지 추가
- **당일 고가/저가 0 처리**: 국장 개장 시간(9시~9시 20분) Yahoo Finance 데이터 이슈 대응
  - 당일 고가/저가가 0인 경우 전일 고가/저가로 대체하여 True Range 계산
  - 조건: 당일 고가=0 AND 당일 저가=0 AND 전일 종가>0 AND 전일 고가>0 AND 전일 저가>0
  - 디버그 정보에 원본 값과 수정 여부 표시

### 개선

- **코드 정리**: 사용하지 않는 변수(`has_message`) 제거
- **로깅 개선**: harmonize_calendar에서 제외된 종목 및 누락된 관심종목 로깅 추가

## [3.7.3] - 2025-11-19

### 개선

- **거래 적합성 필터 디버그 로깅 확대**: 모든 국가 종목(-999 발생 종목)에 대해 디버그 정보 표시
  - 기존: 한국 종목만 제한적으로 표시
  - 변경: 미국, 한국, 일본 모든 국가 종목 표시
  - 국가 정보 표시로 종목 구분 용이
- **디버그 로그 UI 개선**: 실격된 종목 정보를 더 읽기 쉽게 표시
  - 요약 테이블: 실격된 모든 종목을 한눈에 확인 (종목, 국가, 필터 상태, OHLC 데이터, 30% 초과 일수, 최근 변동률 등)
  - 상세 정보: 각 종목별 expander로 접기 가능한 상세 디버그 정보
    - 기본 정보 (OHLC 데이터 유무, 데이터 포인트, 마지막 날짜)
    - 최근 데이터 상세 (전일/당일 종가, 고가, 저가, True Range 변동률)
    - True Range 구성 요소 상세 (고가-저가, 고가-전일종가 갭, 저가-전일종가 갭)
    - 30% 초과 날짜별 상세 정보 (날짜, 변동률, 종가, 전일종가, 고가, 저가) 표 형식
    - 하방리스크 상세 정보 (-7% 미만 날짜별 정보) 표 형식

## [3.7.2] - 2025-11-19

### 추가

- **거래 적합성 필터 디버그 로깅**: 오전 장 시작 시간 국내 종목 -999 문제 진단을 위한 상세 디버그 정보 제공
  - OHLC 데이터 다운로드 상태 정보 (성공/실패, 누락된 종목, 데이터 범위)
  - 실격된 한국 종목별 상세 디버그 정보
    - OHLC 데이터 유무 및 데이터 포인트 수
    - 최근 데이터 상세 (전일/당일 종가, 고가, 저가, True Range 변동률)
    - True Range 구성 요소 상세 (고가-저가, 고가-전일종가 갭, 저가-전일종가 갭)
    - 30% 초과 날짜별 상세 정보 (날짜, 변동률, 종가, 전일종가, 고가, 저가)
    - 하방리스크 상세 정보 (-7% 미만 날짜별 정보)
  - 현재 시간(KST) 정보로 문제 발생 시각 확인 가능
  - 디버그 로그 영역에서 JSON 형태로 복사 가능

### 개선

- **문제 진단 능력 향상**: 오전 장 시작 시간 데이터 수집 문제를 상세 로그로 진단 가능

## [3.7.1] - 2025-11-19

### 수정

- **레버리지/인버스 ETF 필터링 강화**: 배치 스캔 시 레버리지/인버스 ETF 탐색 제외 기능 개선
  - 알려진 레버리지/인버스 ETF 티커 패턴 자동 감지 (LLYX, SMST, GGLL, GOOX 등)
  - 숫자+X 패턴 (2X, 3X 등) 자동 감지
  - 레버리지/인버스 키워드 자동 감지 (Leverage, Inverse, Short, Bear, Ultra 등)
- **관심종목 추가 실패 시 피드백 개선**: 배치 결과에서 관심종목 추가 시 실패 이유 명확히 표시
- **수동 추가 기능 개선**: 수동 관리에서 어떤 종목이든 추가 가능하도록 제한 제거 (레버리지/인버스 ETF 포함)

### 개선

- **코드 정리**: 사용하지 않는 변수 제거 및 import 최적화

## [3.7.0] - 2025-11-14

### 추가

- **동적 데이터 기간 계산**: 사용자가 선택한 옵션(rv_window, tail_days)에 따라 필요한 최소 데이터 기간만 동적으로 계산하여 다운로드
- **차트 기간과 데이터 다운로드 기간 분리**: 차트 표시 기간과 계산에 필요한 데이터 기간을 분리하여 효율성 향상

### 수정

- **차트 기간 1M 선택 시 버그 수정**: 한국 상장 종목의 Filter_status "데이터 기간 부족" 문제 해결
- **세부 보기 차트 기간 수정**: 선택된 차트 기간에 맞춰 차트 표시 (기존 2Y 고정 문제 해결)
- **R_6M 값 None 문제 수정**: 충분한 데이터를 다운로드하여 정상 계산 보장
- **FMS -999 문제 수정**: 거래 적합성 필터를 위한 충분한 데이터 다운로드 보장

### 개선

- **비교 차트 로그 스케일 고정**: 항상 로그 스케일로 표시 (체크박스 제거)
- **UI 개선**: 수익률-변동성 이동맵 블록의 불필요한 표시 제거 및 레이아웃 정리
- **설명문 제거**: 수익률-변동성 이동맵 하단의 설명문 제거로 UI 간소화
- **사이드바 설정 통합**: rv_window와 tail_days를 사이드바로 이동하여 설정 통합

### 변경

- **데이터 다운로드 최적화**: 사용자가 선택한 옵션에 따라 필요한 최소 기간만 다운로드하여 효율성 향상
- **사용하지 않는 코드 제거**: chart_period_map 등 미사용 변수 제거

## [3.6.3] - 2025-11-13

### 변경

- **차트 기간 옵션 개선**: 1M 옵션 추가, 5Y 옵션 제거 (1M, 3M, 6M, 1Y, 2Y)
- **표시 종목 수 옵션 확장**: 10, 20, 30, 40, 50, 60으로 확장 (기본값 20 유지)
- **버전 일관성 개선**: UI 타이틀과 코드 버전 불일치 해결
- **버전 관리 가이드 추가**: `.cursorrules`에 버전 변경 시 업데이트해야 할 파일 목록 명시

## [3.6.2] - 2025-11-12

### 개선

- **한국 종목명 조회 보강**: 캐시 → `korean_universe.csv` → yfinance 순으로 이름을 탐색하도록 `fetch_long_names()`를 개선해, 유니버스에 없는 한국 상장 종목도 안정적으로 종목명을 표시하고 결과를 캐시에 저장하도록 변경

## [3.6.1] - 2025-11-11

### 개선

- **세부 보기 UI 흐름 정비**: `세부 보기` 블록을 `수익률–변동성 이동맵` 위로 이동하고, 정렬 순서 기반 두 자리 인덱스(`[01]`)를 selectbox 라벨에 표시하여 탐색 효율 향상

### 수정

- **빈 랭킹 처리 안정화**: 세부 보기용 정렬 목록이 비었을 때 안내 메시지를 제공하고 selectbox 생성을 건너뛰어 Streamlit `ValueError` 발생을 방지

## [3.6.0] - 2025-11-04

### 추가

- **한국 종목명 파일 기반 관리**: `korean_universe.csv`에 `Name` 컬럼 추가로 한국 종목명 직접 관리
- **종목명 영구 캐시 시스템**: `symbol_names_cache.json` 파일 기반으로 비한국 종목명 캐시 저장

### 개선

- **한국 종목명 처리 효율화**: 한국 종목(.KS)은 yfinance API 호출 없이 `korean_universe.csv`에서 직접 읽어오도록 개선
- **종목명 캐시 무효화**: `symbol_names_cache.json` 파일 삭제로 캐시 초기화 가능
- **한국 종목명 정확도 향상**: yfinance의 이상한 문자열 대신 파일에 입력한 정확한 종목명 사용

### 수정

- **사용하지 않는 코드 제거**: 한국 종목명 파싱 함수(`parse_korean_stock_name`) 제거 (파일 기반으로 전환)
- **한국 종목명 로딩 로직 변경**: `fetch_long_names()` 함수가 한국 종목은 파일에서, 비한국 종목은 캐시/yfinance에서 읽도록 개선

### 변경

- **korean_universe.csv 파일 구조**: `Symbol,Name` 컬럼 구조로 변경 (기존 Symbol만 있던 구조에서 확장)
- **종목명 가져오기 우선순위**: 한국 종목 → korean_universe.csv 우선, 비한국 종목 → 캐시 파일 우선, 없으면 yfinance

## [3.5.0] - 2025-11-03

### 추가

- **수익성-변동성 그래프 로그 스케일**: 세로축(수익성/CAGR)에 로그 스케일 적용
- **애니메이션 모드 종목명 표시**: 애니메이션 중에도 종목명이 표시되도록 개선

### 개선

- **음수 값 처리**: 로그 스케일을 위한 offset(100) 적용 및 최소값(0.1) 보장으로 안전한 처리
- **버그 수정**: 데이터 부족 시 빈 DataFrame 접근으로 인한 KeyError 방지 (정적/애니메이션 모드 모두)

### 수정

- **안전성 강화**: `scatter_points_for_date()`가 빈 DataFrame을 반환할 때 컬럼 접근 전 검사 추가

## [3.4.0] - 2025-11-03

### 추가

- **세부보기 종목 네비게이션 기능**: 세부보기 섹션에서 정렬된 순서로 종목 탐색 기능 추가
  - 이전/다음 종목 이동 버튼 (▲▼)
  - 맨 끝으로 이동 버튼 (⏬)
  - selectbox와 버튼 통합 UI
  - 목록 끝에서 자동 버튼 비활성화

### 개선

- **코드 정리**: 사용하지 않는 중복 함수 제거 (`calculate_tradeability_filters`)
- **파일 정리**: 중복된 scan_results 파일 제거

## [3.3.0] - 2025-11-01

### 추가

- **배치 스캔 결과 UI 복원**: 배치 스캔 결과를 UI에서 확인하고 관심종목에 추가하는 기능 추가
  - FMS 순 정렬 및 FMS 임계값 필터링 슬라이더
  - 페이지당 표시 개수 선택 (5/10/20/30개)
  - 페이징 네비게이션 (이전/다음)
  - 원클릭 관심종목 추가 버튼

## [3.2.0] - 2025-11-01

### 추가

- **배치 간 API 제한 방지**: `download_prices`와 `download_ohlc_prices`에 chunk 간 0.1초 대기 추가
- **Watchlist 실격 필터링**: 배치 스캔 시 watchlist에서 실격 종목을 자동으로 제외하여 참조 데이터 품질 향상
- **한국 유니버스 스캔**: KOSPI 200 + KOSDAQ 150 종목 통합 스캔 지원 (`korean_universe.csv`)
- **다국가 통합 스캔**: 미국(Finviz) + 한국 유니버스 병합으로 글로벌 모멘텀 종목 탐색

### 수정

- **FMS 계산 Z-score 왜곡 문제 해결**: -999 패널티 종목을 Z-score 계산에서 제외하여 정확도 향상
  - 참조 데이터 없는 경우: 실격 종목 제외하고 평균/표준편차 계산
  - 참조 데이터 있는 경우: 참조 데이터 기준으로 normalize (실격 제외 불필요)
- **Watchlist 필터링 버그**: 모든 종목이 실격될 때 필터링이 적용되지 않던 문제 수정
- **OHLC 다운로드 실패 처리**: OHLC 다운로드 실패 시 명확한 경고 메시지 표시
- **FMS 임계값 조정**: 신규 탐색 시 FMS 임계값을 2.0에서 0.0으로 조정하여 더 많은 종목 포함

### 개선

- **임시 테스트 파일 정리**: 중복된 scan_results 파일 제거 및 디렉토리 정리
- **코드 중복 제거**: `run_scan_batch.py`에서 중복된 download/FMS 계산 로직 제거, `analysis_utils.py`로 통일
- **불필요한 import 정리**: 사용하지 않는 `datetime`, `pytz` import 제거

### 제거

- **`🔍 종목 스캔` UI 섹션 제거**: 배치 스캔 안정화로 인터랙티브 스캔 기능 제거
- **interactive scan 함수 제거**: `scan_market_for_new_opportunities`, `get_dynamic_candidates`, `update_candidates_after_addition` 등
- **세션 상태 관리 간소화**: scan_progress, scan_results 관련 복잡한 세션 상태 제거

### 변경

- **아키텍처 단순화**: 배치 스캔 전용 시스템으로 UI 복잡도 대폭 감소
- **버튼 상태 관리**: `get_button_states` 함수 간소화 (is_scanning = False 고정)

## [3.1.0] - 2025-10-30

### 추가

- 병렬 배치 스캔 시스템 추가
  - `run_scan_batch.py` CLI 배치 실행기
  - `run_batch_manual.bat` 수동 실행기 및 `README_BATCH.md` 가이드
  - 앱 사이드바에 "📦 배치 스캔 관리" 섹션 추가 (상태 표시/강제 실행)

### 개선

- **yfinance 레이트리밋 대응**: 지수 백오프(최대 10회) 재시도 도입, 상장폐지/데이터 없음은 건너뛰도록 처리
- **FMS/거래 적합성 필터 중앙화**: `analysis_utils.py`로 통일, 앱/배치 공통 사용

### 변경

- FMS 기준 일관화: 대시보드 산출에서도 `reference_prices_krw=prices_krw`를 사용하도록 통일
- Finviz 스크리닝 완화: 분기/반기 수익률 기준 0% 이상으로 조정
- 레버리지 제외 기준 조정: Inverse/Short 포함 허용, 'Leverage' 키워드만 제외

## [3.0.8] - 2025-10-01

### 수정

- **치명적 변동성 필터 로직 개선**: True Range 기반 계산으로 가격 갭 반영
  - 기존: `(당일 고가 - 당일 저가) / 전일 종가` (일중 변동성만 측정)
  - 신규: `max(고가-저가, |고가-전일종가|, |저가-전일종가|) / 전일종가` (가격 갭 포함)
  - 주말/휴일 등 비거래일에 발생하는 큰 폭의 가격 변동(갭 상승/하락) 정확 감지
  - 업계 표준 True Range 방식 적용으로 필터링 정확도 대폭 향상
- **필터링 임계값 완화**: 치명적 변동성 필터를 15%에서 30%로 완화하여 더 많은 종목이 통과할 수 있도록 개선
- **필터링 상태 표시**: 모멘텀 테이블에 Filter_Status 컬럼 추가로 실격 이유를 명확히 표시

### 개선

- **거래 적합성 필터 정확도**: 가격 갭을 포함한 실제 변동폭 측정으로 예측 불가능한 변동성 종목 효과적 필터링
- **FMS 랭킹 신뢰도**: 더 정확한 거래 적합성 평가로 사용자에게 신뢰할 수 있는 모멘텀 분석 제공
- **사용자 경험**: 필터링 이유를 명확히 표시하여 왜 종목이 실격되었는지 이해할 수 있도록 개선
- **필터링 완화**: 15%에서 30%로 임계값 완화로 과도하게 엄격한 필터링 문제 해결

### 변경

- **True Range 계산**: `calculate_tradeability_filters` 함수에서 True Range 기반 변동성 계산 로직으로 전환
- **필터링 지표**: `일일 변동폭` → `일일 트루 레인지 변동폭`으로 지표명 변경 (내부 로직)
- **함수 반환값**: `calculate_tradeability_filters` 함수가 실격 여부와 함께 실격 이유도 반환하도록 개선
- **DataFrame 구조**: 모멘텀 테이블에 `Filter_Status` 컬럼 추가로 필터링 상태 시각화

## [3.0.7] - 2025-09-24

### 추가

- **거래 적합성 필터**: FMS 계산에 거래 적합성 실격 필터 추가
  - 치명적 변동성 필터: 63거래일 내 일일 변동폭 15% 초과 시 실격 (FMS = -999)
  - 반복적 하방리스크 필터: 20거래일 내 하방리스크 -7% 미만 4일 이상 시 실격 (FMS = -999)
- **동적 컬럼 재정렬**: FMS 전략에 맞춰 결과 테이블 컬럼 순서 자동 조정
  - 순서: Symbol → FMS → FMS 공식 변수들 → 기타 보조 변수들
- **OHLC 데이터 다운로드**: 거래 적합성 필터를 위한 High, Low, Close 데이터 추가 다운로드

### 개선

- **FMS 설명 업데이트**: UI 도구 및 도움말과 README.md의 FMS 설명을 최신 버전으로 업데이트
- **거래 적합성 필터 통합**: UI 옵션 없이 핵심 로직에 자동 적용
- **디버깅 로그**: 거래 적합성 실격 사유 상세 로깅

## [3.0.6] - 2025-09-20

### 수정

- **FMS 계산 로직 일관성 개선**: Z-score 정규화 기준을 관심종목 집합으로 통일
- **참조 데이터 시스템 도입**: `reference_prices_krw` 매개변수로 Z-score 계산 기준 지정
- **유니버스 스캔 개선**: 관심종목을 참조 데이터로 사용하여 일관된 FMS 값 계산
- **하위 호환성 보장**: 기존 코드 수정 없이 새로운 기능 추가

### 개선

- **신뢰성 향상**: 유니버스 스캔과 관심종목에서 동일한 FMS 값 보장
- **사용자 경험**: FMS 값 불일치 문제 해결로 신뢰성 증대
- **코드 정리**: 사용하지 않는 함수 제거 (`rolling_max`, `log_slope_annualized`)

### 변경

- **FMS 계산 아키텍처**: 참조 데이터 기반 Z-score 계산 시스템으로 전환
- **유니버스 스캔 로직**: 관심종목 데이터를 참조하여 일관된 FMS 계산

## [3.0.5] - 2025-09-19

### 수정

- **FMS 전략 단일화**: Standard 전략 제거, Stable Growth 전략을 FMS로 통일
- **FMS 계산 로직 일관성**: 스캔 결과와 관심종목 표시에서 동일한 FMS 값 계산
- **UI 단순화**: FMS 전략 선택 UI 제거, 도구 및 도움말에만 수식 설명 표시
- **페이징 버튼 중복 방지**: 연속 클릭 시 화살표 버튼 중복 생성 버그 수정
- **캐시 초기화 메시지 개선**: 불필요한 "Rerun 클릭" 메시지 제거

### 개선

- **코드 정리**: 사용하지 않는 strategy 파라미터 및 관련 로직 제거
- **버튼 키 안정화**: 페이징 및 종목 추가 버튼의 고유 키 생성 개선
- **사용자 경험**: 일관된 FMS 계산으로 신뢰성 향상

## [3.0.4] - 2025-09-15

### 추가

- **신규 FMS 전략 '안정 성장형(Stable Growth)' 추가**: 추세의 지속성과 안정성을 중시하는 새로운 FMS 계산 방식
- **3M수익률 지표**: 3개월(63거래일) 수익률을 통한 중기 모멘텀 평가
- **변동성 가속도 지표**: (20일 표준편차) / (120일 표준편차)로 급등 패턴 감지
- **FMS 전략 선택 UI**: 좌측 사이드바에서 Standard/Stable Growth 전략 선택 가능
- **config.py 설정 파일**: FMS 전략 정의 및 관리를 위한 별도 설정 파일

### 개선

- **이벤트성 급등주 필터링**: 변동성 가속도로 수직 폭등 종목 자동 제거
- **안정적 추세 종목 발굴**: 꾸준하고 지속 가능한 상승 추세 종목 우선 표시
- **전략별 UI 동적 표시**: 선택된 전략에 따라 다른 지표 및 설명 표시
- **변동성 제어 강화**: Stable Growth 전략에서 변동성 페널티 4배 강화

### 변경

- **FMS 계산 로직**: 전략별로 다른 가중치 및 지표 조합 사용
- **UI 표시 로직**: 전략에 따라 다른 컬럼 및 배지 표시
- **모든 계산 함수**: 전략 파라미터 지원으로 유연한 FMS 계산

## [3.0.3] - 2025-09-13

### 개선

- **UI/UX 개선**: 페이징 컨트롤을 세로 배치에서 가로 배치로 변경 (⬅️➡️ 버튼 양쪽 끝 배치)
- **사용자 경험**: 관심종목 추가 시 불필요한 성공/경고 메시지 제거로 깔끔한 UI 제공
- **페이징 안전성**: 종목 추가 후 페이징이 깨지지 않도록 안전장치 추가
- **유니버스 신선도 체크**: Streamlit 웨이크업 시 파일 타임스탬프 변경 문제 해결 (별도 타임스탬프 파일 사용)
- **재평가 UI 개선**: 재평가 후 제거 제안 종목에서 휴지통 버튼 클릭 시 목록에서 즉시 제거
- **버튼 비활성화**: 오래 걸리는 작업 실행 중 관련 버튼들 자동 비활성화로 중복 실행 방지
- **상태 표시**: 작업 진행 중 버튼 텍스트 변경으로 현재 상태 명확히 표시
- **유니버스 스크리닝 고도화**: 추세 품질 중심 필터링으로 노이즈 종목 제거 및 안정적 모멘텀 종목 선별
- **워치리스트 초기값 업데이트**: 더 균형잡힌 글로벌 포트폴리오로 초기 관심종목 목록 개선
- **스캔 완료 후 UI 정리**: FMS 스캔 완료 시 스캔 중단 버튼이 자동으로 사라지도록 개선
- **스캔 상태 표시 개선**: 스캔 완료/중지 시 "스캔 중..." 표시가 정확히 사라지도록 개선

### 수정

- **페이징 컨트롤**: 3개 컬럼 구조에서 2개 버튼 양쪽 끝 배치로 변경
- **메시지 정리**: 관심종목 추가/중복 관련 메시지 제거
- **변수명 개선**: col1, col2, col3 → prev_col, spacer_col, next_col, info_col, button_col로 명확화
- **에러 처리**: print 문을 주석으로 변경하여 콘솔 출력 정리
- **재평가 결과**: 종목 제거 시 재평가 결과에서도 동시에 제거하여 데이터 동기화
- **버튼 상태 관리**: 공통 함수 `get_button_states()`로 일관된 상태 관리
- **유니버스 필터링 로직**: 단순 단기 성과 중심에서 추세 품질 중심으로 전환
- **기본 관심종목 목록**: 더 균형잡힌 글로벌 포트폴리오로 교체 (미국 50개, 한국 2개, 일본 1개)
- **스캔 상태 관리**: 스캔 완료 후 scan_progress 세션 상태 자동 초기화
- **스캔 중단 버튼**: 스캔 완료 시 자동으로 숨김 처리
- **스캔 상태 판단 로직**: completed_batches < total_batches 조건 추가로 정확한 스캔 상태 판단

### 변경

- **아키텍처**: 유니버스 파일 신선도 체크를 파일 타임스탬프에서 별도 타임스탬프 파일로 변경
- **UI 레이아웃**: 페이징 버튼을 한 줄에 양쪽 끝 배치로 직관적 개선
- **버튼 관리**: 스캔 중/재평가 중 상태에 따른 통합된 버튼 비활성화 시스템
- **유니버스 스크리닝 전략**:
  - 유동성 기준 강화: 가격 $5→$10, 거래량 200K→300K
  - 추세 지속성 필터 신규 도입: 분기 10% 이상, 반기 20% 이상 상승
  - 추세 안정성 필터 신규 도입: 50일/200일 이동평균 위 종목만 선별
- **기본 관심종목 구성**:
  - 미국: 50개 (주요 개별주 + 섹터 ETF + 글로벌 ETF)
  - 한국: 2개 (SK하이닉스, 삼성전자)
  - 일본: 1개 (토요타자동차)

## [3.0.2] - 2025-09-12

### 추가

- **FMS 스캔 결과 영구 저장**: `scan_results_YYYYMMDD_HHMMSS.csv` 파일로 스캔 결과 자동 저장
- **동적 후보 리스트 관리**: 종목 추가 시 후순위 종목이 자동으로 후보로 올라오는 기능
- **페이징 시스템**: 10개 제한 해제, 5~30개 선택 가능한 페이징 처리
- **FMS 임계값 필터링**: FMS 2.0 이상 종목만 후보로 표시하는 슬라이더 추가
- **저장된 결과 로드**: 이전 스캔 결과를 언제든지 불러올 수 있는 기능

### 개선

- **UI 리로드 문제 해결**: 종목 추가 시 스캔 결과가 사라지지 않도록 개선
- **Finviz 진행률 표시**: 콘솔에서 실제 진행률 확인 방법 안내 메시지 추가
- **사용자 경험**: 명확한 상태 메시지와 색상 코딩으로 FMS 점수 시각화
- **성능 최적화**: 불필요한 `st.rerun()` 호출 최소화

### 수정

- **스캔 결과 지속성**: 세션 종료 후에도 스캔 결과 유지
- **동적 업데이트**: 종목 추가 시 실시간 후보 리스트 업데이트
- **에러 처리**: 강화된 예외 처리 및 사용자 친화적 메시지

### 변경

- **아키텍처**: 스캔 결과 관리 로직을 `universe_utils.py`로 분리
- **UI/UX**: 페이징 컨트롤과 동적 후보 관리로 사용자 경험 대폭 개선
- **데이터 관리**: FMS 2.0 이상 종목만 저장하여 효율성 향상

## [3.0.1] - 2025-09-10

### 수정

- **유니버스 스캔 결과 정렬**: FMS 순으로 정렬되지 않던 문제 수정
- **버전 일관성**: UI에서 v2.9.1로 표시되던 것을 v3.0으로 통일

## [3.0.0] - 2025-09-10

### 추가

- **모듈화된 유니버스 관리**: `universe_utils.py`로 유니버스 관리 로직 분리
- **실시간 진행률 표시**: 유니버스 업데이트 및 FMS 스캔 과정의 실시간 진행률 표시
- **유니버스 파일 업로드**: CSV 파일을 통한 유니버스 교체 기능 복구
- **진행률 콜백 시스템**: `progress_callback`과 `status_callback`으로 UI 업데이트 최적화

### 개선

- **중복 표시 제거**: 진행률 표시의 중복 문제 해결
- **성능 최적화**: 유니버스 업데이트 과정의 불필요한 대기 시간 제거
- **사용자 경험**: 명확한 진행 상황 표시로 사용자 피드백 개선
- **코드 정리**: 사용하지 않는 코드 제거 및 모듈화 강화

### 변경

- **아키텍처**: 유니버스 관리 로직을 별도 모듈로 분리
- **UI 개선**: 진행률 표시 방식 개선 및 중복 제거
- **파일 구조**: `update_universe.py` 제거, `universe_utils.py` 추가

### 제거

- **로컬 실행 스크립트**: `update_universe.py` 파일 제거
- **중복 코드**: 사용하지 않는 함수 및 변수 제거

## [2.9.2] - 2025-09-10

### 추가

- **관심종목 파일 관리**: CSV 파일 업로드/다운로드 기능
- **유니버스 파일 관리**: 스크린된 유니버스 파일 업로드 기능
- **수동 종목 관리**: 개별 종목 추가/삭제 기능
- **FMS 기반 재평가**: 저성과 종목 자동 식별 및 제거 제안

### 개선

- **UI/UX 대폭 개선**: 좌측 메뉴 계층적 구조로 재구성
- **코드 통일성**: 관심종목 관리 기능을 watchlist_utils.py로 통합
- **에러 처리 강화**: 사용자 친화적인 에러 메시지 및 처리
- **무한루프 방지**: 파일 업로드 시 세션 상태 플래그로 중복 실행 방지

### 수정

- **파일 업데이트**: 관심종목 업로드 시 실제 watchlist.csv 파일 업데이트
- **캐시 무효화**: 관심종목 변경 시 우측 메인 영역 자동 새로고침
- **메뉴 정리**: 중복 타이틀 제거 및 기능별 논리적 그룹핑

## [2.9.1] - 2025-01-03

### 추가

- **레버리지/인버스 ETF 제외 필터링**: 모멘텀의 본질을 흐리는 레버리지형 ETF 자동 제외
- **다양한 레버리지 패턴 인식**: 2X, 3X, 2배, 3배, Inverse, Short, Bear 등 다양한 패턴 지원
- **한국어 레버리지 패턴**: 2배, 3배, 2X배, 3X배 등 한국어 패턴도 인식

### 개선

- **모멘텀 분석 정확도**: 레버리지/인버스 ETF 제외로 순수한 모멘텀 분석 가능
- **스크리닝 품질**: 진정한 의미의 모멘텀 종목만 선별하여 분석 품질 향상
- **사용자 경험**: 모멘텀의 본질을 흐리는 종목들이 자동으로 제외되어 더 정확한 분석 제공

### 변경

- **유니버스 스크리닝**: `update_universe.py`에 레버리지/인버스 ETF 제외 로직 추가
- **필터링 순서**: 기존 필터링 후 레버리지/인버스 ETF 제외 단계 추가

## [2.9.0] - 2025-09-03

### 추가

- **진정한 전체 시장 스캔**: Finviz.com 기반 실시간 유니버스 스크리닝 시스템
- **2단계 추진 로켓 방식**: 사전 필터링 + 온디맨드 FMS 스캔으로 성능 최적화
- **유니버스 스크리닝 스크립트**: `update_universe.py`로 매일 업데이트되는 유망주 목록 생성
- **동적 스크리닝**: 가격 $5+, 거래량 200K+, 1개월 수익률 0%+ 등 다중 필터 적용
- **대규모 데이터 처리**: 8,000+ 종목에서 유망주 후보군 자동 발굴

### 수정

- **스캔 기능 전면 개편**: 하드코딩된 150개 종목에서 실제 전체 시장 스캔으로 전환
- **UI/UX 개선**: "유망주 유니버스 스캔" 명칭으로 기능 명확화
- **캐싱 최적화**: 1시간 캐시로 반복적인 파일 I/O 및 계산 방지
- **에러 처리 강화**: 파일 없음, 네트워크 오류 등 다양한 예외 상황 대응

### 개선

- **성능 최적화**: 사전 스크리닝으로 API 호출 횟수 대폭 감소
- **사용자 경험**: 명확한 안내 문구와 도움말 추가
- **코드 정리**: 불필요한 함수 제거 및 모듈화 개선
- **의존성 관리**: finvizfinance 라이브러리 추가

### 변경

- **아키텍처**: 단일 스캔에서 2단계 분리 스캔으로 전환
- **데이터 소스**: 하드코딩된 목록에서 실시간 Finviz 스크리닝으로 변경
- **파일 구조**: `screened_universe.csv` 추가, `update_universe.py` 스크립트 추가

## [2.8.0] - 2025-09-03

### 추가

- **관심종목 영구 저장 기능**: `watchlist.csv` 파일을 통한 관심종목 영구 저장
- **실시간 포괄적 종목 탐색**: S&P 500, 주요 ETF, 테마 ETF 등 150+ 종목을 실시간으로 스캔
- **중복 제거 최적화**: VOO와 SPY 같은 유사한 ETF들 중 대표적인 것만 선택하여 효율성 극대화
- **진부한 종목 자동 편출 제안**: FMS 하위 25% 종목 자동 식별 및 제거 제안
- **동적 포트폴리오 관리**: 실시간 관심종목 추가/삭제 기능
- **관심종목 관리 UI**: 사이드바에 직관적인 관심종목 관리 인터페이스
- **배치 처리 시스템**: 대량 종목 스캔을 위한 효율적인 배치 처리

### 수정

- **신규종목 탐색 버그 수정**: 일련번호 대신 실제 티커명 표시 문제 해결
- **관심종목 재평가 버그 수정**: 삭제 버튼 클릭 시 expander가 닫히는 문제 해결
- **대시보드 자동 업데이트**: 관심종목 추가/삭제 후 대시보드 즉시 반영
- **UI 개선**: 성공 메시지 제거로 깔끔한 사용자 경험 제공

### 개선

- **모듈화**: `watchlist_utils.py`로 관심종목 관리 로직 분리
- **함수 정의 순서 최적화**: 의존성 순서에 따른 함수 재정렬로 안정성 향상
- **사용자 경험**: 직관적인 UI/UX로 관심종목 관리 간소화
- **성능 최적화**: API 제한을 고려한 배치 처리 및 캐싱
- **에러 처리**: 강화된 예외 처리 및 사용자 친화적 오류 메시지
- **코드 정리**: 중복 함수 제거 및 불필요한 파일 정리

### 변경

- **아키텍처**: 하드코딩된 종목 리스트에서 실시간 포괄적 종목 탐색 시스템으로 전환
- **버전**: v2.7에서 v2.8로 업그레이드
- **기능 확장**: 단순 모니터링 도구에서 탐색 엔진으로 진화
- **파일 구조**: `us_etf_list.csv` 제거, 실시간 종목 목록 생성으로 대체

### 제거

- **고정 ETF 목록**: `us_etf_list.csv` 파일 제거
- **중복 함수**: 중복된 함수 정의들 제거
- **임시 파일**: `__pycache__` 디렉토리 및 임시 파일들 정리

## [2.7.0] - 2024-09-02

### 추가

- FMS(Fast Momentum Score) 설명 박스 추가
- 애니메이션 모드 선택 시 꼬리 길이 자동 조정 (5일)
- 애니메이션 자동 재생 기능
- 꼬리 길이 기본값을 0으로 변경
- 차트 기간 기본값을 3M으로 변경

### 개선

- 수익률-변동성 이동맵의 꼬리 효과 개선
- 정적 모드와 애니메이션 모드 분리
- 연한→진한 그라데이션 꼬리 표시
- 꼬리 길이 설정 옵션 (0~10일)
- 애니메이션 모드에서 프레임마다 꼬리 동시 갱신
- 이동맵 시각화 성능 최적화
- 꼬리 세그먼트 렌더링 개선
- 애니메이션 프레임 처리 최적화

### 변경

- 꼬리 표시 방식 변경 (단색 → 그라데이션)
- 애니메이션 컨트롤 UI 개선
- 꼬리 길이 > 0일 때 과거 시점들(1M ago, Yesterday) 숨김
- 상단 KPI 섹션 제거로 UI 간소화
- 세부보기 차트 범례를 하단 중앙으로 이동

## [2.6.0] - 2024-08-XX

### 추가

- FMS(Fast Momentum Score) 기반 모멘텀 스코어링 시스템
- 다국가 시장 통합 분석 (미국, 한국, 일본)
- KRW 환산 가격 비교 기능
- 1일/5일 가속도 변화량 추적
- 모멘텀 상태 배지 시스템

### 개선

- 데이터 다운로드 성능 최적화
- 캐싱 시스템 개선
- 에러 처리 강화

### 변경

- 기존 단순 수익률 기반에서 FMS 기반으로 전환
- UI 레이아웃 개선

## [2.5.0] - 2024-07-XX

### 추가

- 수익률-변동성 이동맵 기본 기능
- 3개 시점 비교 (1개월 전, 어제, 오늘)
- 이동 경로 시각화

### 개선

- 차트 렌더링 성능 개선
- 데이터 정렬 알고리즘 최적화

## [2.0.0] - 2024-06-XX

### 추가

- Streamlit 기반 웹 애플리케이션으로 전환
- Plotly 기반 인터랙티브 차트
- 실시간 데이터 업데이트
- 다국가 시장 지원

### 변경

- 기존 데스크톱 애플리케이션에서 웹 애플리케이션으로 전환
- UI/UX 완전 재설계

### 제거

- 기존 데스크톱 GUI 컴포넌트

## [1.0.0] - 2024-05-XX

### 추가

- 초기 버전 릴리스
- 기본 모멘텀 분석 기능
- 한국 시장 중심 분석
- 단순 차트 표시

---

## 버전 규칙

### Major (X.0.0)

- 호환성을 깨는 변경사항
- 새로운 아키텍처 도입
- 주요 기능의 완전한 재설계

### Minor (X.Y.0)

- 새로운 기능 추가
- 기존 기능의 개선
- 새로운 시장/지표 추가

### Patch (X.Y.Z)

- 버그 수정
- 성능 개선
- 문서 업데이트
- UI/UX 미세 조정

## 기여자

이 프로젝트에 기여해주신 모든 분들께 감사드립니다:

- [기여자 목록은 GitHub에서 자동으로 관리됩니다]

## 라이선스

이 프로젝트는 MIT 라이선스 하에 배포됩니다. 자세한 내용은 [LICENSE](LICENSE) 파일을 참조하세요.
