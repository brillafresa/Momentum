# 세션 마무리 — v6.1.20 트레일 체결 근거 · 같은 날 재정합 출발점

**Date:** 2026-12-31 (KST)  
**Base:** `main` HEAD `57d0afb` (v6.1.19)  
**Checkout:** `E:\Users\likedy\Projects\Momentum` (`main`)  
**Scope:** v6.1.20 잔여 정리 · 오프라인 테스트 보강 · 게이트 재확인 · SemVer 유지 · **커밋·푸시 없음**

## 세션 완료점 (미커밋)

- 같은 날 사전 무장 종목의 수량 감소는 직전 확정 지시서 `EXIT_MISSED_TRAILING` 또는 8570/9380 감시주문 소멸일 때만 트레일 체결
- 감시주문만 취소되고 수량이 그대로이면 `trailing_sold`/`prev_hwm` 미변경
- 재정합 prior는 세션 `committed`가 아니라 오늘 유효한 마지막 확정의 `portfolio_state_pre.json`
- 트레일 근거 `committed_plan`은 세션 `execution_plan`이 아니라 그 확정 run의 audit trace(없으면 ops commit)

## 변경

- 디버그 print · 임시 실험 코드: 없음
- `test_t2_trailing_rearm` import 순서를 strategy 다음 ui로 맞춤
- `test_watch_cancel_without_share_drop_does_not_confirm_trail` · `test_missing_watch_slot_is_not_treated_as_vanished_watch` · `test_trail_fill_inputs_read_last_valid_audit_trace_not_later_run` · `test_load_committed_auto_orders_from_archived_watch_csv` 추가
- 연속성: 새 로컬 영속 상태 없음. `CONTINUITY_MANIFEST` 변경 없음
- 버전 v6.1.20 유지 (`app.py` 헤더/`page_title`/`st.title` · README · `.cursorrules` · HARNESS_RULES · CHANGELOG · OPERATOR_MANUAL · smoke)

## 미커밋으로 남김

- `screened_universe.csv`: 세션 이전부터 있던 로컬 dirt. 이번 세션 SSOT 변경 아님
- `tmp/`: git 미추적
- `watchlist_free.csv`: 변경 없음

## 게이트

| Gate | Result |
|------|--------|
| `pytest -q` | 711 passed, 1 skipped |
| `test_no_network_in_core` / `test_no_network_in_strategy` / `test_app_v6_smoke` | 통과 |
| `check_momentum_sync --strict-fms` | IN SYNC |
| `app.py` / `run_daily_batch.py` syntax | OK · `run_daily_batch` import OK |
| `start.bat` / `run_batch_manual.bat` | 루트 `app.py` 8501 · `run_daily_batch.py` |
| ops ← tests/harness import | 없음 |
| SSOT five + policy/KR/HK CSV | HEAD 대비 미수정 |
| `state/` `audit/` `cache/` `ops_handoff*.zip` | gitignore · 미스테이징 |
| 라이브 원장 SHA256 | `fbd1ecf7bfd55a9e9cb03ce813f6a8df9ece6b929e3134ad632fdcd327bde17d` 유지 |
| `symbol_names_cache.json` SHA256 | `8f75fbb53159a6e33294ec8c90238ceb074da9e8d05a28299eec4b45dd0b31f0` 유지 |

## 제안 커밋 메시지

```
fix: confirm same-day trail fills only with commit or watch evidence in v6.1.20
```
