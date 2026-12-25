# 세션 마무리 — v6.1.7 신규 후보 종목명

**Date:** 2026-12-25 (KST)  
**Base:** `main` HEAD `f81f839` (v6.1.6)  
**Checkout:** `E:\Users\likedy\Projects\Momentum` (`main`)  
**Scope:** v6.1.7 잔여 정리 · 오프라인 테스트 보강 · 게이트 재확인 · SemVer 유지 · **커밋·푸시 없음**

## 세션 완료점 (미커밋)

- 캐시·HTS·원장에 이름이 없는 신규 후보·Skip 행·예약매수는 빠진 티커만 조회해 `symbol_names_cache.json`에 merge·atomic 저장
- 지시서 매수 줄 `TICKER(Name)` · 후보/거부 캡션 `**{cand}** · {raw_name}`
- 이미 이름이 있거나 이번 실행에서 조회를 시도한 티커는 체크 클릭 재실행에서 다시 조회하지 않음
- pytest `import app`는 Streamlit ScriptRunContext가 없어 라이브 캐시를 쓰지 않음

## 변경

- 디버그 print · 임시 실험 코드 · 이번 세션 미사용 import: 없음
- `tests/unit/test_candidate_name_fill.py` 추가 · `test_ticker_names`에 티커 동일 조회 결과 미저장
- 연속성: `symbol_names_cache.json`은 기존 `CONTINUITY_MANIFEST`에 있음. 경로 추가 없음
- 버전 v6.1.7 유지 (`app.py` 헤더/`page_title`/`st.title` · README · `.cursorrules` · HARNESS_RULES · CHANGELOG · OPERATOR_MANUAL · smoke)

## 미커밋으로 남김

- `screened_universe.csv`: 세션 이전부터 있던 로컬 dirt (Finviz 갱신). 이번 세션 SSOT 변경 아님
- `tmp/`: 2026-12-15 pytest 로그. git 미추적
- `watchlist_free.csv`: 변경 없음

## 게이트

| Gate | Result |
|------|--------|
| `pytest -q` | 566 passed, 1 skipped |
| `test_no_network_in_core` / `test_no_network_in_strategy` / `test_app_v6_smoke` | 통과 |
| `check_momentum_sync --strict-fms` | IN SYNC |
| `app.py` / `run_daily_batch.py` syntax | OK · batch import OK |
| `start.bat` / `run_batch_manual.bat` | 루트 `app.py` 8501 · `run_daily_batch.py` |
| ops ← tests/harness import | 없음 |
| SSOT five + policy/KR/HK CSV | HEAD 대비 미수정 |
| `state/` `audit/` `cache/` `ops_handoff*.zip` | gitignore · 미스테이징 |
| 라이브 원장 SHA256 | `557AEEAFEBB9587D546FFB47A36C09047C318E0CF80BBDD4DF2C5195833D6D3C` 유지 |
| `symbol_names_cache.json` SHA256 | `7CAA36FCA6C4DF600E0B27554373A464801D2FFE5D116A8C41F45CE64331721A` 유지 |

`scripts/repair_liquidation_days.py --apply`는 실행하지 않았고 `state/portfolio_state.json`은 쓰지 않았다.

## 제안 커밋 메시지

```
fix: fill missing candidate display names in v6.1.7
```
