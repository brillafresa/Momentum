# 문서 MD→코드 전수 정합 (v6.0.8+)

**Date:** 2026-12-15 (KST)  
**Branch:** `cursor/docs-code-sync-verify-36c7`  
**Scope:** explanatory MD only · SemVer 미범프 · 승인 전 미머지

## 방법

각 설명 MD를 먼저 읽고, 현재 코드(`app.py` 4탭·HTS 업로더 6슬롯·`run_daily_batch.py`·
`adapters/ops_continuity.py`·`strategy/ops_performance.py`)와 대조해 스테이르 서술을 수정.
코드 변경을 MD에 끼워 넣지 않음.

## 잘못된 주장 → 수정

| 문서 | 스테이르 내용 | 수정 |
|------|----------------|------|
| `README.md` | 가속보드·RV맵·탐색/스캔 UI·사이드바 배치·FMS 재보정 UI/스크립트·IRP ETF | 4탭 콕핏·일일 배치·continuity·ops_performance·FREE 단일 |
| `docs/OPERATOR_MANUAL.md` | 1차 “4파일” (표는 6화면) | **6파일**/6화면 · 체크리스트 동기화 |
| `docs/README_BATCH.md` | `scan_results_*_{free\|irp}` · 구 Radar 캐시 UI | `run_daily_batch` · `state/` 출력 |
| `docs/README.md` | 삭제된 `FMS_RECALIBRATION_WORKFLOW` 링크 · 옛 work-plan 포인터 | OPERATOR_MANUAL 중심 인덱스 |
| `docs/CONTRIBUTING.md` | 커밋 SSOT에 `watchlist_irp` | FREE 2파일만 |
| `docs/DEPLOYMENT.md` | Cloud “모든 차트” 체크 | 4탭·원장 비포함 확인 |
| `scripts/README.md` | IRP CSV 재생성 · `run_scan_batch` 엔트리 | KR only · `run_daily_batch` · pack/audit CLI |
| `.cursorrules` / `HARNESS_RULES.md` | 재보정 문서 SSOT·IRP 로더 현재형 | 삭제·FREE 단일·역사 메모로 강등 |

## 유지 (의도적)

- CHANGELOG / TODO / 구 work-plans의 **과거 버전 서술** (이력)
- continuity manifest의 optional `watchlist_irp` / `korean_etf_univers` 경로 (옛 ZIP 호환 · 코드에 존재)

## 게이트

| Gate | Result |
|------|--------|
| 문서만 변경 | 코드/SSOT CSV 미수정 |
| secrets/`state`/`ops_handoff` | 미포함 |
| 머지 | 사용자 승인 대기 |
