# docs/ — 프로젝트 문서 인덱스

설명·배포·기여·운용·작업 일지를 둔다.  
**원칙·세션 프로토콜의 원천은 루트의 [`HARNESS_RULES.md`](../HARNESS_RULES.md)이다.**  
코드와 문서가 상충하면: **소스코드 → `.cursorrules` → 여기 md**.

## 문서 목록

| 파일 | 내용 |
|------|------|
| [OPERATOR_MANUAL.md](OPERATOR_MANUAL.md) | **일일 운용 절차서** (HTS 6슬롯 · 지시 · 검증 · continuity · ops_performance) |
| [DEPLOYMENT.md](DEPLOYMENT.md) | 배포·운영 PC 이관 (코드 vs 원장 분리) |
| [CONTRIBUTING.md](CONTRIBUTING.md) | 기여 가이드 |
| [README_BATCH.md](README_BATCH.md) | 일일 배치 · Windows 작업 스케줄러 (`run_daily_batch.py`) |
| [work-plans/](work-plans/) | 세션별 작업 일지 (역사 기록; 최신이 현재 동작을 대체하지 않음) |

### work-plans 최근 포인터 (참고)

- [2026-12-17-session-wrapup-verify-candidate](work-plans/2026-12-17-session-wrapup-verify-candidate.md) — v6.0.9 이행 검증·후보 3M
- [2026-12-15-session-wrapup-docs](work-plans/2026-12-15-session-wrapup-docs.md) — `.cursorrules`/`HARNESS_RULES` v6 정리
- [2026-12-15-detail-selectbox-dual-init](work-plans/2026-12-15-detail-selectbox-dual-init.md) — v6.0.8
- [2026-12-13-phase3-4-rehearsal-release](work-plans/2026-12-13-phase3-4-rehearsal-release.md) — v6.0.0 콕핏
- 그 이전 v5 계열(적립/편출·Tradeable 분리·L&I 등)은 `work-plans/` 내 날짜 파일 참고

**삭제됨 (v6):** `FMS_RECALIBRATION_WORKFLOW.md` · `calibration/` UI/스크립트. production FMS는 `core/fms*`만.

## 루트에 남는 문서

- `README.md` — 제품 개요 (GitHub 진입 · 4탭 콕핏)
- `CHANGELOG.md` — 버전 이력
- `HARNESS_RULES.md` — 하네스 원칙·현재 검증 자산 SSOT (세션 1순위)
- `TODO.md` — 진행 체크리스트
- `LICENSE`

FMS/배치/콕핏 하네스 목록과 실행 문은 **`HARNESS_RULES.md` §0**을 본다.
