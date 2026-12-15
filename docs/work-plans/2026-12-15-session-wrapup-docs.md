# 세션 마무리 — v6 레거시 문서 정리

**Date:** 2026-12-15 (KST)  
**Base:** main `2f5bf8a` (v6.0.8)  
**Scope:** docs/rules only · SemVer 미범프 · **푸시 없음**

## 변경

- `.cursorrules`: IRP·calibration·구 파일트리 제거 → 4탭 콕핏·FREE·strategy/ui/run_daily_batch
- `HARNESS_RULES.md`: 운영 커밋 SSOT·계층표·§4 재보정·디렉터리 요약을 v6에 맞춤
- `TODO.md` / `CHANGELOG.md` `[Unreleased]` 문서 항목 · 본 work-plan

## 게이트

| Gate | Result |
|------|--------|
| `pytest -q` | exit 0 (전수) |
| `check_momentum_sync --strict-fms` | IN SYNC |
| `app.py` / `run_daily_batch.py` syntax | OK |
| ops ← tests/harness import | 없음 |
| SSOT five + policy/KR/HK CSV | 미수정 |
| `state/` `audit/` `cache/` `ops_handoff*.zip` | gitignore · 미스테이징 |
| `start.bat` / `run_batch_manual.bat` | 루트 진입점 유지 |

## 제안 커밋 메시지

```
docs: align .cursorrules and HARNESS_RULES with v6.0.8 (drop IRP/calibration legacy)
```
