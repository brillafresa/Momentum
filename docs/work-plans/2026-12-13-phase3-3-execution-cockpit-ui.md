# Work plan — Phase 3-3: 3-tab cockpit + Layer 3–4 audit

**Date:** 2026-12-13 (KST)  
**Branch:** `feat/v6-execution-cockpit`  
**Product:** v6.0.0-rc

## Delivered

| Area | Paths |
|------|--------|
| Cockpit UI | `app.py` (3 tabs; legacy Radar removed) |
| Charts / session | `ui/charts.py`, `ui/session_store.py` |
| Layer-4 report | `strategy/audit_report.py` |
| Layer-3 parity CLI | `scripts/audit_live_vs_backtest.py` |

## Tab 1 candidate panel rule

Show stage-2 review when dry-run has ≥1 `NEW_ENTRY` / `READMIT` (entry1 or entry2). Per-ticker gate must be NORMAL inside the engine; either US or KR being NORMAL is sufficient.

## Gates

- `python -m pytest -q`
- `check_momentum_sync.py --strict-fms` → IN SYNC
- Locked FMS/policy/KR/HK CSVs unchanged

## Next

Phase 3-4: rehearsal · ops manual · merge to main.
