# Work plan — Phase 3-2: HTS · State · Decision · Orders · Verify · Audit

**Date:** 2026-12-13 (KST)  
**Branch:** `feat/v6-execution-cockpit`  
**Scope:** Pure `strategy/` modules for live execution cockpit (no `app.py`, no FMS/policy SSOT edits).

## Delivered

| Module | Role |
|--------|------|
| `strategy/models.py` | Shared DTOs + reason codes + `BUY_PRICE_CAP_SLACK_KRW` |
| `strategy/hts_parser.py` | 0621/0655/8570/9380/0632/9453 parsers |
| `strategy/state_reconciler.py` | Physical holdings ↔ `PortfolioState` |
| `strategy/decision_engine.py` | BTM Steps 1–5 (`run_daily_decision`) |
| `strategy/order_planner.py` | ExecutionPlan + KRX/US ticks + auto-order diff |
| `strategy/verifier.py` | 2nd-upload fulfillment statuses |
| `strategy/audit_logger.py` | Layer-1 archive + Layer-2 JSONL |

## Fixtures / tests

- `tests/fixtures/hts/` — synthetic 6 CSVs + `name_map.csv` (15 KR + VOO + fractional/ignore rows)
- `test_hts_parser` · `test_state_reconciler` · `test_v2_decision_engine` ·
  `test_order_planner_and_verifier` · `test_audit_logger`
- Contract: `test_no_network_in_strategy` still covers new modules

## Gates

1. `python -m pytest -q` — green (offline)
2. `check_momentum_sync.py --strict-fms` — IN SYNC
3. Locked core/policy/KR/HK files unchanged
4. Out of scope: Phase 3-3 Streamlit UI

## Notes

- Trailing arm compare uses ratio form to avoid `100*(1.0+0.10)` binary float edge.
- Decision engine never writes disk; reconciler/audit own persistence.
- Hard-stop frees IN slot same day; fill semantics (next-open) left to ops.
