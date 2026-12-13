# Work plan — Phase 3-1 Execution Cockpit Foundation (2026-12-13)

## Goal

Move Momentum from v5.3.0 query dashboard toward v6 execution cockpit foundations:
pure `strategy/` (BackTestMomentum v2.0.0 parity), daily batch + regime state, purge
calibration/IRP — without touching FMS/policy SSOT bytes.

## Done

1. Git: annotated tag `v5.3.0-legacy-archive`, branch `feat/v6-execution-cockpit`,
   `.gitignore` adds `state/` and `audit/`.
2. `strategy/{rules,completed_bars,regime}.py` + contract/unit tests.
3. Removed `calibration/`, IRP assets, recalib scripts/tests; minimal `app.py` cleanup.
4. `run_daily_batch.py` with:
   - US+KR universe (`.HK` runtime exclude; `hongkong_universe.csv` kept on disk)
   - holdings union from `state/portfolio_state.json` when present
   - completed-bars guard
   - full-universe snapshot (keep `Tradeable=False`)
   - breadth history cold-start / gap backfill on **panel valid trade dates only**
     (no empty holiday rows)
   - regime JSON + parquet + `latest_meta.json`
5. `run_scan_batch.py` deprecation wrapper; `run_batch_manual.bat` single entry.
6. Verification: full pytest; `check_momentum_sync.py --strict-fms` IN SYNC;
   locked `core/fms*` / policy / KR+HK CSVs unmodified.

## Next

Phase 3-2: HTS parser, portfolio state machine, champion engine, audit logs.
