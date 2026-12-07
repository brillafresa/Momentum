# 2026-12-05 — 모멘텀 테이블 적립/편출 컬럼

Status: `done` · product **v5.1.1**

## Pain / Intent

관심종목 모멘텀 테이블에서 순수 FMS·Tradeable만으로는 적립 금액/중단/편출
대응이 한눈에 안 보인다. UI 전용 액션 라벨을 `FMS` 바로 옆에 둔다.

## Changes (final)

### Config

- `FMS_ACTION_CUT_300K = 7.5`
- `FMS_ACTION_CUT_200K = 4.5`
- `FMS_ACTION_CUT_EXIT = 1.5`

> 이후 변경: v5.2.0 편출 컷 0.75 · v5.2.2 상수를 `FMS_ACTION_CUT_{HIGH,MID,EXIT}`로 개명하고
> 금액 라벨을 `FMS_ACTION_LABEL_{HIGH,MID}`(50만/30만)로 분리 (이 문서의 이름·금액은 v5.1.1 당시 기록).
> **v5.3.0: UI 적립/편출 액션 기능 전체 제거** (이 문서의 Config·Adapters·App 항목은 v5.3.0에서 삭제됨).

### Adapters (pure, no Streamlit)

- `classify_fms_action` / `build_fms_action_series`
- `MOMENTUM_ACTION_COL` + label constants
- `momentum_table_column_order` moved from `app.py`

### App

- `disp[적립/편출] = build_fms_action_series(mom)` before FMS `round(2)`
- Column order: FMS → 적립/편출 → features → ΔFMS → Tradeable → Filter_Status
- Help text references config cuts via f-string

### Boundary

- `core/fms*` · tradeability thresholds unchanged
- Action labels are UI-only (not written into batch scan FMS scoring)

## Harness

```bash
python -m pytest tests/unit/test_momentum_table_action.py -q
python -m pytest -q
```
