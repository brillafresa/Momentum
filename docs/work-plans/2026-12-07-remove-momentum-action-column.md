# 2026-12-07 — UI 적립/편출 액션 기능 제거 (v5.3.0)

Status: `done` · product **v5.3.0**

## Pain / Intent

실전 안정판 정리. 모멘텀 테이블의 `적립/편출` UI 액션 라벨은 백테스트 기반 실제 운용 규칙이 아니라
표시용 해석 레이어였다. 운용 판단과 표시를 분리하기 위해 UI 액션 기능 전체를 제거한다.
FMS 수식·Tradeable 분리·유니버스 정책은 건드리지 않는다.

## Removed

- `app.py`
  - 모멘텀 테이블 `적립/편출` 컬럼 (`disp[MOMENTUM_ACTION_COL] = build_fms_action_series(mom)`)
  - 도움말 "모멘텀 테이블 적립/편출" 문단
  - 세부보기 캡션 액션 표시 → `st.caption(f"**{atom.symbol}** · {atom.display_name}")`
- `config.py`: `FMS_ACTION_CUT_{HIGH,MID,EXIT}`, `FMS_ACTION_LABEL_{HIGH,MID}`
- `adapters/ui_data_bundle.py`: `MOMENTUM_ACTION_COL`, `FMS_ACTION_*`, `_as_bool_tradeable`,
  `classify_fms_action`, `build_fms_action_series`, `format_detail_view_caption`
- `momentum_table_column_order`의 액션 분기
- `tests/unit/test_momentum_table_action.py` (삭제)
- `tests/unit/test_detail_view_atom.py`의 캡션 테스트 및 미사용 import

## Kept (no behavior change)

- `symbols_for_detail_chart_scale`: 유한 FMS 기준 공유 y-range, `Tradeable=False` 제외 금지 (v5.1.2)
- `momentum_table_column_order`: `Symbol` → `FMS` → 피처 → `ΔFMS_1D`/`ΔFMS_5D` → `Tradeable` → `Filter_Status` → 나머지
- `DetailViewAtom`, `build_detail_view_atom`, `reconcile_detail_selection`
- 레버리지/인버스 정책 (`core/universe_policy.py`), KRX 스냅샷, 국내/홍콩/미국 유니버스 CSV, 감사·리포트 하네스
- FMS 수식 · `core/fms*` · 골든 순위 · `Tradeable`/`Filter_Status` · 스캔 `tradeable_only`

## Tests

- 보존 대상 2건을 `tests/unit/test_ui_table_and_scale.py`로 이동:
  - `test_detail_chart_scale_includes_not_tradeable_finite_fms`
  - `test_momentum_table_column_order_exact` (정확한 순서 고정, 액션 컬럼 부재 보장)
- 검증 명령: `python -m pytest` · `python -m harness.run_fms_snapshot` · `python -m harness.report_universe_leveraged_inverse`
- 결과 (2026-12-07): 364 passed / 1 skipped · 골든 순위 불변 · 유니버스 위반 0건 · app/batch import 55개 이름 해석 OK

## Cleanup (푸시 전)

- `app.py`: 미사용 import `save_watchlist` 제거, placeholder 없는 FMS 도움말 문자열의 `f` 접두사 제거
- 프로덕션↔하네스 경계: `app.py`/`run_scan_batch.py`/`config.py`에 Mock·fixture·하네스 import 없음 확인

## Not done (의도적)

- 역사 문서(`CHANGELOG`, 이전 work-plans, `HARNESS_RULES` v5.1.x/v5.2.x 요약)의 본문은 기록 보존을 위해 수정하지 않음. 상단 메모로만 v5.3.0 변경을 표시.
- 데이터 파일(`watchlist_*.csv`, `screened_universe.csv`) 변경 없음.
