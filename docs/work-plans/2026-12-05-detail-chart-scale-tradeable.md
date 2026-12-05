# 2026-12-05 — 세부보기 공유 y-range: Tradeable 제외 철회

Status: `done` · product **v5.1.2**

## Pain / Intent

`Tradeable=False`이면서 FMS가 높은 관심종목(모멘텀 테이블 **적립중단**)을
세부 보기하면 Rebased/Drawdown 상단이 잘렸다. v5.1.0이 옛 `FMS != -999`
스케일 게이트를 `Tradeable == True`로 치환한 잔존 버그다.

## Changes (final)

- `adapters/ui_data_bundle.symbols_for_detail_chart_scale` — 유한 FMS만 포함;
  Tradeable 무시
- `app.py` 세부보기: `_is_tradeable_for_scale` 제거 → 위 헬퍼 사용
- `core/fms*` · 액션 컷 · tradeability 임계값 **불변**

## Harness

```bash
python -m pytest tests/unit/test_momentum_table_action.py -q
# includes test_detail_chart_scale_includes_not_tradeable_finite_fms
```
