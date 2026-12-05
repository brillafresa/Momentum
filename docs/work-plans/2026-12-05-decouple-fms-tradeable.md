# 2026-12-05 — FMS / Tradeable 분리 (-999 폐기)

Status: `done` · product **v5.1.0**

## Pain / Intent

거래적합성 필터(TR>30% / MED3 -7%×4일)에 걸린 종목의 FMS를 `-999`로 덮어쓰면,
이미 보유·모니터링 중인 종목의 실제 추세 에너지가 소실된다.
FMS는 순수 모멘텀 점수로 두고, 신규 편입 후보 단계에서만 `Tradeable`로 걸러낸다.

## Changes (final)

### Production

- `core/fms_features.score_production_fms_features`: `-999` overwrite 제거;
  `disqualified_symbols`는 API-compat **no-op**
- `core/fms._mom_snapshot`: `Tradeable` (bool) + `Filter_Status`; FMS는 순수 점수
- `momentum_now_and_delta`: d1/d5는 `ohlc_data=None` (순수 FMS만)
- `universe_utils.save/load_scan_results(..., tradeable_only=True)`:
  FMS threshold AND Tradeable; CSV NaN → False fail-closed; 구 CSV 폴백
- `run_scan_batch`: watchlist 실격 축소 제거 (전체 제외 집합 유지)
- `app.py`: 도움말·테이블 컬럼·진단에 Tradeable/순수 FMS 반영
  (세부보기 y-range의 Tradeable 제외는 **잘못**이었고 v5.1.2에서 철회)

### Boundary

- `PRODUCTION_ALIVE_PULLBACK_PARAMS` / tradeability 임계값 **불변**
- legacy `score_legacy_sparse_fms_features`의 `-999`는 아카이브 회귀용 **유지**
- `app.py` / `run_scan_batch.py`는 `tests/` · `harness/` 미import

## Harness

| 자산 | 역할 |
|------|------|
| `test_fms_scoring` | CRASHY Tradeable=False · FMS 유한 · OHLC 독립 |
| `test_fms_alive_pullback_production` | disqualified no-op |
| `test_scan_results_tradeable_filter` | save/load · NaN fail-closed · 구 CSV |
| `test_batch_ui_fms_paths` / `compare_batch_ui_fms` | Tradeable 일치 |
| `harness.smoke_usa_first_batch` | kept = FMS≥thr & Tradeable |

```bash
python -m pytest -q
```

## BackTestMomentum sync contract (요약)

1. Snapshot 컬럼: `FMS` (float, 순수), `Tradeable` (bool), `Filter_Status` (str).
2. FMS에 `-999` sentinel 없음; 실격은 `Tradeable == False`.
3. 신규 후보 필터: `FMS >= threshold` AND `Tradeable == True`.
4. CSV `Tradeable` NaN/미파싱 → False (fail-closed).
5. OHLC 없이 점수만 내면 전원 `Tradeable=True`, `Filter_Status="정상"`.
