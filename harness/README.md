# harness/ — 수동 시나리오 러너

pytest 밖에서 fixture·LIVE 데이터를 주입해 FMS를 눈으로 확인·디버그할 때 사용한다.
`app.py` / `run_scan_batch.py`는 이 디렉터리를 import하지 않는다.

## Offline (체크인 fixture)

```bash
python -m harness.run_fms_snapshot
python -m harness.run_fms_snapshot --no-ohlc
python -m harness.run_fms_snapshot --prices tests/fixtures/synthetic_prices_krw.csv

# 현금성 게이트: ungated vs gated 기여·ΔFMS (기본 패널 = cash_like fixture)
python -m harness.compare_cash_like_gate
python -m harness.compare_cash_like_gate --top 6

# 배치 vs UI 캘린더 경로 dFMS (동일 fixture)
python -m harness.compare_batch_ui_fms --offline

# 레버리지/인버스 제외 리포트 (체크인 유니버스 CSV는 0건이어야 함; exit 1이면 위반)
python -m harness.report_universe_leveraged_inverse
python -m harness.report_universe_leveraged_inverse --demo
```

## LIVE (수동만 · CI 금지)

```bash
python -m harness.diagnose_fms_outlier 381560.KS
python -m harness.check_relative_ranks
python -m harness.check_relative_ranks --symbols KMI SU PBR

# 동일 다운로드 → UI(coverage=0.5) vs 배치(coverage=0.9) FMS 차이 실측
python -m harness.compare_batch_ui_fms --live
python -m harness.compare_batch_ui_fms --live --limit 40 --top 20
# UI식 시장별 다운로드 vs 배치 일괄 다운로드 (연속 실행)
python -m harness.compare_batch_ui_fms --live --mirror-io --limit 40

# BackTestMomentum 편입 이력 → 미국 L&I 큐레이션 누락 감사 (읽기 전용 입력; exit 1 = 검토 후보 있음)
python -m harness.audit_backtest_buys_leveraged_inverse --cache-json audit_lookups.json
```

2026-08-05 실측: 연속 실행 시 max|dFMS|≈0.01·순위상관 1.0 → 경로 통일 보류.
상세: `docs/work-plans/2026-08-05-batch-ui-fms-path-compare.md`.

2026-08-07 (v5.0.2): 다국가 trailing ffill 오염은 `core.indicators.harmonize_calendar`
native as-of clip으로 수정. 오프라인 회귀:
`python -m pytest tests/unit/test_native_asof_calendar.py -q`
상세: `docs/work-plans/2026-08-07-native-asof-fms.md`.

2026-08-08 (v5.0.4): warm-only last-bar probe (cold miss skips probe).
LIVE smoke: `python -m harness.smoke_multi_market_batch`
USA-first: `python -m harness.smoke_usa_first_batch`
상세: `docs/work-plans/2026-08-08-cache-probe-warm-only.md`.

2026-08-08 (v5.0.3): 세부보기 DetailViewAtom + 세션 FMS 메모 + 디스크 last-bar probe.
오프라인: `python -m pytest tests/unit/test_detail_view_atom.py tests/unit/test_price_cache_freshness.py -q`
상세: `docs/work-plans/2026-08-08-detail-view-cache.md`.

2026-08-13 (v5.0.6): coverage 분모 = 컬럼 native span. 최근 IPO leading NaN은
유니온 2y 길이에 걸려 탈락하지 않음. 오프라인:
`python -m pytest tests/unit/test_native_asof_calendar.py tests/unit/test_batch_ui_fms_paths.py -q`
상세: `docs/work-plans/2026-08-13-ipo-native-span-coverage.md`.

2026-09-22 (v5.0.8–5.0.10): 모멘텀 테이블 정리·재평가 UI 제거. `NAIVE_KELLY_20D`는
도입 후 효과 미흡으로 v5.0.10에서 제거. 오프라인:
`python -m pytest tests/unit/test_fms_scoring.py -q`
상세: `docs/work-plans/2026-09-22-momentum-table-naive-kelly-ui.md`.

2026-12-06 (v5.2.0): 유니버스 레버리지/인버스 전면 제외 (`core/universe_policy.py`).
오프라인: `python -m harness.report_universe_leveraged_inverse` ·
`python -m pytest tests/unit/test_leveraged_inverse_policy.py tests/unit/test_universe_loader_leveraged_inverse.py tests/contract/test_universe_csv_no_leveraged_inverse.py -q`
상세: `docs/work-plans/2026-12-06-universe-lev-inv-exclusion-exit-cut.md`.

2026-12-06 (v5.2.1): `screened_universe.csv`는 Symbol만 있어 미국 L&I는 큐레이션으로만 걸러짐.
백테스트 매수 이력 감사로 CHAU/CWEB/SJB 보강. LIVE: `python -m harness.audit_backtest_buys_leveraged_inverse`
(Yahoo 레이트리밋 → 기본 3 workers + 백오프). 순수 헬퍼 오프라인: `python -m pytest tests/unit/test_audit_backtest_buys.py -q`.

자동 assert가 필요하면 `tests/`에 테스트를 추가한다.
상세 SSOT: [`HARNESS_RULES.md`](../HARNESS_RULES.md) §0.
