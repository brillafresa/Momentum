# 2026-12-06 — 레버리지/인버스 전면 제외 + 편출 컷 0.75 (v5.2.0)

Status: `done` · product **v5.2.0**

> 이후 변경 (v5.3.0): 편출 컷 `FMS_ACTION_CUT_EXIT` 항목은 UI 액션 기능 제거로 삭제됨. 레버리지/인버스 정책·유니버스 변경은 유지. 본문은 v5.2.0 당시 기록.

## 목표

1. 미국·한국·홍콩 유니버스에서 레버리지·인버스(곱버스·롱숏 포함) ETF 제외. 수동 관심종목 추가는 제한 없음.
2. 모멘텀 테이블 `적립/편출` 편출 컷 `FMS_ACTION_CUT_EXIT` 1.5 → 0.75.

## 설계 (근거 계층, 먼저 일치 우선)

| 순위 | 근거 | 대상 |
|------|------|------|
| 1 | KRX `추적배수` ≠ `일반` | 한국 (`.KS`) |
| 2 | HKEX L&I 코드대 7200–7399 / 7500–7599 / 7700–7799 / 87200–87399 | 홍콩 (`.HK`) |
| 3 | 미국 curated + 선택적 스냅샷 티커 (정확 일치, 과거 상장폐지 대표 L&I 포함) | 미국 |
| 4 | 한글 키워드 (레버리지/인버스/곱버스/숏, N배) | 전체 |
| 5 | 펀드 문맥 영문 규칙 (`is_fund is not False`) | 전체 |

금지: 티커 배수 패턴(`0112X0.KS` 오차단), `PRO`/`INV`/`LEV` 부분문자열, 단독 SHORT/BEAR/BULL.

## 구현

- `core/universe_policy.py`, `core/krx_universe.py` (순수) · `universe_utils` re-export + 로더 방어 필터
- `policy_data/krx_etf_tracking_multiple.csv` (컬럼 `TrackingLabel`, 스크립트·로더·계약 테스트 단일 상수 `core.krx_universe.TRACKING_LABEL_COL`)
- `scripts/build_krx_etf_tracking_multiple.py`, `scripts/build_korean_etf_universes_from_krx.py`
- 유니버스 재생성: IRP 955→1090, KR 862→933 (주식 350행 보존). 과거 수동 제외 9개 재포함.
- 미국 Morningstar 스냅샷은 yfinance 0.2.65에 `ETFQuery` 부재로 미생성 (로더는 파일 존재 시 사용).

## 검증

- `tests/unit/test_leveraged_inverse_policy.py`
- `tests/unit/test_universe_loader_leveraged_inverse.py`
- `tests/contract/test_universe_csv_no_leveraged_inverse.py`
- `tests/unit/test_momentum_table_action.py` (0.75 경계)
- `python -m harness.report_universe_leveraged_inverse` (체크인 CSV 4개 제외 0건, `--demo` 엣지 케이스)
- `python -m harness.run_fms_snapshot` (FMS 골든 순위 불변)

## 근거 출처

- HKEX Stock Code Allocation Plan (2026-03-12 개정): L&I 전용 대역 07200–07399 / 07500–07599 / 07700–07799 / 87200–87399
- KRX 정보데이터시스템 [13104] ETF 전종목 기본정보 (`추적배수`; 로그인 필수 → 수동 다운로드, cp949)
- Morningstar 분류 (Yahoo `categoryname`): Trading--Leveraged/Inverse Equity 등 (스크리너 한계로 미생성)
- Finviz Overview `Industry == 'Exchange Traded Fund'` → `is_fund`

## 갱신 절차

1. KRX [13104] CSV 다운로드 → `python scripts/build_krx_etf_tracking_multiple.py --input <CSV>`
2. `python scripts/build_korean_etf_universes_from_krx.py --input <CSV> --dry-run`으로 diff 확인 후 `--dry-run` 없이 재실행
   (주식 350행 불일치 시 중단됨)
3. `python -m pytest` (계약 테스트가 재생성 결과를 검증)

## 후속

- 주기적으로 KRX [13104] CSV 재다운로드 → 스크립트 2개 재실행.
- 배치 재실행 (`scan_results/latest_*`의 구 인버스 종목 제거).
