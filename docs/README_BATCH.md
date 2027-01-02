# KRW Momentum Radar — 일일 배치 스케줄러 가이드 (Windows 11)

v6 실행 콕핏용 **일일 배치**를 Windows 작업 스케줄러로 돌리는 방법입니다. (Python 3.11 권장)

레거시 “사이드바 배치 스캔 관리 / `scan_results_*_{free|irp}`” UI·모드는 없습니다.
배치는 `state/` 스냅샷·브레드스·레짐을 갱신하고, 운용은 콕핏 탭에서 이어갑니다.

## 실행할 프로그램

- 프로그램: `run_batch_manual.bat`의 전체 경로  
  (예: `E:\Users\likedy\Projects\Momentum\run_batch_manual.bat`)
- 인수: `--no-pause` (작업 스케줄러 실행 시 **필수**)
- 내부 호출: `run_daily_batch.py` (US+KR · `.HK` 런타임 제외)

선택 인수(배치 파일에 전달 가능):

- `--no-pause` — 종료 시 키 입력 대기 없음
- `--skip-universe-update` — Finviz `screened_universe.csv` 갱신 생략

`run_scan_batch.py`는 deprecated 래퍼입니다. 신규 스케줄러는 `run_batch_manual.bat` /
`run_daily_batch.py`만 사용하세요.

## 권장 스케줄

- 트리거: 매일, 미국 정규장 마감 후 (예: 오전 6:00–6:30 KST)
- 성공 확인: `state/latest_meta.json`의 날짜 · 콕핏 상단 KR/US 기준일

## 작업 스케줄러 설정 단계

1. 작업 스케줄러 열기 → 작업 만들기
2. [일반] 탭
   - 이름: KRW Momentum Daily Batch
   - 보안 옵션: "사용자가 로그온했는지 여부에 관계없이 실행"
   - "가장 높은 수준의 권한으로 실행" 체크
3. [트리거] 탭
   - 새로 만들기 → 매일 → 시작 시간: 06:00:00 (운용에 맞게 조정)
4. [동작] 탭
   - 새로 만들기 → 프로그램/스크립트: `run_batch_manual.bat` 전체 경로
   - 인수 추가: `--no-pause`
5. [설정] 탭 (견고성)
   - "예약된 시작 시간이 지난 경우 가능한 빨리 작업 실행" 체크
   - "작업이 실패하는 경우 다시 시작": 30분 간격, 3회
   - "작업이 이미 실행 중인 경우": 새 인스턴스 시작 안 함 (권장)

## 수동 실행

- **더블 클릭**: 프로젝트 루트에서 `run_batch_manual.bat` (종료 시 키 입력 대기)
- **즉시 종료**:

```bat
cd /d E:\Users\likedy\Projects\Momentum
run_batch_manual.bat --no-pause
```

- **유니버스 갱신 생략** (실패 복구·강제 재스냅샷):

```bat
run_batch_manual.bat --skip-universe-update
```

또는 콕핏 탭 **「배치 · 연속성」** → **`[배치 강제 실행]`**.

참고: `run_batch_manual.bat`은 `venv\Scripts\python.exe`가 있으면 이를 쓰고, 없으면 시스템 `python`을 씁니다.

## 출력 / 결과 (v6)

| 경로 | 내용 |
|------|------|
| `state/latest_meta.json` | 배치 완료 메타 (기준일 · `run_at_kst`) |
| `state/daily_snapshots/` | 일일 스코어 패널 스냅샷 (`AsOf_Date`는 시장 완료일, `Bar_Date`는 실제 완료 봉) |
| `state/breadth_history.csv` | 브레드스 이력 (공백 백필) |
| `cache/market_data/` | 가격 디스크 캐시 (gitignore; warm-only probe) |

관심종목·유니버스 CSV와 같은 날 재정합용 `audit/inputs`·`audit/traces`는 continuity pack 대상이며, HTS 원본(`state/uploads`)·`cache/`는
운용 ZIP에 넣지 않습니다. 상세: [`OPERATOR_MANUAL.md`](OPERATOR_MANUAL.md) §0.

## 동작 참고

- 기본: Finviz 유니버스 갱신 후 US+KR 병합 스코어 (HK CSV는 디스크 보존·런타임 `.HK` 제외)
- **레버리지/인버스 제외:** `core/universe_policy.py` + KRX 스냅샷 `policy_data/krx_etf_tracking_multiple.csv`
- Finviz 그리드: `fv-table` / `data-ticker` (회귀 `test_finviz_screener_pagination`)
- FMS: `alive_pullback` 절대 점수 · `Tradeable`/`Filter_Status` 분리 (`core.fms`)
- 가격: 수익/FMS는 Adj Close · 거래적합성은 raw OHLC
- yfinance 레이트리밋: 지수 백오프·청크 대기 (상장폐지/`no data`는 심볼 스킵)

## 문제 해결

- **프로세스 종료 안 됨**: 스케줄러 인수에 `--no-pause` 누락
- **UnicodeEncodeError (cp949)**: bat이 `PYTHONUTF8=1` 설정. 직접 `python` 실행 시에도 권장
- **배치 실패 후 복구**: 콕핏 **「배치 · 연속성」** 강제 실행 또는 `--skip-universe-update`
- 권한: 관리자 권한으로 작업 스케줄러 실행

일일 운용(HTS 업로드·지시·검증)은 [`OPERATOR_MANUAL.md`](OPERATOR_MANUAL.md)를 따릅니다.
