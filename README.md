# KRW Momentum Radar

⚡ **KRW Momentum Radar v6.1.23**은 BackTestMomentum v2.1.0 T2 챔피언 규칙을 따르는 **4탭 실행 콕핏**(HTS 정합 · 지시 · 검증/감사 · 배치/연속성)입니다. FMS alive_pullback SSOT는 v5와 동일합니다. 매일 절차는 [`docs/OPERATOR_MANUAL.md`](docs/OPERATOR_MANUAL.md)를 따릅니다.

## 주요 기능 (v6.1.23 현재)

레거시 Radar UI(가속 보드·RV 이동맵·사이드바 탐색/스캔)는 v6에서 제거되었습니다.
현재 제품은 **실행 콕핏**입니다. 매일 절차는 [`docs/OPERATOR_MANUAL.md`](docs/OPERATOR_MANUAL.md).

### 4탭 실행 콕핏

| 탭 | 역할 |
|----|------|
| **오늘의 실행** | HTS CSV 1차 업로드(0621·0655·0632·9453·8570·9380) → 정합·후보 심사(3개월 차트 · 종목명+종목코드 · 후보 가격은 한 번에 캐시 · Skip한 후보는 거부됨으로 남고 차순위는 지시서와 같이 심사 패널에 오름) → 지시서 확정·체크리스트(체크는 한 번만 화면 갱신) → 확정 취소(검증 전·pre 스냅샷 있을 때) → 2차 이행 검증(아침 1차 잔고·`pre_holdings`). 새 정합은 이전 체크를 지우고, 새로고침은 현재 라운드 체크를 유지. 확정 뒤에는 후보 심사가 접힌 패널 |
| **포트폴리오 현황** | 보유 비교 차트(KRW) · 세부 종목(FMS 순위 셀렉트·▲/▼/⏬·EMA/MED3/Drawdown) |
| **이력 · 감사 · 설정** | 세션 이력 · 이행률·패리티 감사 · 설정 |
| **배치 · 연속성** | 배치 강제 실행 · 운용데이터 스냅샷/복원(`ops_handoff_*.zip`) · 운용 성과 분석 ZIP |

### 전략 · 배치 · 연속성

- **챔피언 규칙**: `strategy/` 순수 엔진 (레짐 게이트 · HTS 슬롯 검증 · 예약 상계 · 주문 계획/검증). v6.1.0부터 T2 재무장: 부분 트레일 체결 뒤 `prev_hwm`을 저장하고, MED3가 그 값을 **넘고** 평단 대비 +10%일 때만 다시 무장. `trailing_sold`는 전량 청산 전까지 추가매수를 막음. v6.1.15부터 무장은 매일 당일 MED3로 재평가하고, 신규 체결 종목은 매수 뒤 종가만 MED3에 씀. v6.1.16부터 당일 Low는 직전 HWM × 0.93과 비교하고, HWM은 그 검사 뒤에만 당일 MED3로 올림. v6.1.17부터 2차 검증은 예약의 시장가·주수와 감시주문의 주문유형·이상조건·트레일링스탑까지 확인. v6.1.18부터 순수 현금이 매수(10% 버퍼)에 부족하고 외화 자동 RP가 있으면 지시서에 RP 매도 줄이 매수보다 먼저 나옴. v6.1.19부터 당일 Low는 직전 세션 무장·HWM만으로 보고, 같은 날 확정 뒤 재정합은 확정 직전 원장에서 다시 계산하며, 가격유형·수량이 다른 예약은 취소 후 재지시함. v6.1.20부터 같은 날 수량 감소는 직전 확정 지시서의 놓친 트레일 또는 8570/9380 감시주문 소멸이 있을 때만 트레일 체결로 보고, 재정합 출발점은 세션 확정 플래그가 아니라 오늘 유효한 확정의 pre 원장임. v6.1.21부터 놓친 트레일 매도가 수량을 줄이지 않았으면 체결로 잠그지 않고, 감시가 없고 보유가 남으면 다시 등록함. v6.1.22부터 운용 연속성 ZIP은 같은 날 재정합에 쓰는 `audit/inputs`·`audit/traces`를 포함하고, 복원 시 대상 PC의 audit를 스냅샷으로 맞춤. HTS CSV는 복원 후 다시 올림. v6.1.23부터 휴장으로 시장 AsOf만 전진하고 완료 봉(`Bar_Date`)이 그대로이면 이미 평가한 트레일을 다시 발화하지 않음. 새 거래일 봉이 사전 스톱을 깨면 발화는 유지함
- **HTS 가용현금 (v6.1.2)**: 0655 D+2에 0621 외화 자동 RP(이름에 `자동매수형` 또는 코드가 `USDRP`로 시작) 평가금액을 더해 가용현금·평가자산으로 씀. 행이 없거나 평가가 0이면 0655만 사용. 일반 RP·채권·USD 통화행·2563은 보유에서 제외하고 현금에 넣지 않음. 정합 요약은 자동 RP 금액이 양수일 때만 `(외화자동RP +N원 포함)` 표시
- **일일 배치**: `run_daily_batch.py` / `run_batch_manual.bat` — US+KR FMS 패널 · breadth · `state/` 스냅샷 (`latest_meta.json`)
- **운용 성과 원장**: `state/ops_performance/YYYY-MM.jsonl` (확정·확정 취소·검증 시 append; continuity ZIP 포함)
- **관심종목**: FREE 단일 `watchlist_free.csv` (IRP 모드 제거)
- **유니버스**: Finviz 미국 + 한국(KOSPI200/KOSDAQ150+국내 1배 ETF). `hongkong_universe.csv`는 디스크 보존·런타임 배치/전략은 `.HK` 제외
- **레버리지/인버스 제외**: `core/universe_policy.py` (KRX 추적배수 · HKEX L&I 코드대 · 미국 curated · 이름 규칙)
- **FMS SSOT**: 3M `alive_pullback` (`core/fms*`). 거래적합성은 `Tradeable`/`Filter_Status` (FMS에 `-999` 덮어쓰기 없음)

## 🚀 빠른 시작

### 로컬 실행

Windows (권장)

```bat
:: 저장소 클론 후 프로젝트 폴더에서
start.bat
```

일반(수동) 방법

```bash
# 저장소 클론
git clone <repository-url>
cd Momentum

# 가상환경 생성/활성화 및 의존성 설치 (Python 3.11 권장)
py -3.11 -m venv venv || python -m venv venv
./venv/Scripts/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt

# 애플리케이션 실행 (포트 8501 사용 권장)
streamlit run app.py --server.port 8501
```

### Streamlit Cloud

공개 저장소·운용 원장 분리 원칙상 **실행 콕핏은 로컬/사설 PC 기준**입니다.
원장(`state/`·HTS CSV·`ops_handoff*.zip`)을 Cloud에 올리지 마세요. 배포 메모는 [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md).

## 포함된 시장 (배치·유니버스)

### 미국 (USD)

- Finviz 스크리닝 → `screened_universe.csv` (레버리지/인버스 제외)
- 게이트/브레드스 등에 VOO 등 지수 ETF 사용

### 한국 (KRW)

- KOSPI 200 + KOSDAQ 150 + 국내 기초시장 1배(`추적배수=일반`) ETF → `korean_universe.csv`
- 레버리지·인버스·롱숏 ETF 제외 (IRP 전용 유니버스 CSV는 v6에서 제거)

### 홍콩 / 기타

- `hongkong_universe.csv`는 디스크에 보존·수동 관리 가능하나, **일일 배치·전략 런타임은 `.HK` 제외**
- 일본 등 개별 티커는 전략 제외·현금성 노이즈 처리 대상일 수 있음 (예: 2563.T)

## 일일 배치 · 스케줄러 (요약)

- 권장 진입점: `run_batch_manual.bat` → `run_daily_batch.py` (US+KR · 레짐 · `state/` 스냅샷)
- 콕핏 **「배치 · 연속성」** 에서 강제 실행·운용 ZIP pack/unpack·성과 분석 ZIP
- Windows 작업 스케줄러: [`docs/README_BATCH.md`](docs/README_BATCH.md) (`--no-pause`)
- FMS/필터 SSOT는 앱·배치 동일 (`core/fms.py` · `core/fms_features.py`)
- `run_scan_batch.py`는 **deprecated 래퍼**(스케줄러 호환용). 신규는 `run_daily_batch.py`만 사용

## FMS (Fast Momentum Score)

v5에서 승격된 **3M `alive_pullback` 절대 점수**가 production SSOT입니다.
관심종목 상대 Z / 현금성 게이트 / UI 재보정 워크플로는 production 경로에 없습니다.

- 가산: 최근 구간 수익·`MID_DIP_RECOVERY`·이전 지지·`R_3M` softplus 바닥·상승일·grind 등
- 감점: 최근 약세 시 `STALE_AFTER_RUN`, `RECENT_JUMP_SHARE_5D`
- 거래적합성: `Tradeable` / `Filter_Status` (v5.1.0+, FMS에 `-999` 없음)
- SSOT: `core/fms_features.py` (`PRODUCTION_ALIVE_PULLBACK_PARAMS`) · orchestration `core/fms.py`
- **재보정 UI·`calibration/`·루트 `fms_recalib_*`는 v6에서 삭제.** 실험은 `scripts/`/`harness/`만, 승인 전 core에 섞지 않음

## 기술 스택

- **Frontend**: Streamlit
- **Data**: yfinance (Yahoo Finance API), finvizfinance (Finviz 스크리닝)
- **Visualization**: Plotly
- **Data Processing**: Pandas, NumPy
- **Timezone**: pytz (KST 기준)

## 📝 버전 히스토리

### v6.1.23 (현재)

- **휴장일 트레일 재발화 방지**: 배치 스냅샷에 실제 완료 봉 날짜 `Bar_Date`를 남긴다. 휴장으로 `AsOf_Date`만 전진하고 봉이 그대로이면, 이미 평가한 저가·고점으로 놓친 트레일을 다시 내지 않는다. 새 거래일 봉에서 사전 무장·사전 HWM×0.93을 깨면 발화는 그대로다. 같은 봉 스킵과 `row_asof` 결측 시 비스킵은 유지한다.

### v6.1.22

- **핸드오프 재현**: 운용 연속성 ZIP이 같은 날 재정합에 쓰는 `audit/inputs`(확정 직전 원장·아카이브 8570/9380)와 `audit/traces`(확정 지시서)를 포함한다. 복원 시 ZIP에 audit가 있으면 대상 PC의 기존 audit를 지우고 스냅샷 audit로 맞춘다. 복원 직후 화면은 스냅샷 세션을 보여 주고, HTS CSV를 다시 올린 뒤 같은 입력으로 재정합하면 원본과 같은 지시가 나와야 한다. HTS 원본 CSV는 계속 ZIP에 넣지 않는다. audit가 없는 옛 ZIP도 복원되지만, 그때 같은 날 재정합은 원본과 달라질 수 있다.

### v6.1.21

- **미체결 트레일 잠금 해제**: 놓친 트레일 매도를 지시·확정한 뒤에도 보유 수량이 줄지 않았으면 체결로 보지 않는다. 감시주문이 없고 종목이 다시 무장되면 감시 **등록**이 나온다. 수량이 실제로 줄어든 부분 체결은 T2 대기를 유지한다. 같은 날 수량 감소를 트레일 체결로 보는 근거(확정 지시서의 놓친 트레일 또는 감시주문 소멸)는 v6.1.20과 같다.

### v6.1.20

- **트레일 체결 오인 방지**: 같은 날 다시 정합할 때 사전 무장 종목의 수량 감소는, 직전 확정 지시서에 놓친 트레일 긴급매도가 있었거나 8570/9380 감시주문이 실제로 사라졌을 때만 트레일 체결로 본다. 예약 분할매도·강제순환 매도로 수량만 줄고 감시주문이 남아 있으면 일반 매도로 둔다.
- **같은 날 재정합 출발점**: 지시서를 확정한 뒤 같은 날 다시 정합하면, 세션의 확정 여부와 관계없이 오늘 유효한 마지막 확정의 `portfolio_state_pre.json`에서 다시 계산한다. 두 번째 재정합도 같다. 확정을 취소해 되돌린 뒤에는 현재 원장을 출발점으로 쓰고, 다시 확정한 뒤에는 그 마지막 확정의 pre를 쓴다.

### v6.1.19

- **트레일링 발화 시점**: 당일 저가는 어제 무장 여부와 어제 고점만으로 본다. 오늘 MED3로 무장하거나 T2를 재무장한 뒤에 저가를 보지 않는다. 어제 비무장이면 오늘 긴급매도가 없고, 어제 무장이면 오늘 MED3가 빠져도 저가가 스톱을 건드리면 놓친 트레일이 난다. T2 재무장 당일에는 저가에 소급하지 않는다.
- **같은 날 재정합**: 확정 뒤에는 `portfolio_state_pre.json`에서 현재 0621과 다시 정합한다. 보유가 그대로이면 확정 때 지시서가 다시 나오고, 긴급매도가 체결되어 수량이 줄었으면 그 매도 지시는 빠진다. 확정 직전 원장이 없을 때만 `last_trail_asof`로 이미 평가한 세션을 건너뛴다.
- **예약 상계**: 시장가 지시인데 예약이 보통가이거나 수량이 다르면 지시를 빼지 않고, 해당 살아 있는 예약을 취소한 뒤 시장가로 다시 넣는다.

### v6.1.18

- **외화 자동 RP 매도**: 가용현금에 포함된 자동 RP를 빼 순수 현금을 구하고, 당일 매수와 살아 있는 매수 예약에 10% 버퍼를 더한 금액이 부족하면 RP 매도 지시가 나온다. 취소하라고 한 매수 예약은 필요 현금에서 뺀다. 2차 검증은 RP 평가 감소를 확인한다.

### v6.1.17

- **예약 이행 검증**: 0632/9453 살아 있는 예약은 시장가 지시일 때 가격유형·가격조건이 시장가여야 하고, 예약 수량 합이 지시 주수와 같아야 한다. 가격유형이 비어 있는 옛 데이터는 기존처럼 통과한다. 지정가 지시는 시장가를 강제하지 않는다.
- **감시주문 이행 검증**: 8570/9380은 감시가·주수에 더해 주문유형이 시장가인지, 이상조건과 트레일링스탑이 미설정인지 확인한다.

### v6.1.16

- **트레일링 놓침 선후**: 당일 저가는 직전 고점(HWM)×0.93과만 비교한다. 고점은 그 검사가 끝난 뒤에만 당일 MED3로 올린다. 정합 단계에서 고점을 먼저 올려 실제로는 직전 감시가를 터치하지 않았는데 긴급매도가 나가던 경우를 막는다.
- **Skip 자동 해제**: 같은 날 Skip해 둔 후보는 해당 시장 완료 기준일이 전진하면 그 시장만 Skip이 풀린다. 다른 시장 Skip은 그대로다.

### v6.1.15

- **당일 MED3 무장 재평가**: 첫 트레일 전과 T2 재무장 뒤 모두 매일 당일 MED3 ≥ 평단×1.10으로 무장을 판정한다. 하락하면 감시주문이 삭제되고, 회복하면 기존 고점으로 다시 등록된다. T2 돌파 대기는 `trailing_disarmed`에 따로 저장한다.
- **신규 체결 종목의 매수 후 MED3**: 신규 편입 플레이스홀더에 `entry_market_asof`를 남기고, 체결 뒤에는 그 이후 완료 종가만 `post_entry_closes`에 쌓아 MED3를 계산한다. 기존 보유 종목은 스냅샷 MED3를 유지하고, 옛 원장의 미체결 플레이스홀더도 매수 후 종가부터 쌓는다.

### v6.1.14

- **장 마감 뒤 예약 만료**: 해당 시장이 마감되면 실행 종료일이 마감일 이하인 0632/9453 예약은 더 이상 살아 있지 않다. 다음 매도 지시와 분할 경과일은 다시 진행되고, 2차 검증은 만료 행만으로 `RESERVED_OK`를 주지 않는다. 아침에는 달력 오늘이 아니라 직전 완료 세션을 예약 기준으로 쓴다.

### v6.1.13

- **예약매수 취소 이행 검증**: 2차 업로드에서 예약매수 취소 줄을 확인하고, 취소·삭제는 `취소OK`로 본다. 해당 0632/9453을 올리지 않으면 통과하지 않는다. 새로고침은 확정 지시서를 다시 계산한 계획으로 바꾸지 않는다.

### v6.1.12

- **예약매수 취소 경고 제거**: 정합 요약과 지시서 상단의 취소 필요 건수 경고를 없애고, 지시서의 예약매수 취소 체크 줄만 남긴다.

### v6.1.11

- **예약매수 취소 지시 줄**: 매도 지시와 예약매수가 겹치면 지시서에 0632/9453 취소 줄이 생기고, 취소한 뒤 체크한다. 전량 매도 지시와 겹쳐도 줄이 나온다.

### v6.1.10

- **매도 지시와 예약매수 충돌**: 보유 종목에 살아 있는 매수 예약이 있는데 매도 지시가 나오면, 매도 결정은 유지하고 예약매수를 먼저 취소하라는 경고를 지시서와 정합 요약에 보여 준다.

### v6.1.9

- **Skip 차순위 후보·차트**: 후보를 Skip하면 다음 순위 후보가 심사 패널과 매수 지시서에 같이 오른다. Skip을 해제하면 원래 후보가 돌아오고 밀려났던 차순위는 빠진다. 새 후보 차트는 아직 없는 가격만 받고, 데이터를 못 받으면 안내 문구를 보여 준다.

### v6.1.8

- **미체결 매수 슬롯 · 강제순환 가드**: 아직 체결되지 않은 매수 예약은 IN 슬롯을 차지한다. 같은 날 다시 정합하거나 시장 기준일이 그대로이면 강제순환을 다시 하지 않는다. 확정을 취소하면 강제순환을 다시 계산할 수 있다.

### v6.1.7

- **신규 후보 종목명**: 캐시에 없는 신규 편입 후보의 빠진 이름만 조회해 저장한다. 지시서 매수 줄은 `TICKER(Name)`이고, 후보 캡션은 종목코드와 이름을 함께 보여 준다. 조회에 실패하면 티커만 표시한다.

### v6.1.6

- **분할매도 경과일**: 같은 시장 기준일·같은 날 재확정·0632/9453 미체결 매도 예약에서는 `liquidation_days_passed`가 오르지 않는다. 시장 기준일이 지난 시장만 +1. 재편입·신규 OUT은 `last_liq_asof`를 비운다. 부풀어 오른 경과일은 `scripts/repair_liquidation_days.py`로 점검한다(기본 dry-run).

### v6.1.5

- **확정 취소 · Skip 후보 유지**: 확정 뒤 이행 검증 전이고 `portfolio_state_pre.json`이 있으면 `[확정 취소 (다시 검토)]`로 원장을 되돌리고 다시 심사할 수 있다. Skip한 후보는 패널 아래 「종목명 · 거부됨」으로 남고, Skip을 끄면 원래 후보로 돌아온다.

### v6.1.4

- **지시서 체크·후보 차트 성능**: 후보 심사 차트는 종목별 재다운로드 없이 포트폴리오와 같은 6시간 캐시로 한 번에 받는다. 지시서 체크박스는 저장을 먼저 끝낸 뒤 화면을 한 번만 다시 그린다. 지시서 최종 확정 뒤에는 후보 심사가 접힌 패널이고 Skip은 잠긴다.

### v6.1.3

- **같은 날 재정합 체크리스트**: `[정합 및 지시 분석 실행]`이 새 지시서를 만들면 이전 체크를 지운다. 같은 종목·같은 주수가 오후에 다시 나와도 아침 체크가 넘어가지 않는다. 브라우저 새로고침(F5)과 지시서 최종 확정 뒤 재렌더는 진행 중인 라운드의 체크를 유지한다. 후보 Skip은 계획에서 빠진 항목만 체크를 해제한다.

### v6.1.2

- **외화 자동 RP 가용현금**: 야간 자동매수 구간(영업일 16:00~다음 영업일 01:00)에서 0621 `외화예탁금 자동매수형(RP)(USD)` / `USDRP*` 평가금액을 0655 D+2 현금에 더한다. 행이 없거나 평가가 0이면 0655만 사용. 일반 외화RP·채권·USD 통화·2563은 제외. 정합 요약은 금액이 양수일 때만 `(외화자동RP +N원 포함)` 표시

### v6.1.1

- **결정 스냅샷 raw Close**: 배치 스냅샷 `MED3`/`EMA20`/`EMA50`은 OHLC raw Close로 계산. FMS·`Close_KRW`는 Adj Close. `Close`/`Low`는 raw. MED3는 당일 완료 종가를 포함(감시주문은 다음 세션용). 원장 `entry_date`는 콕핏 초기화일이라 매수일 필터를 쓰지 않음. 정합 `prior_snapshot`은 None(부분 매도를 트레일 체결로 오인하지 않음; 야간 체결은 0621)

### v6.1.0

- **T2 트레일 재무장**: 첫 발화는 기존과 같고, 확인된 부분 체결 뒤 그날 HWM을 `prev_hwm`에 저장한 다음 HWM을 MED3로 리셋. 비무장 동안에도 HWM은 MED3를 따라감. 재무장 조건은 `MED3 > prev_hwm` **그리고** `MED3 >= 평단×1.10`(같으면 재무장 없음). 재무장 뒤에는 감시주문을 다시 등록할 수 있으나 추가매수는 전량 청산 전까지 잠금. `prev_hwm` 없는 옛 `trailing_sold` 원장(예: 현재 안랩)은 전량 청산 전까지 잠금 유지. 옛 JSON은 `prev_hwm` 없이 로드됨

### v6.0.12

- **9380 USD 감시가**: 카이로스 `이하조건`의 `USD 17.8500` 형식을 숫자로 읽어 이행 검증과 다음 정합이 맞는 감시주문을 불일치·정정으로 보지 않음

### v6.0.11

- **VOO 게이트 FX 1회**: KRW 패널 VOO에 환율을 다시 곱하지 않음
- **OHLC 결측 Close**: US `Close`를 KRW 종가로 대체하지 않고 NaN으로 두어 하드스톱·Group 1이 통화를 섞지 않음
- **R_1M**: native Close 21행 비율. KRW/FX 경로 수익을 쓰지 않음
- **빈 당일 breadth**: 이력 마지막 행을 재사용하지 않고 `BRAKE_ZERO`
- **US 0621 FX 결측**: USD 명목을 `cost_basis_krw`로 저장하지 않고 경고

### v6.0.10

- **미국 스냅샷 통화 정합**: 배치 스냅샷의 `MED3`/`EMA20`/`EMA50`을 OHLC `Close`/`Low`와 같은 native 통화로 계산. `Close_KRW`/`FX_to_KRW`와 FMS·Tradeable 입력은 KRW 패널을 유지

### v6.0.9

- **2차 이행 검증**: 아침 1차 잔고와 `pre_holdings`를 쓰고, 없으면 2차 잔고로 대체하지 않고 중단
- **후보 심사 차트**: 3개월 창 · 종목명과 종목코드를 함께 표시

### v6.0.8

- **세부 종목 selectbox**: `index=` + session_state 이중 초기화 경고 제거 (session_state만 사용)

### v6.0.7

- **세부 종목 내비**: ▲/▼/⏬를 `on_click`으로 전환 — selectbox 키를 위젯 생성 후에 바꾸던 Streamlit 오류 수정

### v6.0.6

- **세부 종목 UI**: 제목 분리 · 셀렉트와 ▲/▼/⏬를 한 줄로 정렬

### v6.0.5

- **보유 비교 · 세부**: v5식 레전드 여백·표시명, FMS 순위+종목명 셀렉트, 패널 캐시로 티커 전환 가속, 기본 기간 3M

### v6.0.4
- **HTS 슬롯 오탐 수정**: Kairos 0632(`거래소=KRX`, 종목코드 없음)를 9453으로 오인하지 않음 · 빈 9380 헤더를 8570으로 오인하지 않음

### v6.0.3
- **HTS 슬롯 검증**: 1·2차 업로드에서 잘못된/유사 CSV fail-closed
- **예약·게이트**: 예약 실행일 우선·과거일 제외 · BRAKE_ZERO 해제 후 live gate로 매수 재개

### v6.0.2
- **운용 성과 원장**: 지시 확정·이행 검증 시 `state/ops_performance/YYYY-MM.jsonl` append-only 기록 (continuity ZIP 포함) · 「배치 · 연속성」에서 기간별 분석 ZIP 다운로드

### v6.0.1
- **복원 UX**: 연속성 ZIP에 HTS uploads 미포함(의도) → 0621·0655 재업로드 vs 저장본 재실행 안내 분기
- **4탭 콕핏**: 상단 메트릭 유지 · 배치 강제/운용 스냅샷·복원을 **「배치 · 연속성」** 탭으로 이동

### v6.0.0
- **3탭 실행 콕핏 정식 릴리스**: HTS 정합·후보 심사·지시 체크리스트·2차 검증 / 포트폴리오 차트 / 감사·설정
- `strategy/` 순수 엔진 + `ui/charts`·`session_store` + Layer 3–4 감사 (`audit_report`, `audit_live_vs_backtest`)
- **`docs/OPERATOR_MANUAL.md`** 기계적 일일 운용 매뉴얼; Kairos CSV·지시서 UX·배치 격리 채점 핫픽스
- FMS/정책 SSOT·KR/HK CSV 불변; 레거시 Radar(가속보드·RV맵·탐색) UI 제거

### v5.3.0
- **UI `적립/편출` 액션 기능 제거**: 모멘텀 테이블 `적립/편출` 컬럼, 컷·금액 라벨 상수(`FMS_ACTION_*`), `classify_fms_action` / `build_fms_action_series`, 세부보기 캡션의 액션 표시 삭제. 세부보기 캡션은 `종목코드 · 종목명`으로 복원
- 유지: 레버리지/인버스 정책·감사 하네스, KRX 스냅샷·국내 유니버스, FMS/Tradeable 분리, 세부보기 공유 y-range(`symbols_for_detail_chart_scale`), 모멘텀 테이블 컬럼 순서(`FMS` → 피처 → ΔFMS → `Tradeable` → `Filter_Status`)
- 수식·스캔·유니버스 데이터 불변

### v5.2.2
- **`적립/편출` 적립 금액 상향**: 라벨 30만/20만 → **50만/30만** (FMS 컷 7.5/4.5/0.75 불변). 상수를 금액이 아닌 순위로 명명: `FMS_ACTION_CUT_{HIGH,MID,EXIT}`, 금액 라벨은 `config.FMS_ACTION_LABEL_{HIGH,MID}` 한 곳에서 관리

### v5.2.1
- **미국 L&I 큐레이션 보강**: BackTestMomentum 편입 티커 955개 감사 결과 누락 3개(CHAU, CWEB, SJB)를 `CURATED_US_LEVERAGED_INVERSE`에 추가. 추가 누락 없음. 정책 구조·컷·CSV 불변

### v5.2.0
- **레버리지/인버스 ETF 전면 제외**: 근거 계층 정책 `core/universe_policy.py` (KRX `추적배수` → HKEX L&I 코드대 → 미국 curated/스냅샷 티커 → 한글 키워드 → 펀드 문맥 영문 규칙). 과거 상장폐지 대표 L&I(TVIX, XIV, UGAZ, DGAZ, JDST, GASL, GASX 등) 포함
- **국내 ETF 유니버스 갱신**: KRX 스냅샷(`policy_data/krx_etf_tracking_multiple.csv`, 컬럼 `TrackingLabel`)로 `korean_etf_univers.csv`(IRP) · `korean_universe.csv` 재생성; 과거 수동 제외 9개 규칙 일관성 위해 재포함
- **`적립/편출` 편출 컷**: `FMS_ACTION_CUT_EXIT` 1.5 → **0.75** (컷 7.5/4.5/0.75)

### v5.1.3
- **세부보기 캡션**: 종목코드·종목명 + FMS + 적립/편출 상태

### v5.1.2
- **세부보기 스케일**: `Tradeable=False`(적립중단)도 유한 FMS면 공통 y-range에 포함

### v5.1.1
- **모멘텀 테이블 `적립/편출`**: FMS 직후 30만/20만/적립중단/편출 (config 컷 7.5/4.5/1.5; v5.2.0부터 편출 컷 0.75; v5.2.2부터 라벨 50만/30만)

### v5.1.0
- **FMS / Tradeable 분리**: 거래적합성 실격 시 `FMS=-999` 덮어쓰기 폐기. 순수 alive_pullback FMS 유지 + `Tradeable` bool
- 스캔 저장/로드 `tradeable_only=True`; 배치 watchlist 실격 재유입 제거; ΔFMS용 d1/d5는 OHLC 생략

### v5.0.15

- 반복적 하방리스크: **종가 MED3(3일 중앙값)** 대비 -7% (20일 내 ≥4일 실격; SMA5 대체)
- MED3 SSOT: `core.indicators.rolling_close_median` (차트·필터 공유; FMS 입력 아님)
- 검증: `test_tradeability` · `test_tradeability_debug_info` · `test_fms_scoring`

### v5.0.14

- 세부 보기 Rebased 차트 추세선: **5일 MA → MED3**(3일 종가 중앙값). 당시 UI 오버레이만; 필터는 v5.0.15에서 MED3 정렬
- 검증: `test_detail_chart_med3`

### v5.0.13

- Finviz 스크리너 HTML이 `fv-table` 그리드로 바뀌어 FREE 배치 유니버스 갱신이 0건으로 실패하던 문제를 수정
- 총건수는 `.fv-table_toolbar-count`, 티커는 `data-ticker`, 컬럼명은 기존 Overview(`Ticker`/`Price`/`Change`)와 동일
- 검증: `test_finviz_screener_pagination`

### v5.0.12

- 반복적 하방리스크: **종가 SMA5(최신 가용, shift 없음)** 대비 -7% (20일 내 ≥4일 실격; **v5.0.15에서 MED3로 대체**)
- 검증: `test_tradeability` · `test_tradeability_debug_info` · `test_fms_scoring`

### v5.0.11

- 반복적 하방리스크: 전일종가 대비 → **전일까지 종가 SMA20** 대비 -7% (20일 내 ≥4일 실격)
- 검증: `test_tradeability` · `test_tradeability_debug_info` · `test_fms_scoring`

### v5.0.10

- `NAIVE_KELLY_20D` 전면 제거 (계산·표 컬럼·정렬 옵션·테스트)
- 검증: `test_fms_scoring` (컬럼 부재) · 전체 pytest

### v5.0.9

- 정렬 기본값: **FMS(현재)** (당시 나이브 켈리는 선택 항목 2번째였음; v5.0.10에서 제거)
- 검증: `test_fms_scoring` 골든 순위(FMS desc)

### v5.0.8

- 모멘텀 테이블: 표 전용 `R_1W`/`R_YTD`/append `R_4M` 제거; `NAIVE_KELLY_20D` 추가
- 미사용 관심종목 재평가 UI 제거; 캐시 초기화 버튼을 도움말 위로 이동
- Dead `ytd_return` 제거 (FMS/운영 경로 미사용)
- 검증: `test_naive_kelly` · FMS 골든 · 전체 pytest · app/batch import

### v5.0.6

- 최근 IPO(LBRX/VIA)가 유니온 2y coverage에 걸려 「데이터 부족」으로 탈락하던 문제 수정
- `harmonize_calendar` coverage를 컬럼 native span 밀도로 변경
- 검증: `test_native_asof_calendar` · `test_batch_ui_fms_paths` · 전체 pytest

### v5.0.5

- 배치 1y 캐시를 UI 2y 요청에 HIT하던 period 불일치 수정 (ITGR 등 「데이터 부족」 탈락)
- 검증: `cache_covers_request` pytest · UI ITGR 보드/차트

### v5.0.4

- 캐시 adapter cold-path probe 제거 → 배치 시 미국 청크 레이트 실패로 USA가 신규탐색에서 사라지던 문제 수정
- 검증: `test_price_cache_freshness` · `harness.smoke_multi_market_batch` · `harness.smoke_usa_first_batch` · FREE 풀 배치/UI

### v5.0.3

- 세부보기 DetailViewAtom(심볼↔차트 원자 결합) + 세션 FMS 메모
- 배치·UI 공유 디스크 캐시 + last-bar probe 신선도

### v5.0.2


- **수정**: 다국가 패널 `harmonize_calendar`가 종목별 마지막 실거래일 너머로 ffill하던
  trailing phantom 봉을 제거 (컬럼별 native as-of). KR/US/HK 어느 쪽이 앞서도 SEG_* 창이
  밀리지 않음 (ITGR: UI 10.24 → 배치와 동일 ~5.15).
- `returns_pct` / `last_vol_annualized` / `ytd_return`도 컬럼별 last valid 기준으로 통일.
- 회귀: `tests/unit/test_native_asof_calendar.py`

### v5.0.1

- **배치 v5 절대 FMS 문구/게이트**: watchlist≥2 “relative-FMS” 중단 제거 (관심종목 비어도 스캔 계속)
- **배치↔UI 경로 ΔFMS 하네스**: `harness/compare_batch_ui_fms.py` + unit 계약 (연속 실행 시 max|d|≈0.01·순위 불변 → 경로 통일 보류)
- **문서**: README_BATCH / TODO / work-plans / HARNESS_RULES 동기화; v5 ops 잔차 라운드 보류

### v5.0.0

- **alive_pullback 원점 재피팅 승격**: NL→SEG_*→비선형 MC 후보를 production SSOT로 적용
- 절대 경로 점수(관심종목 상대 Z / 현금성 게이트 제거); `-999` 거래적합성 유지
- 하네스: `test_fms_alive_pullback_production`, `test_nonlinear_mc_features`, residual plot 호환

### v4.7.0

- **관심종목 상대 Z-score 복원**: 각 축을 현재 계좌모드 관심종목의 평균·표준편차로 정규화
- 앱은 현재 관심종목끼리, 배치는 신규 후보를 현재 관심종목 기준으로 평가
- `FMS=0`은 고정 development 기준이 아니라 현재 관심종목의 상대 기준선
- reference 변경·자기 참조 centering·배치 port parity 회귀 하네스 추가

### v4.6.1

- **현금성 경로 게이트**: 저수익 ∧ 초저변동 ∧ 고R²일 때 품질 축의 양의 보너스만 억제 (`R_3M`·감점 불변)
- KOFR/CD금리/머니마켓 ETF가 v4.6.0에서 상위권을 독점하던 분포 외삽 수정
- 승인 80종 캘리브레이션 패널 점수는 bit-identical 유지
- 하네스: `test_fms_cash_like_gate.py`, `harness/compare_cash_like_gate.py`

### v4.6.0

- 최신 80종 정답셋의 zero-based sparse-linear FMS를 production으로 승격
- 10개 3M-window 축, 고정 normalization, ±4 clip을 `core/fms_features.py` SSOT로 적용
- 앱·배치·feature-frame scorer parity와 거래적합성 `-999` 유지
- 좌측 도움말과 재보정 문서를 실제 production 수식에 맞게 갱신

### v4.5.1

- **FMS 최근 우상향 튜닝**: 연속 상승 시 `r1_bad` 면제, R² quality soft gate(0.80), `w_recent`/`w_ema_shape` 소폭 상향
- **UI**: 좌측 [도구 및 도움말] FMS 설명을 동일 게이트/단기 연속 축에 맞춤
- **하네스**: `test_fms_recent_continuation.py`

### v4.5.0

- **FREE 모드 홍콩 유니버스**: `hongkong_universe.csv` (HSI·HSCEI·HSTECH, 108종) + HKD→KRW FX 경로
- **Finviz 페이지네이션 복원력**: 마지막 페이지 hang 방지 (`finviz_screener_view_resilient`)
- **하네스**: `test_hk_*`, `test_finviz_screener_pagination` 추가

### v4.4.9

- **음수 Adj Close FMS 폭증 수정**: 비양수 가격 마스킹으로 `381560.KS`류 Yahoo 글리치에서 FMS 수십~백 단위 이상치 차단

### v4.4.8

- **세부보기 Drawdown y축 통일**: 관심종목 전체 기준 고정 y-range (상단 가격 차트와 동일 정책)
- **UI**: `관심종목 초기화` 버튼 제거
- **운영 데이터 커밋**: watchlist·screened_universe는 변경 시 항상 커밋에 포함 (SSOT)

### v4.4.7

- **FMS 장기 축 6M→4M**: `R_4M`(84거래일); 게이트/quality는 복리·√t 매핑; 사전필터 Quarter/Half Up(>0%)
- **골든 순위 유지** (합성 fixture): TREND_UP > MILD_UP > FLAT > CRASHY(-999)

### v4.4.6

- **tune `fms_score` → core 파라미터 주입**: `FmsScoreParams` / `production_fms_score_params()`; 탐색은 `score_fms_from_feature_frame(..., params=...)`만 사용; `test_fms_params.py`

### v4.4.5

- **세부보기 selectbox 순정 복원**: 붙여넣기 UX용 CSS/JS·데모 스크립트 제거 (Streamlit 기본 동작)
- **푸시 전 정리**: 사전필터 실측 CSV → `scripts/fixtures/`; FMS 모듈 내부 헬퍼/가중치 단일화

### v4.4.4

- **recalib 공식 포크 제거**: `f_current`/`f_proposed` → `core.fms.score_fms_from_feature_frame`; 계약 테스트 `test_fms_recalib_parity.py`

### v4.4.3

- **core/fms 이전**: `compute_fms_snapshot` / `momentum_now_and_delta` → `core/fms.py` + 셔임; FMS 단일 소스 확정

### v4.4.2

- **core/tradeability 이전**: `calculate_tradeability_filters` → `core/tradeability.py` + 셔임; `test_tradeability.py` 추가

### v4.4.1

- **core/indicators 이전**: `ema` / `returns_pct` / `r_squared_3m` → `core/indicators.py` + `analysis_utils` 셔임; `test_indicators.py` 추가
- **사전 필터 유지 확정**: Finviz 현행 조건 유지

### v4.4.0

- **MarketDataPort/Adapter 경계 도입**: `adapters/market_data.py` (`YFinanceAdapter` / 오프라인 `FixtureAdapter`), `calculate_fms_for_batch` 다운로드/스코어 분리 및 Port 주입 지원
- **배치 log RuntimeWarning 제거**: 음수/0 가격 글리치가 R²·EMA20 로그 회귀에 유입되던 문제 가드
- 계약 테스트 추가: fixture 주입 배치 = 직접 스코어링 FMS 일치 (`tests/unit/test_market_data_port.py`)

### v4.3.1

- 배치 스캔 복구: Yahoo 레이트리밋 재시도 수정, Finviz 티커 첫글자 중복 보정, set_filter 적용
- Adj Close(배당 조정) 기준 수익률/FMS 문서화

### v4.3.0

- **Harness Engineering 도입**: FMS 스코어링을 라이브 API 없이 검증하는 테스트 하네스·문서 체계 구축
  - `compute_fms_snapshot` 공개 API, `tests/` pytest (순위·`-999`·NaN·no-network), `harness/run_fms_snapshot`
  - `HARNESS_RULES.md` / `TODO.md` / `docs/` 세션 부트스트랩, `core/`·`adapters/`·`scripts/` 스캐폴딩
  - 운영 경로(`app.py`, `run_scan_batch.py`)와 검증 자산 경계 분리 (Mock은 `tests/fixtures/`만)

### v4.2.2

- **세부 보기 차트**: Rebased(100) 시계열에 5거래일 단순이동평균선 추가(연한 회색 실선, EMA 색상 유지)

### v4.2.1

- **한국 종목명 표시 안정화**:
  - `.KQ`(코스닥) 심볼도 한국 종목으로 분류되도록 통일
  - 한국 종목명 로딩 시 `korean_universe.csv`와 `korean_etf_univers.csv`를 함께 사용
  - 한국 종목명 조회 우선순위를 `캐시 → CSV → yfinance`로 정리해 API 의존도를 최소화
- **실행 방식 단순화**:
  - `start.bat`에서 백그라운드 포트 폴링/브라우저 강제 오픈 로직을 제거하고 `streamlit run` 기본 동작으로 복원
  - `.streamlit/config.toml`의 `headless=false`로 로컬 실행 시 브라우저 자동 오픈 동작을 명확화

### v4.2.0

- **FMS 구조 확장 + 새 정답셋 기반 튜닝**:
  - 시계열 스냅샷에서 EMA20 기울기/곡률, 최근 10/5일 수익률, EMA20 아래 이탈 깊이/일수, 최근 5일 연속 하락 길이 등을 추가 피처로 추출
  - FMS를 “장·중기 추세 + EMA20 기울기/곡률 + 단기 유지/붕괴 + 리스크(DD/Vol/이탈/연속 하락)” 축으로 재설계
  - 새 정답셋 기준으로 가중치/전이폭 파라미터를 Monte Carlo로 튜닝해 inversion_rate↓, Spearman↑, pair_delta_error↓ 모두 개선

### v4.1.0

- **FMS 연속화 + 튜닝**:
  - R² 가산/추세 게이트의 임계값(0.7/0.9, 5%/8%)에서 발생하는 계단식 점프를 **smoothstep 전이**로 완화
  - Vol20 패널티 형태 튜닝 (q=70%, tail power=1.5)
  - 가중치/전이폭 **몬테카를로 튜닝**을 통해 정답셋 설명력 지표 개선
- **재보정 품질관리 강화**:
  - `fms_recalib_build_features.py` 실행 시 세션별 `__baseline_metrics.json` 자동 저장 (해당 정답셋 내부에서 current vs proposed 비교 용)

### v4.0.1

- **FMS R² 추세상승 게이트**: 평평한 그래프(R_3M/R_6M 낮음)에서 R² 가산 억제
- **FMS 검증 스크립트 단순화**: 수정 전(current) vs 수정 후(proposed)만 비교

### v4.0.0

- **새 FMS 비선형 전략 도입**:  
  - 3M/6M 수익률, 3M R², EMA50 상대위치, 조건부 1M 수익률(건강한 추세에서의 가속)을 가산하고,  
  - 최대 드로우다운, 20일 변동성, 이벤트성 1M 급등을 비선형 패널티로 감산하는 새로운 FMS 수식을 적용했습니다.
- **FMS 설명력 향상**:  
  - 과거 FMS 대비 순서쌍 역전 비율, Spearman 랭크 상관계수, 쌍별 순위차 오차 기준으로  
    사용자가 제공한 정답셋을 더 잘 설명하도록 개선했습니다.
- **FMS 재보정 기능 제품화**:  
  - UI에서 A/B 그래프 비교로 정답 순서를 수집하고,  
  - 스냅샷/세션/보조 스크립트를 이용해 새 FMS 후보를 평가·검증한 뒤에만 코드에 반영하는  
    재보정 워크플로우를 기능으로 통합했습니다.
- **세부 보기/비교 그래프 개선**:  
  - 세부보기 및 FMS 재보정 A/B 비교용 그래프를 **Rebased 100 + 로그 스케일 + 전역 고정 y축 범위**로 변경하여,  
    종목 간 기울기와 상대 상승률 패턴을 직관적으로 비교할 수 있도록 개선했습니다.

### v3.9.0

- **R² 기반 급등주 필터링**: FMS 공식에 3개월 로그 수익률의 결정계수(R²) 지표 추가
  - 높은 R²: 안정적인 우상향 추세 (매끄러운 상승 곡선)
  - 낮은 R²: 횡보 후 급등, 계단식 급등 등 불안정한 패턴 (감점 처리)
- **FMS 공식 전면 수정**: 급등주 필터링 강화를 위한 가중치 재조정
  - 1M 수익률 가중치: 0.4 → 0.2
  - 3M R² 가중치: 0.0 → 0.3 (신규)
  - 변동성 페널티: -0.4 → -0.2
- **scipy 의존성 추가**: R² 계산을 위한 scipy 라이브러리 추가

### v3.8.0

- **계좌 모드 지원**: 자유투자계좌(FREE)와 퇴직연금IRP(IRP) 모드 분리 지원
  - 각 모드별 독립적인 관심종목 관리 (watchlist_free.csv, watchlist_irp.csv)
  - 모드별 유니버스 스캔 (FREE: 미국+한국+홍콩 주식, IRP: 국내상장 ETF 전 종목)
  - 모드별 배치 스캔 결과 저장 및 로드
  - UI에서 모드 전환 시 자동으로 해당 모드의 관심종목 및 스캔 결과 표시
  - 배치 스캔 실행 시 현재 선택된 모드로 자동 실행
  - 작업 스케줄러에서 파라미터 없이 실행 시 두 모드 모두 자동 실행

### v3.7.4

- **배치 스캔 결과 메시지 UI 개선**: + 버튼 클릭 시 메시지가 넓은 폭에 표시되도록 개선
- **데이터 coverage 임계값 완화**: 신규 상장 종목이나 데이터가 일부 없는 종목도 포함 가능하도록 개선
- **당일 고가/저가 0 처리**: 국장 개장 시간 Yahoo Finance 데이터 이슈 대응 (전일 데이터로 대체)

### v3.7.3

- **거래 적합성 필터 디버그 로깅 확대**: 모든 국가 종목(-999 발생 종목)에 대해 디버그 정보 표시
- **디버그 로그 UI 개선**: 실격된 종목 정보를 요약 테이블과 상세 정보로 더 읽기 쉽게 표시

### v3.7.2

- **거래 적합성 필터 디버그 로깅**: 오전 장 시작 시간 국내 종목 -999 문제 진단을 위한 상세 디버그 정보 제공

### v3.7.1

- **레버리지/인버스 ETF 필터링 강화**: 배치 스캔 시 레버리지/인버스 ETF 탐색 제외 기능 개선 (LLYX, SMST, GGLL, GOOX 등 패턴 자동 감지)
- **관심종목 추가 실패 시 피드백 개선**: 배치 결과에서 관심종목 추가 시 실패 이유 명확히 표시
- **수동 추가 기능 개선**: 수동 관리에서 어떤 종목이든 추가 가능하도록 제한 제거 (레버리지/인버스 ETF 포함)

### v3.7.0

- **동적 데이터 기간 계산**: 사용자 선택 옵션에 따라 필요한 최소 데이터 기간만 동적으로 계산
- **차트 기간 버그 수정**: 1M 선택 시 한국 종목 데이터 부족 문제 해결
- **세부 보기 차트 기간 수정**: 선택된 차트 기간에 맞춰 표시
- **비교 차트 로그 스케일 고정**: 항상 로그 스케일로 표시
- **UI 개선**: 불필요한 표시 제거 및 레이아웃 정리

### v3.6.3

- **차트 기간 옵션 개선**: 1M 옵션 추가, 5Y 옵션 제거
- **표시 종목 수 옵션 확장**: 최대 60개까지 선택 가능
- **버전 일관성 개선**: UI와 코드 버전 동기화

### v3.6.2

- **종목명 조회 신뢰성 향상**: 한국 상장 종목이 유니버스 파일에 없더라도 캐시 → 한국 유니버스 → yfinance 순으로 이름을 탐색하고, 성공한 결과를 캐시에 저장해 재호출 시 API 비용을 최소화

### v3.6.1

- **세부 보기 섹션 개선**: `수익률–변동성 이동맵` 위에 배치해 흐름 개선, 정렬 순서에 맞춘 두 자리 인덱스(`[01]`) 표시로 빠른 식별 지원
- **빈 결과 처리 강화**: 세부 보기 목록이 비었을 때 안전하게 안내 메시지를 표시하고 예외를 예방

### v3.6.0

- **한국 종목명 파일 기반 관리**: `korean_universe.csv`에 `Name` 컬럼 추가로 한국 종목명 직접 관리
- **종목명 영구 캐시 시스템**: `symbol_names_cache.json` 파일 기반으로 비한국 종목명 캐시 저장
- **한국 종목명 처리 효율화**: 한국 종목(.KS)은 yfinance API 호출 없이 파일에서 직접 읽어오도록 개선
- **한국 종목명 정확도 향상**: yfinance의 이상한 문자열 대신 파일에 입력한 정확한 종목명 사용

### v3.5.0

- **수익성-변동성 그래프 로그 스케일**: 세로축에 로그 스케일 적용으로 넓은 범위의 수익률 비교 용이
- **애니메이션 모드 종목명 표시**: 애니메이션 중에도 종목명 표시로 가독성 향상
- **버그 수정**: 데이터 부족 시 발생할 수 있는 오류 방지

### v3.4.0

- **세부보기 종목 네비게이션 기능**: 정렬된 순서로 종목 탐색 (이전/다음/맨 끝 이동)
- 코드 정리 및 파일 정리

### v3.3.0

- **배치 스캔 결과 UI 복원**: 배치 스캔 결과를 UI에서 확인하고 관심종목에 추가하는 기능 추가
- FMS 순 정렬 및 페이징으로 대량 결과 효율적 탐색
- 원클릭 관심종목 추가로 빠른 포트폴리오 구성

### v3.2.0

- **FMS 계산 Z-score 왜곡 문제 해결**: -999 패널티 종목을 Z-score 계산에서 제외하여 정확도 향상
- **배치 간 API 제한 방지**: chunk 간 0.1초 대기 추가로 yfinance 레이트리밋 대응 강화
- **Watchlist 실격 필터링**: 배치 스캔 시 참조 데이터 품질 향상
- **아키텍처 단순화**: 인터랙티브 스캔 제거, 배치 스캔 전용 시스템으로 전환
- **코드 중복 제거**: `run_scan_batch.py`에서 중앙화된 `analysis_utils.py` 로직 사용
- **FMS 임계값 조정**: 신규 탐색 시 2.0→0.0으로 조정하여 더 많은 종목 포함
- **다국가 통합 스캔**: 미국(Finviz) + 한국(KOSPI200/KOSDAQ150) 유니버스 병합으로 글로벌 모멘텀 종목 탐색

### v3.0.8

- **치명적 변동성 필터 로직 개선**: True Range 기반 계산으로 가격 갭 반영
  - 기존: `(당일 고가 - 당일 저가) / 전일 종가` (일중 변동성만 측정)
  - 신규: `max(고가-저가, |고가-전일종가|, |저가-전일종가|) / 전일종가` (가격 갭 포함)
  - 주말/휴일 등 비거래일에 발생하는 큰 폭의 가격 변동(갭 상승/하락) 정확 감지
  - 업계 표준 True Range 방식 적용으로 필터링 정확도 대폭 향상
- **필터링 임계값 완화**: 치명적 변동성 필터를 15%에서 30%로 완화하여 더 많은 종목이 통과할 수 있도록 개선
- **필터링 상태 표시**: 모멘텀 테이블에 Filter_Status 컬럼 추가로 실격 이유를 명확히 표시

### v3.0.7

- **FMS 계산 로직 통일**: 변동성 가속도 제거로 일관된 FMS 공식 적용
- **거래 적합성 필터**: True Range 기반 치명적 변동성 및 반복적 하방리스크 감지로 부적합 종목 자동 실격
- **동적 컬럼 재정렬**: FMS 전략에 맞춰 결과 테이블 컬럼 순서 자동 조정
- **문서 일관성**: config.py, README.md의 FMS 설명 통일

### v3.0.6

- **FMS 계산 로직 일관성 개선**: Z-score 정규화 기준을 관심종목 집합으로 통일
- **참조 데이터 시스템 도입**: 유니버스 스캔과 관심종목에서 동일한 FMS 값 계산
- **신뢰성 향상**: FMS 값 불일치 문제 해결로 사용자 경험 개선
- **코드 정리**: 사용하지 않는 함수 제거 및 최적화

### v3.0.5

- **FMS 전략 단일화**: Standard 전략 제거, 안정 성장형 전략으로 통일
- **FMS 계산 로직 일관성**: 스캔 결과와 관심종목 표시에서 동일한 FMS 값 계산
- **UI 단순화**: FMS 전략 선택 UI 제거, 도구 및 도움말에만 수식 설명 표시
- **페이징 버튼 중복 방지**: 연속 클릭 시 화살표 버튼 중복 생성 버그 수정
- **캐시 초기화 메시지 개선**: 불필요한 "Rerun 클릭" 메시지 제거

### v3.0.4

- **신규 FMS 전략 '안정 성장형' 추가**: 추세의 지속성과 안정성을 중시하는 새로운 FMS 계산 방식
- **3M수익률 및 변동성 가속도 지표**: 중기 모멘텀 평가 및 급등 패턴 감지
- **FMS 전략 선택 UI**: 좌측 사이드바에서 Standard/Stable Growth 전략 선택 가능
- **이벤트성 급등주 필터링**: 변동성 가속도로 수직 폭등 종목 자동 제거

### v3.0.3

- **모듈화된 유니버스 관리**: `universe_utils.py`로 유니버스 관리 로직 분리
- **실시간 진행률 표시**: 유니버스 업데이트 및 FMS 스캔 과정의 실시간 진행률 표시
- **유니버스 파일 업로드**: CSV 파일을 통한 유니버스 교체 기능 복구
- **성능 최적화**: 중복 표시 제거 및 사용자 경험 개선

### v2.9.1

- **레버리지/인버스 ETF 제외**: 모멘텀의 본질을 흐리는 레버리지형 ETF 자동 제외
- **다양한 레버리지 패턴 인식**: 2X, 3X, 2배, 3배, Inverse, Short, Bear 등 다양한 패턴 지원
- **모멘텀 분석 정확도 향상**: 순수한 모멘텀 종목만 선별하여 분석 품질 향상

### v2.9

- **진정한 전체 시장 스캔**: Finviz.com 기반 실시간 유니버스 스크리닝 시스템
- **2단계 추진 로켓 방식**: 사전 필터링 + 온디맨드 FMS 스캔으로 성능 최적화
- **유니버스 스크리닝 스크립트**: `update_universe.py`로 매일 업데이트되는 유망주 목록 생성
- **동적 스크리닝**: 가격 $5+, 거래량 200K+, 1개월 수익률 0%+ 등 다중 필터 적용
- **대규모 데이터 처리**: 8,000+ 종목에서 유망주 후보군 자동 발굴

### v2.8

- **관심종목 영구 저장**: CSV 파일을 통한 관심종목 영구 저장
- **관심종목 관리 UI**: 사이드바에 직관적인 관심종목 관리 인터페이스
- **진부한 종목 자동 편출**: FMS 기반 저성과 종목 제거 제안
- **동적 포트폴리오 관리**: 실시간 관심종목 추가/삭제
- **모듈화**: 관심종목 관리 로직을 별도 모듈로 분리
- **함수 정의 순서 최적화**: 의존성 순서에 따른 함수 재정렬로 안정성 향상

### v2.7

- FMS 설명 박스 추가로 사용자 이해도 향상
- 애니메이션 자동 재생 및 꼬리 길이 자동 조정
- 시각적 개선 (과거 시점과 꼬리 중복 제거)
- UI 간소화 (상단 KPI 제거, 기본값 최적화)

### v2.6

- FMS 기반 모멘텀 스코어링
- 다국가 시장 통합 분석
- KRW 환산 가격 비교

## 🤝 기여하기

1. Fork the Project
2. Create your Feature Branch (`git checkout -b feature/AmazingFeature`)
3. Commit your Changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the Branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📄 라이선스

이 프로젝트는 MIT 라이선스 하에 배포됩니다. 자세한 내용은 `LICENSE` 파일을 참조하세요.

## ⚠️ 면책 조항

이 도구는 교육 및 연구 목적으로만 제공됩니다. 투자 결정에 사용하기 전에 반드시 전문가의 조언을 구하시기 바랍니다. 과거 성과가 미래 결과를 보장하지 않습니다.

## 📞 문의

프로젝트에 대한 질문이나 제안사항이 있으시면 이슈를 생성해 주세요.

---

**⚡ KRW Momentum Radar v6** — HTS 정합 · 지시 · 검증 실행 콕핏
