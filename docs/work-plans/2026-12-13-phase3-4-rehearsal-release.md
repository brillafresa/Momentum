# Phase 3-4 — 대화형 리허설 · 핫픽스 · 운용 매뉴얼 · v6.0.0

- 일자: 2026-12-13 (KST)
- 브랜치: `feat/v6-execution-cockpit` → `main`
- 태그: `v6.0.0`

## 목표

실계좌 HTS CSV로 콕핏 리허설을 끝내고, 운영 버그를 고친 뒤 기계적 운용 매뉴얼을 작성하여 **v6.0.0**을 `main`에 병합한다.

## 리허설에서 발견한 이슈와 수정

| 증상 | 원인 | 수정 |
|------|------|------|
| 배치 `xp_capabilities(out_of_scope)` | scipy/numpy 스택 불일치 | `requirements.txt` 핀 + venv 재설치 |
| 배치 `LinAlgError` (polyfit SVD) | 불량 가격 열 | `run_daily_batch` 청크·격리 채점 + 브레드스 CSV resume |
| `0655: D+2 추정현금성자산 not found` | Kairos wide 형식 | `parse_0655` D+2 행 × 추정현금성자산 열 |
| `holdings=0` | 컬럼명 `종목번호`/`보유량` 미인식 | `parse_0621` 후보 컬럼 확장 |
| 새로고침 후 확정 버튼 소실 | `preview_parse` 메모리만 | 디스크 업로드 재하이드레이션 |
| 이행 검증 `EXECUTED sold 0.0` | qty=0·변동 0 오판 | verifier 실제 감소 필수 |
| 지시서 가독성 | 영문 토큰·지수 표기 | 한국어 문장 · `코드(이름)` · 일반 숫자 · 소액청산 주수 환산 |

## 산출물

- `docs/OPERATOR_MANUAL.md` — 매일 06:30 / 08:30 / 2차 검증 절차
- 합성 fixture·단위 테스트 다수 (`hts` Kairos, resilient score, checklist labels, …)
- 리허설 임시 데이터 삭제: `portfolio_state` · `sessions` · `audit` · `uploads`  
  보존: `breadth_history.csv` · `daily_snapshots/` · `latest_meta.json`

## 검증

- `python -m pytest -q` 통과
- `check_momentum_sync.py --strict-fms` → **IN SYNC**
- 클린 상태 `audit_live_vs_backtest.py` → **PARITY PASS**

## 게이트

- core FMS 5모듈 · KRX/KR/HK 정책 CSV 무수정
- `strategy/` 네트워크/UI 무의존 계약 유지
- 실계좌 CSV는 gitignore 경로만 사용
