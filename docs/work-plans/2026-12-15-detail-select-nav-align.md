# v6.0.6 — 세부 종목 셀렉트·내비 정렬

**Date:** 2026-12-15 (KST)  
**Product:** v6.0.6  
**Branch:** `cursor/detail-select-nav-align-ee73`

## Problem

포트폴리오 탭「보유 비교 · 세부」에서 `세부 종목` selectbox 라벨이 위쪽을 차지해
▲/▼/⏬ 버튼과 세로로 어긋남 (좌측 제목+셀렉트 블록 vs 우측 컨트롤).

## Fix

1. `**세부 종목**` 제목을 columns 위로 분리
2. selectbox `label_visibility="collapsed"`
3. `st.columns(..., vertical_alignment="bottom")`로 셀렉트·버튼을 한 줄 정렬

## Verify

- `python -m pytest tests/unit/test_app_v6_smoke.py -q`
