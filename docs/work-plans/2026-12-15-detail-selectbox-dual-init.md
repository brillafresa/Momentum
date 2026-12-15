# 2026-12-15 — v6.0.8 세부 종목 selectbox 이중 초기화 경고

## 증상

포트폴리오 탭 로드 시 Streamlit 경고:

`The widget with key "detail_selectbox" was created with a default value but also had its value set via the Session State API.`

## 원인

`reconcile_detail_selection` 후 `st.session_state[DETAIL_SELECT_KEY] = detail_sym`을
설정한 뒤, `st.selectbox(..., index=detail_idx, key=DETAIL_SELECT_KEY)`로
`index=`까지 함께 넘겨 이중 초기화.

## 수정

- `index=detail_idx` 제거 — 선택은 session_state만 사용
- 내비 `on_click` / reconcile 경로는 유지 (v6.0.7)

## 검증

- `pytest tests/unit/test_app_v6_smoke.py tests/unit/test_detail_view_atom.py -q`
