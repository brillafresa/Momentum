# 2026-12-15 — v6.0.7 세부 종목 내비 Streamlit 상태 오류

## 증상

포트폴리오 탭에서 ▲/▼/⏬로 세부 종목을 바꾸면:

`st.session_state.detail_selectbox cannot be modified after the widget with key detail_selectbox is instantiated`

## 원인

v6.0.6 정렬 변경으로 `st.selectbox(..., key=DETAIL_SELECT_KEY)`가 내비 버튼 **앞**에 렌더됨.
버튼 `if` 본문이 같은 런에서 위젯 키를 다시 대입 → StreamlitAPIException.

## 수정

- `detail_nav_symbol` (순수)로 prev/next/end 타깃 계산
- ▲/▼/⏬는 `on_click=_on_detail_nav`로 위젯 인스턴스화 **이전**에 상태 갱신
- 버튼 본문에서 `DETAIL_SELECT_KEY` 직접 대입·`st.rerun()` 제거

## 검증

- `pytest tests/unit/test_detail_view_atom.py tests/unit/test_app_v6_smoke.py -q`
