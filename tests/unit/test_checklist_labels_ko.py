"""Korean checklist sentence formatting for execution plan UI."""

from __future__ import annotations

from app import _display_ticker, _format_checklist_label, _format_price_plain


def test_display_ticker_code_and_name():
    assert _display_ticker("035760.KQ", names={"035760.KQ": "CJ ENM"}) == "035760.KQ(CJ ENM)"
    assert _display_ticker("VOO", data={"name": "VANGUARD S&P 500"}) == "VOO(VANGUARD S&P 500)"
    assert _display_ticker("AAA") == "AAA"


def test_format_price_plain_never_scientific():
    assert _format_price_plain(198500, market="KR") == "198,500"
    assert _format_price_plain(1.985e5, market="KR") == "198,500"
    assert "e" not in _format_price_plain(1.985e5, market="KR").lower()
    assert _format_price_plain(648.43, market="US") == "648.43"
    assert "e" not in _format_price_plain(0.0123, market="US").lower()



def test_emergency_sell_sentence():
    label = _format_checklist_label(
        "emergency",
        {
            "ticker": "VOO",
            "side": "SELL",
            "qty": 8,
            "market": "US",
            "reason_code": "EXIT_HARD_STOP",
            "name": "VANGUARD S&P 500",
        },
    )
    assert "VOO(VANGUARD S&P 500)" in label
    assert "8주" in label
    assert "즉시" in label
    assert "매도" in label
    assert "하드스톱" in label


def test_scheduled_buy_sentence():
    label = _format_checklist_label(
        "sched_buy",
        {
            "ticker": "005930.KS",
            "side": "BUY",
            "qty": 3,
            "market": "KR",
            "reason_code": "NEW_ENTRY",
        },
        names={"005930.KS": "삼성전자"},
    )
    assert "005930.KS(삼성전자)" in label
    assert "3주" in label
    assert "예약" in label
    assert "매수" in label
    assert "신규 편입" in label


def test_value_slice_sell_uses_simple_share_count():
    label = _format_checklist_label(
        "sched_sell",
        {
            "ticker": "003490.KS",
            "side": "SELL",
            "qty": 0,
            "market": "KR",
            "reason_code": "EXIT_FMS_LT_1.5",
            "target_value_krw": 200_000,
            "held_shares": 12,
            "last_price": 32100,
        },
        names={"003490.KS": "대한항공"},
    )
    assert "003490.KS(대한항공)" in label
    assert "6주를" in label  # 200000 // 32100 == 6
    assert "보유 12주" in label
    assert "전량이 아닙니다" not in label


def test_trailing_register_sentence():
    label = _format_checklist_label(
        "trail",
        {
            "ticker": "053800.KQ",
            "action": "REGISTER",
            "market": "KR",
            "target_trigger": 1.985e5,
            "target_qty": 2,
        },
        names={"053800.KQ": "안랩"},
    )
    assert "053800.KQ(안랩)" in label
    assert "등록" in label
    assert "198,500" in label
    assert "e+" not in label.lower()
    assert "e-" not in label.lower()
