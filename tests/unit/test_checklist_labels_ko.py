"""Korean checklist sentence formatting — qty scope must match engine semantics."""

from __future__ import annotations

from app import _display_ticker, _format_checklist_label, _format_price_plain, _reason_sentence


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


def test_emergency_hard_stop_is_full():
    label = _format_checklist_label(
        "emergency",
        {
            "ticker": "VOO",
            "side": "SELL",
            "qty": 8,
            "market": "US",
            "reason_code": "EXIT_HARD_STOP",
            "name": "VANGUARD S&P 500",
            "held_shares": 8,
        },
    )
    assert "VOO(VANGUARD S&P 500)" in label
    assert "전량" in label
    assert "하드스톱" in label


def test_missed_trailing_partial_not_full():
    """EXIT_MISSED_TRAILING ≈40% (10→4); reason must not say bare 전량 매도."""
    label = _format_checklist_label(
        "emergency",
        {
            "ticker": "ATEN",
            "side": "SELL",
            "qty": 4,
            "market": "US",
            "reason_code": "EXIT_MISSED_TRAILING",
            "name": "A10 네트웍스",
            "held_shares": 10,
        },
    )
    assert "보유 10주 중 4주" in label
    assert "일부" in label
    assert "40%" in label
    assert "전량 매도합니다" not in label.split("—")[-1]


def test_missed_trailing_tiny_lot_may_be_full():
    label = _format_checklist_label(
        "emergency",
        {
            "ticker": "XYZ",
            "side": "SELL",
            "qty": 1,
            "market": "US",
            "reason_code": "EXIT_MISSED_TRAILING",
            "held_shares": 1,
        },
    )
    assert "전량" in label
    assert "소량" in label or "트레일링" in label


def test_fms_exit_value_slice_not_implied_full_liquidation():
    """EXIT_FMS is multi-day / value-slice — must not say 전량 in the reason."""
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
    assert "보유 12주 중 6주" in label
    assert "추세 청산" in label
    assert "당일 목표 금액" in label
    reason = label.split("—")[-1]
    assert "전량 매도" not in reason


def test_force_liq_does_not_hardcode_partial_when_clearing_book():
    """FORCE_LIQ reason scope follows qty vs held (not a fixed '일부')."""
    partial = _format_checklist_label(
        "sched_sell",
        {
            "ticker": "012750.KS",
            "side": "SELL",
            "qty": 1,
            "market": "KR",
            "reason_code": "FORCE_LIQ_G2",
            "held_shares": 8,
        },
        names={"012750.KS": "에스원"},
    )
    assert "보유 8주 중 1주" in partial
    assert "일부 수량" in partial.split("—")[-1]

    full = _format_checklist_label(
        "sched_sell",
        {
            "ticker": "012750.KS",
            "side": "SELL",
            "qty": 8,
            "market": "KR",
            "reason_code": "FORCE_LIQ_G2",
            "held_shares": 8,
        },
        names={"012750.KS": "에스원"},
    )
    assert "전량" in full
    assert "일부 수량" not in full.split("—")[-1]


def test_rcel_full_37_share_scheduled_sell_sentence():
    label = _format_checklist_label(
        "sched_sell",
        {
            "ticker": "RCEL",
            "side": "SELL",
            "qty": 37,
            "market": "US",
            "reason_code": "FORCE_LIQ_G2",
            "name": "아비타 메디컬",
            "held_shares": 37,
        },
        names={"RCEL": "아비타 메디컬"},
    )
    assert label == (
        "RCEL(아비타 메디컬) 해외 보유 37주 전량(37주)를 "
        "예약(지정일) 시장가로 매도하세요. — 강제 유동화 2단계로 전량 매도합니다"
    )


def test_cancel_buy_checklist_sentence_uses_screen_ticker_name_qty():
    from app import _format_cancel_buy_checklist_label

    line = _format_cancel_buy_checklist_label(
        {
            "ticker": "RCEL",
            "market": "US",
            "qty": 34,
            "name": "아비타 메디컬",
        },
        names={"RCEL": "아비타 메디컬"},
    )
    assert line == (
        "9453 해외주식예약주문내역에서 RCEL(아비타 메디컬) 예약매수 34주를 취소하세요."
    )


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


def test_missing_qty_does_not_invent_full_liquidation():
    label = _format_checklist_label(
        "sched_sell",
        {
            "ticker": "AAA",
            "side": "SELL",
            "qty": 0,
            "market": "US",
            "reason_code": "SCHEDULED_LIQ",
        },
    )
    assert "지시 수량을 확인" in label
    assert "전량 매도하세요" not in label


def test_reason_sentence_sell_codes_have_no_fixed_wrong_scope():
    """Regression: FORCE/FMS/SCHEDULED must not hard-code 전량 or 일부 without scope."""
    for code in ("EXIT_FMS_LT_1.5", "FORCE_LIQ_G1", "FORCE_LIQ_G2", "SCHEDULED_LIQ"):
        # unknown held → neutral, not '전량 매도합니다' alone as a lie
        text = _reason_sentence(code, qty_i=2, held_i=None, value_slice=False)
        assert "지시 수량만큼" in text or "매도합니다" in text
        text_partial = _reason_sentence(code, qty_i=2, held_i=10, value_slice=False)
        assert "일부" in text_partial
        assert "전량 매도합니다" not in text_partial
        text_full = _reason_sentence(code, qty_i=10, held_i=10, value_slice=False)
        assert "전량" in text_full
        text_slice = _reason_sentence(code, qty_i=0, held_i=10, value_slice=True)
        assert "당일 목표 금액" in text_slice
        assert "전량 매도합니다" not in text_slice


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


def test_rp_sell_checklist_sentence_with_and_without_usd():
    with_usd = _format_checklist_label(
        "rp_sell",
        {
            "ticker": "USDRP838",
            "side": "SELL",
            "qty": 0,
            "reason_code": "RP_LIQUIDATE",
            "target_value_krw": 1_200_000.0,
            "note": "estimated_usd=857.142857",
            "market": "US",
        },
    )
    assert with_usd == (
        "외화 자동매수형 RP(USDRP838)를 약 1,200,000원(약 $857.14) 매도하세요. "
        "— 시장가 예약매수(10% 버퍼 포함) 예수금 확보"
    )
    krw_only = _format_checklist_label(
        "rp_sell",
        {
            "ticker": "USDRP838",
            "side": "SELL",
            "qty": 0,
            "reason_code": "RP_LIQUIDATE",
            "target_value_krw": 1_200_000.0,
            "note": "",
            "market": "US",
        },
    )
    assert krw_only == (
        "외화 자동매수형 RP(USDRP838)를 약 1,200,000원 매도하세요. "
        "— 시장가 예약매수(10% 버퍼 포함) 예수금 확보"
    )
    assert "$" not in krw_only
