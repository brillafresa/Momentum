"""Fail-closed HTS slot / format validation (wrong slot & look-alikes)."""

from __future__ import annotations

from pathlib import Path

import pytest

from strategy.hts_slot_validate import (
    classify_hts_csv,
    first_hts_upload_error,
    score_hts_slots,
    validate_hts_slot,
)
from strategy.hts_parser import read_hts_csv

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "hts"

SLOT_FILES = {
    "0621": FIXTURES / "0621_balance.csv",
    "0655": FIXTURES / "0655_cash.csv",
    "0632": FIXTURES / "0632_reserve_kr.csv",
    "9453": FIXTURES / "9453_reserve_us.csv",
    "8570": FIXTURES / "8570_auto_kr.csv",
    "9380": FIXTURES / "9380_auto_us.csv",
}


@pytest.mark.parametrize("slot,path", list(SLOT_FILES.items()))
def test_fixture_matches_own_slot(slot, path):
    check = validate_hts_slot(slot, path)
    assert check.ok, check.message


@pytest.mark.parametrize(
    "expected,wrong",
    [
        ("0621", "0655"),
        ("0655", "0621"),
        ("0621", "0632"),
        ("0632", "0621"),
        ("0632", "9453"),
        ("9453", "0632"),
        ("8570", "9380"),
        ("9380", "8570"),
        ("8570", "0632"),
        ("0655", "9453"),
        ("0621", "8570"),
        ("9380", "0621"),
    ],
)
def test_wrong_slot_blocked(expected, wrong):
    check = validate_hts_slot(expected, SLOT_FILES[wrong])
    assert check.ok is False
    assert "슬롯" in check.message or "형식" in check.message or "일치" in check.message


def test_kairos_variants_accepted():
    assert validate_hts_slot("0621", FIXTURES / "0621_balance_kairos.csv").ok
    assert validate_hts_slot("0655", FIXTURES / "0655_cash_wide_kairos.csv").ok


def test_kairos_0632_with_exchange_column_not_detected_as_9453():
    """Real Kairos 0632 exports 거래소=KRX without 종목코드 — must stay 0632."""
    path = FIXTURES / "0632_reserve_kr_kairos.csv"
    check = validate_hts_slot("0632", path)
    assert check.ok, check.message
    assert check.detected_as == "0632"
    df = read_hts_csv(path)
    assert classify_hts_csv(df) == "0632"
    scores = score_hts_slots(df)
    assert scores["0632"] > scores["9453"]


def test_kairos_9453_still_wins_over_0632():
    path = FIXTURES / "9453_reserve_us_kairos.csv"
    check = validate_hts_slot("9453", path)
    assert check.ok, check.message
    assert classify_hts_csv(read_hts_csv(path)) == "9453"


def test_kairos_9380_empty_header_not_detected_as_8570():
    """Empty US auto-order CSV still has bare 거래소 (not 주문거래소)."""
    path = FIXTURES / "9380_auto_us_kairos_empty.csv"
    check = validate_hts_slot("9380", path)
    assert check.ok, check.message
    assert check.detected_as == "9380"


def test_kairos_8570_with_order_exchange_accepted():
    path = FIXTURES / "8570_auto_kr_kairos.csv"
    check = validate_hts_slot("8570", path)
    assert check.ok, check.message
    assert classify_hts_csv(read_hts_csv(path)) == "8570"


def test_lookalike_reserve_headers_without_market_data_fail_closed(tmp_path):
    """Shared reserve headers alone must not loosely accept KR vs US slots."""
    path = tmp_path / "ambiguous.csv"
    path.write_text(
        "예약번호,종목명,종목코드,매매구분,주문수량,체결수량,처리구분,예약일자\n",
        encoding="utf-8-sig",
    )
    assert validate_hts_slot("0632", path).ok is False
    assert validate_hts_slot("9453", path).ok is False


def test_first_error_reports_wrong_slot_in_bundle():
    err = first_hts_upload_error(
        {
            "0621": SLOT_FILES["0621"],
            "0655": SLOT_FILES["0655"],
            "9453": SLOT_FILES["0632"],  # KR reserve into US slot
        }
    )
    assert err is not None
    assert err.ok is False
    assert err.slot == "9453"


def test_classify_fixtures():
    for slot, path in SLOT_FILES.items():
        df = read_hts_csv(path)
        assert classify_hts_csv(df) == slot
        scores = score_hts_slots(df)
        assert scores[slot] == max(scores.values())
