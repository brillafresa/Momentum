"""Offline tests for strategy.hts_parser (synthetic HTS fixtures)."""

from __future__ import annotations

from pathlib import Path

import pytest

from strategy.hts_parser import (
    excel_serial_to_date,
    load_name_symbol_map,
    normalize_number,
    normalize_qty,
    normalize_time_token,
    parse_0621,
    parse_0655,
    parse_auto_orders,
    parse_hts_bundle,
    parse_reservations,
    HtsPaths,
)

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "hts"


@pytest.fixture(scope="module")
def name_map():
    return load_name_symbol_map(FIXTURES / "name_map.csv")


@pytest.fixture(scope="module")
def parsed(name_map):
    return parse_hts_bundle(
        HtsPaths(
            balance_0621=FIXTURES / "0621_balance.csv",
            cash_0655=FIXTURES / "0655_cash.csv",
            auto_kr_8570=FIXTURES / "8570_auto_kr.csv",
            auto_us_9380=FIXTURES / "9380_auto_us.csv",
            reserve_kr_0632=FIXTURES / "0632_reserve_kr.csv",
            reserve_us_9453=FIXTURES / "9453_reserve_us.csv",
        ),
        name_map,
        ignored_tickers=("2563",),
    )


def test_normalize_helpers():
    assert normalize_number("198 600") == 198600.0
    assert normalize_number("₩1,000") == 1000.0
    assert normalize_number("KRW 198 600") == 198600.0
    assert normalize_number("USD 17.8500") == pytest.approx(17.85)
    assert normalize_number("usd 614.6800") == pytest.approx(614.68)
    assert normalize_number("$17.85") == pytest.approx(17.85)
    assert normalize_number("2.22%") == pytest.approx(2.22)
    qty, is_pct = normalize_qty("20%")
    assert qty == 20.0 and is_pct
    assert normalize_time_token("'09:30:00") == "09:30:00"
    assert excel_serial_to_date("46023") == "2026-01-01" or excel_serial_to_date(46023) is not None


def test_15_kr_mapped(parsed, name_map):
    kr = [h for h in parsed.holdings if h.market == "KR"]
    assert len(kr) == 15
    for h in kr:
        assert h.ticker.endswith((".KS", ".KQ"))
        assert h.ticker in set(name_map.values())
        assert h.shares == int(h.shares)


def test_voo_present(parsed):
    us = [h for h in parsed.holdings if h.ticker == "VOO"]
    assert len(us) == 1
    assert us[0].market == "US"
    assert us[0].shares == 3


def test_fractional_warnings(parsed):
    frac = parsed.warnings.get("fractional_holdings") or []
    codes = {f.get("code") for f in frac}
    assert "A005930" in codes
    assert "AAPL" in codes
    tickers = {h.ticker for h in parsed.holdings}
    assert "005930.KS" not in tickers
    assert "AAPL" not in tickers


def test_bond_and_2563_ignored(parsed):
    reasons = {(i.get("code"), i.get("reason")) for i in parsed.ignored_holdings}
    codes = {i.get("code") for i in parsed.ignored_holdings}
    assert "US912828" in codes
    assert "2563" in codes
    assert "CASHKRW" in codes
    # not in momentum holdings
    tickers = {h.ticker for h in parsed.holdings}
    assert "2563" not in tickers


def test_parse_0655_kairos_wide_d2_column() -> None:
    """Regression: Mirae Kairos export uses D+2 row × 추정현금성자산 column."""
    cash = parse_0655(FIXTURES / "0655_cash_wide_kairos.csv")
    assert cash == 13_597_948.0


def test_parse_0621_kairos_columns_종목번호_보유량(name_map) -> None:
    """Regression: Kairos 0621 uses 종목번호/보유량 (not 종목코드/보유수량)."""
    holdings, ignored, warnings = parse_0621(
        FIXTURES / "0621_balance_kairos.csv",
        name_map,
        ignored_tickers=("2563",),
    )
    tickers = {h.ticker for h in holdings}
    assert "282330.KS" in tickers or any(h.name == "BGF리테일" for h in holdings)
    assert "VOO" in tickers
    assert len([h for h in holdings if h.market == "KR"]) == 2
    assert len([h for h in holdings if h.market == "US"]) == 1
    # fractional / cash / RP / bond / 2563 ignored or warned
    frac_codes = {f.get("code") for f in (warnings.get("fractional_holdings") or [])}
    assert "A282330" in frac_codes or any("소수" in str(f) for f in frac_codes)
    ign_codes = {i.get("code") for i in ignored}
    assert "2563" in ign_codes
    assert "USD" in ign_codes
    assert "USDRP838" in ign_codes
    assert "US912828" in ign_codes
    auto_rp_rows = [i for i in ignored if i.get("code") == "USDRP838"]
    assert auto_rp_rows and auto_rp_rows[0].get("is_auto_rp") is True
    assert float(warnings.get("auto_rp_cash_krw") or 0.0) == 130_000.0


def test_d2_cash_and_equity_exact(parsed):
    assert parsed.available_cash_krw == 14_500_000.0
    # Sum of 15 KR eval + VOO eval from fixture
    expected_eval = (
        2_000_000
        + 625_000
        + 1_720_000
        + 1_515_000
        + 2_440_000
        + 1_530_000
        + 1_025_000
        + 432_000
        + 820_000
        + 405_000
        + 930_000
        + 828_000
        + 495_000
        + 892_500
        + 854_000
        + 1_897_800  # VOO
    )
    assert parsed.momentum_eval_krw == pytest.approx(expected_eval)
    assert parsed.equity_krw == pytest.approx(expected_eval + 14_500_000.0)
    assert parsed.auto_rp_cash_krw == 0.0


def _write_csv(path: Path, header: str, rows: list[str]) -> None:
    path.write_text(header + "\n" + "\n".join(rows) + "\n", encoding="utf-8-sig")


def _parse_cash_bundle(tmp_path: Path, name_map, balance_rows: list[str]):
    """Minimal 0621+0655 bundle for available-cash tests (no live files)."""
    bal = tmp_path / "0621.csv"
    cash = tmp_path / "0655.csv"
    _write_csv(
        bal,
        "종목명,종목코드,보유수량,평균단가,현재가,평가금액,평가손익,수익률,통화,상품유형,비고",
        balance_rows,
    )
    _write_csv(
        cash,
        "항목,금액,비고",
        ['추정현금성자산(D+2),"10 000 000",'],
    )
    return parse_hts_bundle(
        HtsPaths(balance_0621=bal, cash_0655=cash),
        name_map,
        ignored_tickers=("2563",),
    )


_STOCK_ROW = (
    'BGF리테일,A282330,10,"198 600",200000,"2 000 000",14000,0.70%,KRW,주식,'
)
_CASH_0655 = 10_000_000.0
_STOCK_EVAL = 2_000_000.0


def test_auto_foreign_rp_included_in_available_cash_and_equity(tmp_path, name_map) -> None:
    """USDRP838 / 외화예탁금 자동매수형(RP)(USD) eval is spendable cash."""
    auto_eval = 61_289_331.0
    parsed = _parse_cash_bundle(
        tmp_path,
        name_map,
        [
            _STOCK_ROW,
            f'외화예탁금 자동매수형(RP)(USD),USDRP838,100,0,0,"{auto_eval:.0f}",0,0.00%,USD,외화RP,',
        ],
    )
    assert parsed.auto_rp_cash_krw == pytest.approx(auto_eval)
    assert parsed.available_cash_krw == pytest.approx(_CASH_0655 + auto_eval)
    assert parsed.equity_krw == pytest.approx(_STOCK_EVAL + _CASH_0655 + auto_eval)
    tickers = {h.ticker for h in parsed.holdings}
    assert "USDRP838" not in tickers
    auto_ign = [i for i in parsed.ignored_holdings if i.get("code") == "USDRP838"]
    assert auto_ign and auto_ign[0].get("is_auto_rp") is True


def test_kairos_auto_rp_row_added_once_to_cash(name_map) -> None:
    """Checked-in Kairos 0621 USDRP838 eval 130,000 is added to 0655 cash."""
    parsed = parse_hts_bundle(
        HtsPaths(
            balance_0621=FIXTURES / "0621_balance_kairos.csv",
            cash_0655=FIXTURES / "0655_cash.csv",
        ),
        name_map,
        ignored_tickers=("2563",),
    )
    cash_0655 = 14_500_000.0
    assert parsed.auto_rp_cash_krw == 130_000.0
    assert parsed.available_cash_krw == pytest.approx(cash_0655 + 130_000.0)
    assert parsed.equity_krw == pytest.approx(parsed.momentum_eval_krw + parsed.available_cash_krw)


def test_missing_or_zero_auto_rp_matches_0655_only(tmp_path, name_map) -> None:
    """After 01:00 auto-sell (row gone) or zero eval, cash equals 0655 only."""
    missing = _parse_cash_bundle(tmp_path, name_map, [_STOCK_ROW])
    assert missing.auto_rp_cash_krw == 0.0
    assert missing.available_cash_krw == pytest.approx(_CASH_0655)
    assert missing.equity_krw == pytest.approx(_STOCK_EVAL + _CASH_0655)

    zero_dir = tmp_path / "zero"
    zero_dir.mkdir()
    zero = _parse_cash_bundle(
        zero_dir,
        name_map,
        [
            _STOCK_ROW,
            '외화예탁금 자동매수형(RP)(USD),USDRP838,100,0,0,0,0,0.00%,USD,외화RP,',
        ],
    )
    assert zero.auto_rp_cash_krw == 0.0
    assert zero.available_cash_krw == pytest.approx(_CASH_0655)
    assert zero.equity_krw == pytest.approx(_STOCK_EVAL + _CASH_0655)


def test_manual_fx_rp_bond_and_usd_stay_excluded(tmp_path, name_map) -> None:
    """Ordinary 외화RP, 외화채권, USD currency, and 2563 stay ignored — not cash."""
    parsed = _parse_cash_bundle(
        tmp_path,
        name_map,
        [
            _STOCK_ROW,
            '외화RP수동,FXRP001,10,100,100,"1 500 000",0,0.00%,USD,외화RP,',
            '외화채권,US912828,10,100.00,99.50,"1 366 125",-6875,-0.50%,USD,채권,',
            '미국달러,USD,0,0,1300,"1 000 000",0,0.00%,USD,통화,',
            'RP상품,2563,1,1000000,1000000,"1 000 000",0,0.00%,KRW,외화RP,',
        ],
    )
    assert parsed.auto_rp_cash_krw == 0.0
    assert parsed.available_cash_krw == pytest.approx(_CASH_0655)
    assert parsed.equity_krw == pytest.approx(_STOCK_EVAL + _CASH_0655)
    codes = {i.get("code") for i in parsed.ignored_holdings}
    assert {"FXRP001", "US912828", "USD", "2563"} <= codes
    for row in parsed.ignored_holdings:
        if row.get("code") in {"FXRP001", "US912828", "USD", "2563"}:
            assert not row.get("is_auto_rp")
    tickers = {h.ticker for h in parsed.holdings}
    assert "FXRP001" not in tickers
    assert "2563" not in tickers


def test_auto_orders_감시중_매도_only(parsed):
    # 8570: R001 absolute, R002 pct; R003 stopped, R004 buy → excluded
    kr = [a for a in parsed.auto_orders if a.market == "KR"]
    assert len(kr) == 2
    by_reg = {a.reg_no: a for a in kr}
    assert by_reg["R001"].qty == 4 and not by_reg["R001"].qty_is_pct
    assert by_reg["R001"].trigger_price == 185000.0
    assert by_reg["R002"].qty_is_pct and by_reg["R002"].qty == 20.0
    us = [a for a in parsed.auto_orders if a.market == "US"]
    assert len(us) == 2  # U001 VOO, U002 AAPL; U003 stopped
    assert {a.ticker for a in us} == {"VOO", "AAPL"}


def test_auto_orders_accept_kairos_처리상태_column(tmp_path, name_map):
    """Live Kairos 8570 uses 처리상태 (not 상태) — must still parse 감시중."""
    path = tmp_path / "8570_kairos.csv"
    path.write_text(
        "실행,삭제,종목명,매매구분,주문구분,처리상태,주문거래소,주문수량,주문단가,"
        "주문유형,이하조건,등록번호\n"
        "1,,안랩,매도,현금,감시중,KRX,2 주,시장가,시장가,198 500,16210021\n"
        "1,,무시,매도,현금,중지,KRX,1 주,시장가,시장가,100 000,1\n",
        encoding="utf-8-sig",
    )
    autos = parse_auto_orders(path, market="KR", name_map=name_map)
    assert len(autos) == 1
    assert autos[0].name == "안랩"
    assert autos[0].qty == 2.0
    assert autos[0].qty_is_pct is False
    assert autos[0].trigger_price == 198500.0
    assert autos[0].order_type == "시장가"
    assert autos[0].above_condition == ""
    assert autos[0].trailing_stop == ""


def test_auto_orders_parse_kairos_usd_이하조건(tmp_path, name_map):
    """Live Kairos 9380 writes 이하조건 as ``USD 17.8500``; qty already parsed."""
    path = tmp_path / "9380_usd_trigger.csv"
    path.write_text(
        "실행,삭제,거래소,종목코드,종목명,매매구분,주문구분,처리상태,주문수량,주문단가,"
        "주문유형,이하조건,등록번호\n"
        "1,,나스닥,AMPL,앰플리튜드,매도,현금,감시중,20 주,시장가,시장가,USD 17.8500,2220627\n"
        "1,,아멕스,VOO,VANGUARD S&P 500,매도,현금,감시중,2 주,시장가,시장가,USD 614.6800,2220622\n"
        "1,,나스닥,MSFT,MSFT,매도,현금,중지,3 주,시장가,시장가,USD 400.0000,1\n",
        encoding="utf-8-sig",
    )
    autos = parse_auto_orders(path, market="US", name_map=name_map)
    by_ticker = {a.ticker: a for a in autos}
    assert set(by_ticker) == {"AMPL", "VOO"}
    assert by_ticker["AMPL"].qty == 20.0
    assert by_ticker["AMPL"].qty_is_pct is False
    assert by_ticker["AMPL"].trigger_price == pytest.approx(17.85)
    assert by_ticker["VOO"].qty == 2.0
    assert by_ticker["VOO"].trigger_price == pytest.approx(614.68)


def test_reservations_exclude_errors(parsed):
    ids = {r.reservation_id for r in parsed.reservations}
    assert "K001" in ids and "K002" in ids
    assert "K003" not in ids  # 오류
    assert "U101" in ids
    assert "U102" not in ids
    u101 = next(r for r in parsed.reservations if r.reservation_id == "U101")
    assert u101.target_date is not None


def test_parse_kairos_9453_uses_종목번호_and_접수완료(tmp_path, name_map):
    """Live Kairos overseas reserve export: ticker in 종목번호, status 접수완료."""
    from strategy.hts_parser import parse_reservations

    path = tmp_path / "9453_kairos.csv"
    path.write_text(
        ",거래소,예약구분,예약시간종류,예약번호,매매구분,가격조건,종목번호,종목명,구분,"
        "예약수량,예약단가,주문구분,원화주문금액,외화주문금액,처리구분,대출일자,주문일자,접수일자,예약시간\n"
        ",아멕스,일반,장개시+30분 주문,3935,매도,시장가,VOO,VANGUARD S&P 500,현금,"
        "1,,,0,0,접수완료,,2026/12/14,2026/12/14,10:42:32\n"
        ",나스닥,일반,장개시+30분 주문,143,매도,시장가,ACM,애이콤 테크놀로지,현금,"
        "11,,,0,0,취소,,2026/12/14,2026/12/13,22:49:12\n"
        ",,,,,,,,,,,,,,\n",
        encoding="utf-8-sig",
    )
    rows = parse_reservations(path, market="US", name_map=name_map, excel_date=True)
    by_id = {r.reservation_id: r for r in rows}
    assert "3935" in by_id
    assert by_id["3935"].ticker == "VOO"
    assert by_id["3935"].side == "SELL"
    assert by_id["3935"].qty == 1.0
    assert by_id["3935"].status == "접수완료"
    assert by_id["3935"].target_date == "2026-12-14"
    assert by_id["3935"].price_type == "시장가"
    assert by_id["143"].ticker == "ACM"
    assert by_id["143"].status == "취소"
    assert by_id["143"].price_type == "시장가"


def test_parse_reservations_prefers_예약실행일_over_접수일자(tmp_path, name_map):
    """0632/9453 must not treat 접수/등록일을 실행일로 오인."""
    from strategy.hts_parser import parse_reservations

    path = tmp_path / "0632_dates.csv"
    path.write_text(
        "예약번호,종목명,종목코드,매매구분,예약수량,총체결수량,처리구분,"
        "예약실행일,예약등록일,접수일자\n"
        "K9,BGF리테일,A282330,매도,3,0,접수,2026-12-20,2026-12-01,2026-12-01\n",
        encoding="utf-8-sig",
    )
    rows = parse_reservations(path, market="KR", name_map=name_map)
    assert len(rows) == 1
    assert rows[0].target_date == "2026-12-20"


def test_parse_execution_period_end_kairos():
    from strategy.hts_parser import parse_execution_period_end

    assert parse_execution_period_end("2026-12-15 ~ 2026-12-15") == "2026-12-15"
    assert parse_execution_period_end("2026/12/14 ~ 2026/12/14") == "2026-12-14"
    assert parse_execution_period_end("2026-12-14~2026-12-16") == "2026-12-16"


def test_kairos_0632_주문실행기간_not_예약등록일(tmp_path, name_map):
    """Sample semantics: today in 주문실행기간 → open; yesterday-only window → past."""
    from strategy.hts_parser import parse_reservations
    from strategy.reservation_net import is_open_reservation, open_reservation_keys

    path = tmp_path / "0632_kairos_period.csv"
    path.write_text(
        ",예약등록일,예약번호,종목명,종목코드,거래소,구분,예약수량,총체결수량,처리구분,"
        "주문실행기간,최종주문일,예약주문구분\n"
        ",2026/12/13,3080,CJ ENM,A035760,KRX,매도,36,0,취소,"
        "2026-12-14 ~ 2026-12-14,2026/12/14,일반예약주문\n"
        ",2026/12/13,3087,CJ ENM,A035760,KRX,매도,36,0,정상,"
        "2026-12-14 ~ 2026-12-14,2026/12/14,일반예약주문\n"
        ",2026/12/14,218,CJ ENM,A035760,KRX,매도,4,0,정상,"
        "2026-12-15 ~ 2026-12-15,2026/12/15,일반예약주문\n"
        ",2026/12/14,221,JYP Ent.,A035900,KRX,매도,2,0,정상,"
        "2026-12-15 ~ 2026-12-15,2026/12/15,일반예약주문\n",
        encoding="utf-8-sig",
    )
    rows = parse_reservations(path, market="KR", name_map=name_map)
    by_id = {r.reservation_id: r for r in rows}
    assert by_id["3087"].target_date == "2026-12-14"  # period end, not 등록 12/13
    assert by_id["218"].target_date == "2026-12-15"
    assert by_id["221"].target_date == "2026-12-15"

    asof = "2026-12-15"
    assert is_open_reservation(by_id["3080"], asof=asof) is False  # 취소
    assert is_open_reservation(by_id["3087"], asof=asof) is False  # past window
    assert is_open_reservation(by_id["218"], asof=asof) is True  # today exec → live
    assert is_open_reservation(by_id["221"], asof=asof) is True
    keys = open_reservation_keys(rows, asof=asof)
    assert any(t.endswith("035760.KS") or t.endswith("035760.KQ") for t, s in keys if s == "SELL")
    assert any(t.endswith("035900.KS") or t.endswith("035900.KQ") for t, s in keys if s == "SELL")


def test_kairos_9453_주문일자_not_접수일자_for_open(tmp_path, name_map):
    """US: 주문일자 is execution target; today's order stays open (do not re-instruct)."""
    from strategy.hts_parser import parse_reservations
    from strategy.reservation_net import is_open_reservation

    path = tmp_path / "9453_exec.csv"
    path.write_text(
        ",거래소,예약번호,매매구분,종목번호,종목명,구분,예약수량,총체결수량,"
        "처리구분,주문일자,접수일자\n"
        ",아멕스,3935,매도,VOO,VANGUARD,현금,1,0,주문완료,2026/12/15,2026/12/14\n"
        ",나스닥,143,매도,ACM,애이콤,현금,11,0,취소,2026/12/15,2026/12/13\n"
        ",나스닥,3282,매도,JEPI,JEPI,현금,124,0,주문완료,2026/12/14,2026/12/14\n",
        encoding="utf-8-sig",
    )
    rows = parse_reservations(path, market="US", name_map=name_map, excel_date=True)
    by_id = {r.reservation_id: r for r in rows}
    assert by_id["3935"].target_date == "2026-12-15"  # 주문일자, not 접수 12/14
    assert by_id["3282"].target_date == "2026-12-14"

    asof = "2026-12-15"
    assert is_open_reservation(by_id["3935"], asof=asof) is True  # today → reserved
    assert is_open_reservation(by_id["143"], asof=asof) is False  # 취소
    assert is_open_reservation(by_id["3282"], asof=asof) is False  # past 주문일자


def test_parse_reservations_drops_오류_keeps_취소_row(tmp_path, name_map):
    from strategy.hts_parser import parse_reservations
    from strategy.reservation_net import is_open_reservation

    path = tmp_path / "0632_status.csv"
    path.write_text(
        "예약번호,종목명,종목코드,매매구분,주문수량,체결수량,처리구분,예약일자\n"
        "E1,BGF리테일,A282330,매도,1,0,오류,2026-12-15\n"
        "C1,CJ,A001040,매수,2,0,취소,2026-12-15\n"
        "O1,BNK금융지주,A138930,매도,3,0,접수완료,2026-12-15\n",
        encoding="utf-8-sig",
    )
    rows = parse_reservations(path, market="KR", name_map=name_map)
    by_id = {r.reservation_id: r for r in rows}
    assert "E1" not in by_id
    assert by_id["C1"].status == "취소"
    assert is_open_reservation(by_id["C1"], asof="2026-12-15") is False
    assert is_open_reservation(by_id["O1"], asof="2026-12-15") is True
    assert by_id["O1"].price_type == ""


def test_parse_kairos_0632_price_type_and_8570_watch_fields(tmp_path, name_map):
    """Live Kairos headers: 0632 가격유형 · 8570 주문유형/이상조건/트레일링스탑."""
    kr_path = tmp_path / "0632_live_headers.csv"
    kr_path.write_text(
        ",예약등록일,예약번호,종목명,거래소,구분,가격유형,대출유형,대출일,예약금액,"
        "직전체결가,예약수량,예약단가,총체결수량,처리구분,주문실행기간,최종주문일,예약주문구분\n"
        ",2026/12/30,123,CJ,KRX,매도,시장가,,,0,0,8,0,0,정상,"
        "2027-01-04 ~ 2027-01-04,2027/01/04,일반예약주문\n",
        encoding="utf-8-sig",
    )
    kr_res = parse_reservations(kr_path, market="KR", name_map=name_map)
    assert len(kr_res) == 1
    assert kr_res[0].price_type == "시장가"

    auto_path = tmp_path / "8570_live_headers.csv"
    auto_path.write_text(
        "실행,삭제,종목명,매매구분,주문구분,처리상태,주문거래소,주문수량,주문단가,주문유형,"
        "이하조건,이상조건,트레일링스탑,차트,기타조건,매도주문관리,유효기간,설정일자,설정시간,"
        "정정일자,정정시간,사용자ID,거래채널,등록번호\n"
        "1,,안랩,매도,현금,감시중,KRX,1 주,시장가,시장가,352 500,미설정,미설정,,"
        "미설정,미설정,2027/03/27,2026/12/28,'07:36:01,2026/12/30,'08:38:03,tester,카이로스,16479652\n",
        encoding="utf-8-sig",
    )
    kr_auto = parse_auto_orders(auto_path, market="KR", name_map=name_map)
    assert len(kr_auto) == 1
    assert kr_auto[0].order_type == "시장가"
    assert kr_auto[0].above_condition == "미설정"
    assert kr_auto[0].trailing_stop == "미설정"


def test_parse_legacy_auto_fixture_leaves_watch_fields_empty(name_map):
    """Fixtures without 주문유형 keep empty optional fields for backward compatibility."""
    autos = parse_auto_orders(FIXTURES / "8570_auto_kr.csv", market="KR", name_map=name_map)
    assert autos
    assert all(a.order_type == "" and a.above_condition == "" and a.trailing_stop == "" for a in autos)
