"""
Unit tests for the leveraged / inverse ETF exclusion policy (v5.2.0).

Purpose
-------
Lock ``core.universe_policy`` (evidence tiers: KRX label → HK code ranges →
curated US tickers → Korean name keywords → fund-context English rules) and the
``core.krx_universe`` snapshot helpers without network I/O.

Usage (from repo root)
----------------------
    python -m pytest tests/unit/test_leveraged_inverse_policy.py -q
"""

from __future__ import annotations

import pandas as pd
import pytest

from core.krx_universe import (
    TRACKING_LABEL_COL,
    TRACKING_SNAPSHOT_COLUMNS,
    eligible_etf_rows,
    normalize_krx_etf_frame,
    rebuild_irp_universe,
    rebuild_korean_universe,
    tracking_labels_from_snapshot,
)
from core.universe_policy import (
    CURATED_US_LEVERAGED_INVERSE,
    filter_leveraged_or_inverse,
    hk_code_is_leveraged_or_inverse,
    is_leveraged_or_inverse_etf,
    split_ticker,
    tracking_label_is_leveraged_or_inverse,
)

USER_LISTED_TICKERS = [
    "GUSH", "DRIP", "TZA", "TNA", "SRTY", "URTY", "LABD", "LABU", "DXD", "DDM",
    "UVXY", "SVXY", "BOIL", "KOLD", "YANG", "YINN", "ERX", "ERY", "FAS", "FAZ",
    "TECL", "TECS", "FNGU", "FNGD", "WEBL", "WEBS", "NAIL", "DPST", "JNUG",
    "JDST", "NUGT", "DUST", "SCO", "UCO", "AGQ", "ZSL", "TMF", "TMV", "TBT",
    "QID", "QLD", "SDS", "SSO", "SH", "PSQ", "DOG", "RWM", "DIG", "DUG", "USD",
    "SSG", "LLYX", "SMST", "GGLL", "GOOX", "TQQQ", "SQQQ", "SOXL", "SOXS",
    "UPRO", "SPXU", "UDOW", "SDOW",
]
HISTORICAL_DELISTED_TICKERS = ["TVIX", "XIV", "UGAZ", "DGAZ", "JDST", "GASL", "GASX"]
# v5.2.1: found by auditing BackTestMomentum buys (Morningstar "Trading--*" ETFs,
# yfinance quoteType=ETF); screened_universe.csv carries no names, so only the
# curated list can catch them.
AUDIT_ADDED_TICKERS = ["CHAU", "CWEB", "SJB"]
# Ordinary stocks / 1x products whose tickers or names resemble L&I patterns.
LOOKALIKE_PLAIN_TICKERS = ["INVH", "LEVI", "GPRO", "PROK", "FLEX", "IMAX"]


# --------------------------------------------------------------------------- #
# Tier 3: curated tickers
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "ticker", USER_LISTED_TICKERS + HISTORICAL_DELISTED_TICKERS + AUDIT_ADDED_TICKERS
)
def test_curated_us_tickers_blocked(ticker: str) -> None:
    assert ticker in CURATED_US_LEVERAGED_INVERSE
    assert is_leveraged_or_inverse_etf(ticker) is True


@pytest.mark.parametrize(
    "ticker", ["SPY", "QQQ", "SHV", "VXX", "VIXY", "AAPL", "DD", "SHOP"] + LOOKALIKE_PLAIN_TICKERS
)
def test_plain_us_tickers_not_blocked(ticker: str) -> None:
    assert is_leveraged_or_inverse_etf(ticker) is False
    # Same with a name and stock context (Finviz Industry != ETF).
    assert is_leveraged_or_inverse_etf(ticker, "Ordinary Holdings Inc.", is_fund=False) is False


@pytest.mark.parametrize(
    "ticker, name",
    [
        ("CHAU", "Direxion Daily CSI 300 China A Share Bull 2X Shares"),
        ("CWEB", "Direxion Daily CSI China Internet Bull 2X Shares"),
        ("SJB", "ProShares Short High Yield"),
    ],
)
def test_audit_added_tickers_also_caught_by_name_rules(ticker: str, name: str) -> None:
    """Defense in depth: name rules agree with the curated entries."""
    assert is_leveraged_or_inverse_etf("ZZZZ", name, is_fund=True) is True


def test_curated_match_is_exact_and_ignores_suffix_symbols() -> None:
    # "SH" must not hit via substring; suffix symbols are never US tickers.
    assert is_leveraged_or_inverse_etf("SHOP") is False
    assert is_leveraged_or_inverse_etf("SH.HK") is False


def test_extra_denylist_exact_match() -> None:
    assert is_leveraged_or_inverse_etf("ABCD", denylist=["abcd"]) is True
    assert is_leveraged_or_inverse_etf("ABCE", denylist=["ABCD"]) is False


# --------------------------------------------------------------------------- #
# Tier 1: KRX tracking label
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "label, expected",
    [
        ("일반", False),
        ("2X 레버리지", True),
        ("1X 인버스", True),
        ("2X 인버스", True),
        ("", None),
        (None, None),
        (float("nan"), None),
    ],
)
def test_tracking_label_classification(label, expected) -> None:
    assert tracking_label_is_leveraged_or_inverse(label) is expected


def test_tracking_label_overrides_plain_looking_name() -> None:
    assert (
        is_leveraged_or_inverse_etf("999999.KS", "KODEX 평범한 ETF", tracking_label="1X 인버스")
        is True
    )
    assert is_leveraged_or_inverse_etf("999999.KS", "KODEX 평범한 ETF", tracking_label="일반") is False


# --------------------------------------------------------------------------- #
# Tier 2: HKEX code ranges
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "code", ["7200", "7226", "7399", "7500", "7552", "7599", "7700", "7788", "87200", "87399"]
)
def test_hk_leveraged_inverse_ranges_blocked(code: str) -> None:
    assert hk_code_is_leveraged_or_inverse(code) is True
    assert is_leveraged_or_inverse_etf(f"{code}.HK") is True


@pytest.mark.parametrize("code", ["0005", "0700", "2800", "3033", "7199", "7400", "7600", "9988"])
def test_hk_regular_codes_not_blocked(code: str) -> None:
    assert is_leveraged_or_inverse_etf(f"{code}.HK", "Holdings Properties Products") is False


# --------------------------------------------------------------------------- #
# Tier 4: Korean names (+ KRX alpha codes must not be mistaken for "NX")
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "name",
    [
        "KODEX 200선물인버스2X",
        "KODEX 레버리지",
        "KODEX 코스닥150선물인버스",
        "TIGER 미국나스닥100레버리지(합성 H)",
        "KODEX 코스피 곱버스",
        "ACE 구글숏",
        "TIGER 200 롱숏",
        "KODEX 200롱코스닥150숏선물",
        "SOL 2배 어쩌고",
    ],
)
def test_korean_names_blocked(name: str) -> None:
    assert is_leveraged_or_inverse_etf("123456.KS", name) is True


@pytest.mark.parametrize(
    "ticker, name",
    [
        ("0112X0.KS", "마이티 200TR"),
        ("0073X0.KS", ""),
        ("0102X0.KS", ""),
        ("304660.KS", "KODEX 미국채울트라30년선물(H)"),
        ("005930.KS", "삼성전자"),
        ("305540.KS", "KODEX 2차전지산업"),
    ],
)
def test_krx_alpha_codes_and_plain_korean_names_not_blocked(ticker: str, name: str) -> None:
    assert is_leveraged_or_inverse_etf(ticker, name) is False


# --------------------------------------------------------------------------- #
# Tier 5: fund-context English rules
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "name",
    [
        "ProShares Ultra QQQ",
        "ProShares UltraPro QQQ",
        "ProShares UltraShort S&P500",
        "ProShares Short QQQ",
        "Direxion Daily S&P 500 Bull 3X Shares",
        "GraniteShares 2x Long NVDA Daily ETF",
        "Defiance Daily Target 2X Long TSLA ETF",
        "T-Rex 2X Long Tesla Daily Target ETF",
        "Leverage Shares 2X Long Apple ETF",
        "Some Fund -1x Daily",
        "Some Bear 1X Fund",
        "Some Inverse Fund",
        "ProShares Short S&P500",
        "Direxion Daily TSLA Bear 1X Shares",
        "-1x Short VIX Futures ETF",
        "CSOP NVIDIA Daily Max (2x) Leveraged Product",
    ],
)
def test_english_fund_names_blocked(name: str) -> None:
    assert is_leveraged_or_inverse_etf("ZZZZ", name, is_fund=True) is True
    # Unknown fund-ness (is_fund=None) still applies the rules.
    assert is_leveraged_or_inverse_etf("ZZZZ", name) is True


@pytest.mark.parametrize(
    "name",
    [
        "iShares Short Treasury Bond ETF",
        "Vanguard Short-Term Bond ETF",
        "Invesco Senior Leveraged Loan ETF",
        "SPDR S&P 500 ETF Trust",
        "ProShares S&P 500 Dividend Aristocrats ETF",
        "Invesco Leveraged Loan ETF",
        "Direxion NASDAQ-100 Equal Weighted Index Shares",
        "Sun Hung Kai Properties",
        "Hang Lung Properties",
        "ANTA Sports Products",
    ],
)
def test_english_fund_names_plain_not_blocked(name: str) -> None:
    assert is_leveraged_or_inverse_etf("ZZZZ", name, is_fund=True) is False


@pytest.mark.parametrize(
    "ticker, name",
    [
        ("PG", "Procter & Gamble Company"),
        ("PGR", "Progressive Corporation"),
        ("PLD", "Prologis, Inc."),
        ("UL", "Unilever PLC"),
        ("UCTT", "Ultra Clean Holdings, Inc."),
        ("TXG", "10x Genomics, Inc."),
        ("DD", "DuPont de Nemours, Inc."),
        ("SHOP", "Shopify Inc."),
    ],
)
def test_ordinary_stocks_skip_english_name_rules(ticker: str, name: str) -> None:
    assert is_leveraged_or_inverse_etf(ticker, name, is_fund=False) is False


# --------------------------------------------------------------------------- #
# filter helper
# --------------------------------------------------------------------------- #
def test_filter_uses_fund_column_and_tracking_labels() -> None:
    df = pd.DataFrame(
        {
            "Ticker": ["TQQQ", "PG", "ABCD", "XYZ"],
            "Company": ["ProShares UltraPro QQQ", "Procter & Gamble", "ProShares Ultra Foo", "Plain Co"],
            "Industry": ["Exchange Traded Fund", "Household Products", "Exchange Traded Fund", "Software"],
        }
    )
    kept, excluded = filter_leveraged_or_inverse(
        df, symbol_col="Ticker", name_col="Company", fund_col="Industry"
    )
    assert excluded == ["TQQQ", "ABCD"]
    assert kept["Ticker"].tolist() == ["PG", "XYZ"]

    kr = pd.DataFrame({"Symbol": ["111111.KS", "222222.KS"], "Name": ["KODEX A", "KODEX B"]})
    kept_kr, excluded_kr = filter_leveraged_or_inverse(
        kr, tracking_labels={"111111.KS": "일반", "222222.KS": "2X 레버리지"}
    )
    assert excluded_kr == ["222222.KS"]
    assert kept_kr["Symbol"].tolist() == ["111111.KS"]


def test_filter_handles_empty_and_missing_columns() -> None:
    empty = pd.DataFrame({"Symbol": []})
    kept, excluded = filter_leveraged_or_inverse(empty)
    assert kept.empty and excluded == []
    no_sym = pd.DataFrame({"Other": [1]})
    kept, excluded = filter_leveraged_or_inverse(no_sym)
    assert len(kept) == 1 and excluded == []


def test_split_ticker() -> None:
    assert split_ticker("005930.ks") == ("005930", "KS")
    assert split_ticker("0700.HK") == ("0700", "HK")
    assert split_ticker("BRK-B") == ("BRK-B", "")


# --------------------------------------------------------------------------- #
# core.krx_universe
# --------------------------------------------------------------------------- #
def _raw_krx() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "단축코드": ["069500", "122630", "114800", "0112X0", "261240", "360750"],
            "한글종목약명": [
                "KODEX 200",
                "KODEX 레버리지",
                "KODEX 인버스",
                "마이티 200TR",
                "KODEX 미국달러선물",
                "TIGER 미국S&P500",
            ],
            "추적배수": ["일반", "2X 레버리지", "1X 인버스", "일반", "일반", "일반"],
            "기초시장분류": ["국내", "국내", "국내", "국내", "해외", "해외"],
        }
    )


def test_normalize_krx_frame_schema_and_lookup() -> None:
    snap = normalize_krx_etf_frame(_raw_krx(), "2026-12-06")
    assert tuple(snap.columns) == TRACKING_SNAPSHOT_COLUMNS
    assert TRACKING_LABEL_COL == "TrackingLabel"
    assert snap["Symbol"].tolist()[0] == "069500.KS"
    labels = tracking_labels_from_snapshot(snap)
    assert labels["122630.KS"] == "2X 레버리지"


def test_normalize_krx_frame_rejects_duplicates_and_missing_columns() -> None:
    raw = _raw_krx()
    dup = pd.concat([raw, raw.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError):
        normalize_krx_etf_frame(dup, "2026-12-06")
    with pytest.raises(ValueError):
        normalize_krx_etf_frame(raw.drop(columns=["추적배수"]), "2026-12-06")


def test_rebuild_universes_from_snapshot() -> None:
    snap = normalize_krx_etf_frame(_raw_krx(), "2026-12-06")

    irp = rebuild_irp_universe(snap)
    assert irp["Symbol"].tolist() == ["069500.KS", "0112X0.KS", "261240.KS", "360750.KS"]

    domestic = eligible_etf_rows(snap, domestic_only=True)
    assert domestic["Symbol"].tolist() == ["069500.KS", "0112X0.KS"]

    existing = pd.DataFrame(
        {
            "Symbol": ["005930.KS", "035720.KQ", "069500.KS", "114800.KS", "999999.KS"],
            "Name": ["삼성전자", "BNK금융지주", "KODEX 200", "KODEX 인버스", "KODEX 폐지된ETF"],
        }
    )
    new, report = rebuild_korean_universe(
        snap, existing, old_irp_symbols=["069500.KS"], expected_stock_rows=2
    )
    assert new["Symbol"].tolist() == ["005930.KS", "035720.KQ", "069500.KS", "0112X0.KS"]
    assert report["stock_rows"] == 2
    assert "114800.KS" in report["removed"] and "999999.KS" in report["removed"]

    with pytest.raises(ValueError):
        rebuild_korean_universe(snap, existing, old_irp_symbols=[], expected_stock_rows=3)
