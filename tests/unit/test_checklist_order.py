"""Checklist row order: KR before US, then name (가나다 / A–Z)."""

from __future__ import annotations

from dataclasses import dataclass

from strategy.models import OrderIntent, TrailingAutoDiff
from ui.checklist_order import infer_market, sort_checklist_items


@dataclass
class _Named:
    ticker: str
    market: str = ""
    name: str = ""


def test_infer_market_from_suffix_and_field():
    assert infer_market("005930.KS", "") == "KR"
    assert infer_market("035760.KQ", "US") == "US"  # explicit field wins
    assert infer_market("AAPL", "") == "US"
    assert infer_market("0700.HK", "") == "US"


def test_sort_kr_before_us_then_hangul_name():
    items = [
        OrderIntent("AAPL", "BUY", 1, "SCHEDULED", "NEW_ENTRY", market="US"),
        OrderIntent("005930.KS", "BUY", 1, "SCHEDULED", "NEW_ENTRY", market="KR"),
        OrderIntent("035760.KQ", "BUY", 1, "SCHEDULED", "NEW_ENTRY", market="KR"),
        OrderIntent("MSFT", "BUY", 1, "SCHEDULED", "NEW_ENTRY", market="US"),
    ]
    names = {
        "005930.KS": "삼성전자",
        "035760.KQ": "CJ ENM",
        "AAPL": "Apple",
        "MSFT": "Microsoft",
    }
    ordered = sort_checklist_items(items, names=names)
    assert [i.ticker for i in ordered] == [
        "035760.KQ",  # CJ ENM
        "005930.KS",  # 삼성전자
        "AAPL",
        "MSFT",
    ]


def test_sort_uses_item_name_when_present():
    items = [
        _Named("ZZZ", market="KR", name="하나"),
        _Named("AAA", market="KR", name="가나다"),
        _Named("BBB", market="US", name="Zebra"),
        _Named("CCC", market="US", name="Alpha"),
    ]
    ordered = sort_checklist_items(items)
    assert [i.ticker for i in ordered] == ["AAA", "ZZZ", "CCC", "BBB"]


def test_trailing_diffs_sort_same_rule():
    items = [
        TrailingAutoDiff("MSFT", "REGISTER", "US", 100.0, 2),
        TrailingAutoDiff("005930.KS", "MODIFY", "KR", 70000.0, 10),
        TrailingAutoDiff("AAPL", "DELETE", "US", 0.0, 0),
    ]
    names = {"005930.KS": "삼성전자", "AAPL": "Apple", "MSFT": "Microsoft"}
    ordered = sort_checklist_items(items, names=names)
    assert [i.ticker for i in ordered] == ["005930.KS", "AAPL", "MSFT"]
