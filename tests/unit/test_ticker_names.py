"""Overseas checklist names come from portfolio/cache, not ticker-only."""

from __future__ import annotations

import json
from pathlib import Path

from strategy.models import OrderIntent, PortfolioState, PositionState, SlotStatus
from ui.checklist_order import sort_checklist_items
from ui.ticker_names import (
    load_symbol_names_cache,
    merge_ticker_names,
    names_from_portfolio,
)


def test_names_from_portfolio_us_korean():
    port = PortfolioState(
        asof="2026-12-13",
        positions={
            "ACM": PositionState(
                ticker="ACM",
                name="애이콤 테크놀로지",
                market="US",
                slot_status=SlotStatus.OUT.value,
                shares=1,
                avg_price=1.0,
            ),
            "ZZZ": PositionState(
                ticker="ZZZ",
                name="지즈",
                market="US",
                slot_status=SlotStatus.OUT.value,
                shares=1,
                avg_price=1.0,
            ),
        },
    )
    names = names_from_portfolio(port)
    assert names["ACM"] == "애이콤 테크놀로지"


def test_cache_and_portfolio_merge_prefers_later(tmp_path: Path):
    cache = tmp_path / "symbol_names_cache.json"
    cache.write_text(json.dumps({"ACM": "AECOM", "BILL": "Bill Holdings"}), encoding="utf-8")
    merged = merge_ticker_names(
        load_symbol_names_cache(cache),
        {"ACM": "애이콤 테크놀로지"},
    )
    assert merged["ACM"] == "애이콤 테크놀로지"
    assert merged["BILL"] == "Bill Holdings"


def test_us_checklist_sort_by_korean_name_not_ticker():
    """Without names, APPN < BILL by ticker; with 한글 names, 빌 before 애피언."""
    items = [
        OrderIntent("APPN", "SELL", 1, "EMERGENCY", "EXIT_HARD_STOP", market="US"),
        OrderIntent("BILL", "SELL", 1, "EMERGENCY", "EXIT_HARD_STOP", market="US"),
        OrderIntent("005930.KS", "SELL", 1, "EMERGENCY", "EXIT_HARD_STOP", market="KR"),
    ]
    names = {
        "005930.KS": "삼성전자",
        "APPN": "애피언",
        "BILL": "빌 홀딩스",
    }
    ordered = sort_checklist_items(items, names=names)
    assert [i.ticker for i in ordered] == ["005930.KS", "BILL", "APPN"]
