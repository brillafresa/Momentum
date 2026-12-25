"""Overseas checklist names come from portfolio/cache, not ticker-only."""

from __future__ import annotations

import json
from pathlib import Path

from strategy.models import OrderIntent, PortfolioState, PositionState, SlotStatus
from ui.checklist_order import sort_checklist_items
from ui.ticker_names import (
    ensure_symbol_names,
    load_symbol_names_cache,
    merge_ticker_names,
    names_from_portfolio,
    save_symbol_names_cache,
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


def test_ensure_fetches_only_missing_bb_bbnx_not_aten(tmp_path: Path):
    cache = tmp_path / "symbol_names_cache.json"
    cache.write_text(json.dumps({"ATEN": "A10 Networks, Inc."}), encoding="utf-8")
    calls: list[str] = []

    def fetcher(sym: str) -> str:
        calls.append(sym)
        return {"BB": "BlackBerry Limited", "BBNX": "Beta Bionics, Inc."}[sym]

    filled = ensure_symbol_names(
        ["ATEN", "BB", "BBNX"],
        cache,
        existing_names={"ATEN": "A10 네트웍스"},
        fetcher=fetcher,
    )
    assert calls == ["BB", "BBNX"]
    assert filled["ATEN"] == "A10 네트웍스"
    assert filled["BB"] == "BlackBerry Limited"
    assert filled["BBNX"] == "Beta Bionics, Inc."


def test_ensure_reload_returns_saved_names(tmp_path: Path):
    cache = tmp_path / "symbol_names_cache.json"
    cache.write_text(json.dumps({"ATEN": "A10 Networks, Inc."}), encoding="utf-8")

    def fetcher(sym: str) -> str:
        return {"BB": "BlackBerry Limited", "BBNX": "Beta Bionics, Inc."}[sym]

    ensure_symbol_names(
        ["ATEN", "BB", "BBNX"],
        cache,
        existing_names={"ATEN": "A10 네트웍스"},
        fetcher=fetcher,
    )
    reloaded = load_symbol_names_cache(cache)
    assert reloaded["BB"] == "BlackBerry Limited"
    assert reloaded["BBNX"] == "Beta Bionics, Inc."
    assert reloaded["ATEN"] == "A10 Networks, Inc."


def test_ensure_fetcher_exception_keeps_old_map(tmp_path: Path):
    cache = tmp_path / "symbol_names_cache.json"
    original = {"ATEN": "A10 Networks, Inc."}
    cache.write_text(json.dumps(original), encoding="utf-8")

    def fetcher(sym: str) -> str:
        raise RuntimeError(f"lookup failed: {sym}")

    filled = ensure_symbol_names(
        ["ATEN", "BB", "BBNX"],
        cache,
        existing_names={"ATEN": "A10 네트웍스"},
        fetcher=fetcher,
    )
    assert filled["ATEN"] == "A10 네트웍스"
    assert "BB" not in filled
    assert "BBNX" not in filled
    assert load_symbol_names_cache(cache) == original


def test_save_skips_empty_and_ticker_identical_names(tmp_path: Path):
    cache = tmp_path / "symbol_names_cache.json"
    save_symbol_names_cache(cache, {"ATEN": "A10 Networks, Inc.", "BB": "BB", "BBNX": ""})
    saved = load_symbol_names_cache(cache)
    assert saved == {"ATEN": "A10 Networks, Inc."}


def test_ensure_skips_ticker_identical_fetcher_result(tmp_path: Path):
    cache = tmp_path / "symbol_names_cache.json"

    def fetcher(sym: str) -> str:
        return "BB" if sym == "BB" else "Beta Bionics, Inc."

    filled = ensure_symbol_names(["BB", "BBNX"], cache, fetcher=fetcher)
    assert "BB" not in filled
    assert filled["BBNX"] == "Beta Bionics, Inc."
    saved = load_symbol_names_cache(cache)
    assert "BB" not in saved
    assert saved["BBNX"] == "Beta Bionics, Inc."
