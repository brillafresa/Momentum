"""Offline helpers: missing candidate names, skip rows, and scheduled buys."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from app import (
    _fill_missing_display_names,
    _has_distinct_display_name,
    _name_fill_symbols,
    _plan_scheduled_buy_tickers,
)


class _Plan:
    def __init__(self, buys):
        self.scheduled_buys = buys


class _Buy:
    def __init__(self, ticker: str):
        self.ticker = ticker


def test_has_distinct_display_name_rejects_ticker_only():
    assert _has_distinct_display_name("BB", {"BB": "BlackBerry Limited"})
    assert not _has_distinct_display_name("BB", {"BB": "BB"})
    assert not _has_distinct_display_name("BB", {"BB": ""})
    assert not _has_distinct_display_name("BB", {})


def test_plan_scheduled_buy_tickers_reads_dict_and_object_rows():
    plan = _Plan([{"ticker": "BBNX"}, _Buy("XYZ"), {"ticker": ""}])
    assert _plan_scheduled_buy_tickers(plan) == ["BBNX", "XYZ"]
    assert _plan_scheduled_buy_tickers(None) == []


def test_name_fill_symbols_uniques_candidates_rejects_and_buys():
    plan = _Plan([{"ticker": "BBNX"}, _Buy("XYZ")])
    assert _name_fill_symbols(["BB", "BB", "ATEN"], ["BBNX"], plan) == [
        "BB",
        "ATEN",
        "BBNX",
        "XYZ",
    ]


def test_fill_missing_display_names_noop_outside_streamlit(tmp_path: Path, monkeypatch):
    import app as app_mod

    cache = tmp_path / "symbol_names_cache.json"
    cache.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(app_mod, "SYMBOL_NAMES_CACHE_PATH", cache)
    names = {"ATEN": "A10 네트웍스"}
    assert _fill_missing_display_names(names, ["BB", "BBNX"]) == names
    assert cache.read_text(encoding="utf-8") == "{}"


def test_fill_missing_display_names_fetches_once_then_skips_attempted(monkeypatch):
    import app as app_mod

    monkeypatch.setattr(app_mod, "_streamlit_script_running", lambda: True)
    st.session_state["name_lookup_attempted"] = set()
    calls: list[tuple[str, ...]] = []

    def fake_cache(symbols, cache_path, existing_items):
        calls.append(tuple(symbols))
        return {"BB": "BlackBerry Limited", "BBNX": "Beta Bionics, Inc."}

    monkeypatch.setattr(app_mod, "_cached_ensure_symbol_names", fake_cache)
    names = {"ATEN": "A10 네트웍스"}
    filled = _fill_missing_display_names(names, ["ATEN", "BB", "BBNX"])
    assert calls == [("BB", "BBNX")]
    assert filled["ATEN"] == "A10 네트웍스"
    assert filled["BB"] == "BlackBerry Limited"
    assert filled["BBNX"] == "Beta Bionics, Inc."

    again = _fill_missing_display_names(names, ["ATEN", "BB", "BBNX"])
    assert calls == [("BB", "BBNX")]
    assert again == names
    st.session_state["name_lookup_attempted"] = set()
