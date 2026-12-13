"""Offline regression: batch FMS scoring isolates LinAlgError symbols."""

from __future__ import annotations

from typing import List, Sequence

import numpy as np
import pandas as pd
import pytest

from run_daily_batch import _sanitize_price_columns, _score_panel_resilient


def _good_frame(n: int = 80) -> pd.DataFrame:
    idx = pd.bdate_range("2024-01-02", periods=n)
    rng = np.random.default_rng(7)
    a = 100.0 * np.exp(np.cumsum(0.001 + rng.normal(0, 0.01, size=n)))
    b = 50.0 * np.exp(np.cumsum(0.0005 + rng.normal(0, 0.01, size=n)))
    return pd.DataFrame({"GOOD_A": a, "GOOD_B": b, "TOXIC": a.copy()}, index=idx)


def test_sanitize_drops_sparse_and_non_positive() -> None:
    idx = pd.bdate_range("2024-01-02", periods=40)
    prices = pd.DataFrame(
        {
            "OK": np.linspace(10.0, 20.0, 40),
            "SPARSE": [np.nan] * 30 + [1.0] * 10,
            "NEG": [-1.0] * 40,
            "INF": [np.inf] * 40,
        },
        index=idx,
    )
    cleaned, dropped = _sanitize_price_columns(prices)
    assert list(cleaned.columns) == ["OK"]
    assert set(dropped) == {"SPARSE", "NEG", "INF"}


def test_score_panel_resilient_isolates_linalg_failure() -> None:
    prices = _good_frame()
    calls: List[tuple] = []

    def fake_score(px, reference_prices_krw=None, ohlc_data=None, symbols=None):
        syms: Sequence[str] = list(symbols or px.columns)
        calls.append(tuple(syms))
        if "TOXIC" in syms:
            raise np.linalg.LinAlgError("SVD did not converge in Linear Least Squares")
        rows = []
        for s in syms:
            rows.append({"Symbol": s, "FMS": 1.0, "Delta_FMS": 0.0})
        return pd.DataFrame(rows).set_index("Symbol")

    mom, skipped = _score_panel_resilient(
        fake_score,
        prices,
        ohlc_data=None,
        symbols=["GOOD_A", "GOOD_B", "TOXIC"],
    )
    assert skipped == ["TOXIC"]
    assert set(mom.index.astype(str)) == {"GOOD_A", "GOOD_B"}
    assert any(len(c) == 1 and c[0] == "TOXIC" for c in calls)


def test_score_panel_resilient_all_good_chunked_calls() -> None:
    prices = _good_frame()[["GOOD_A", "GOOD_B"]]
    calls = []

    def fake_score(px, reference_prices_krw=None, ohlc_data=None, symbols=None):
        syms = list(symbols or px.columns)
        calls.append(tuple(syms))
        return pd.DataFrame(
            [{"Symbol": s, "FMS": 2.0} for s in syms]
        ).set_index("Symbol")

    mom, skipped = _score_panel_resilient(
        fake_score,
        prices,
        ohlc_data=None,
        symbols=["GOOD_A", "GOOD_B"],
        chunk_size=32,
    )
    assert skipped == []
    assert len(calls) == 1
    assert set(mom.index.astype(str)) == {"GOOD_A", "GOOD_B"}

    calls.clear()
    mom2, skipped2 = _score_panel_resilient(
        fake_score,
        prices,
        ohlc_data=None,
        symbols=["GOOD_A", "GOOD_B"],
        chunk_size=1,
    )
    assert skipped2 == []
    assert len(calls) == 2
    assert set(mom2.index.astype(str)) == {"GOOD_A", "GOOD_B"}
