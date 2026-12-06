"""
Contract: checked-in universe CSVs contain no leveraged / inverse instruments (v5.2.0).

Also pins the KRX snapshot schema (single column name ``TrackingLabel`` shared by
the build script, the loader and these tests) and the policy anchors.

Usage (from repo root)
----------------------
    python -m pytest tests/contract/test_universe_csv_no_leveraged_inverse.py -q
"""

from __future__ import annotations

import os

import pandas as pd
import pytest

from core.krx_universe import (
    TRACKING_LABEL_COL,
    TRACKING_SNAPSHOT_COLUMNS,
    split_korean_universe_rows,
)
from core.universe_policy import filter_leveraged_or_inverse

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SNAPSHOT_PATH = os.path.join(REPO_ROOT, "policy_data", "krx_etf_tracking_multiple.csv")
US_SNAPSHOT_PATH = os.path.join(REPO_ROOT, "policy_data", "us_leveraged_inverse_etfs.csv")

REINCLUDED_KR_ETFS = {"292560.KS", "261240.KS", "138230.KS", "150460.KS"}


def _read(name: str) -> pd.DataFrame:
    return pd.read_csv(os.path.join(REPO_ROOT, name), dtype=str)


@pytest.fixture(scope="module")
def snapshot() -> pd.DataFrame:
    return pd.read_csv(SNAPSHOT_PATH, dtype=str)


@pytest.fixture(scope="module")
def labels(snapshot) -> dict:
    return dict(zip(snapshot["Symbol"], snapshot[TRACKING_LABEL_COL]))


def test_krx_snapshot_schema_uses_tracking_label(snapshot) -> None:
    assert tuple(snapshot.columns) == TRACKING_SNAPSHOT_COLUMNS
    assert TRACKING_LABEL_COL == "TrackingLabel"
    assert "TrackingMultiple" not in snapshot.columns
    assert snapshot["Symbol"].is_unique
    assert "일반" in set(snapshot[TRACKING_LABEL_COL])


@pytest.mark.parametrize(
    "csv_name, name_col",
    [
        ("screened_universe.csv", None),
        ("korean_universe.csv", "Name"),
        ("korean_etf_univers.csv", "Name"),
        ("hongkong_universe.csv", "Name"),
    ],
)
def test_checked_in_universes_have_no_leveraged_inverse(csv_name, name_col, labels) -> None:
    df = _read(csv_name)
    assert df["Symbol"].is_unique, f"duplicate symbols in {csv_name}"
    _kept, excluded = filter_leveraged_or_inverse(
        df, symbol_col="Symbol", name_col=name_col, tracking_labels=labels
    )
    assert excluded == [], f"{csv_name}: leveraged/inverse rows present: {excluded[:10]}"


@pytest.mark.parametrize("csv_name", ["korean_universe.csv", "korean_etf_univers.csv"])
def test_korean_etf_rows_that_are_in_krx_snapshot_are_plain(csv_name, labels) -> None:
    df = _read(csv_name)
    labelled = [labels[s] for s in df["Symbol"] if s in labels]
    assert labelled, "no overlap with the KRX snapshot"
    assert set(labelled) == {"일반"}


def test_korean_universe_keeps_350_stock_rows_and_anchors(snapshot) -> None:
    df = _read("korean_universe.csv")
    stocks, _etfs = split_korean_universe_rows(df, set(snapshot["Symbol"]))
    assert len(stocks) == 350
    assert (df["Symbol"].str.endswith(".KQ")).sum() == 150
    # Alpha-mixed KRX code must survive (old heuristic mistook it for "NX").
    assert "0112X0.KS" in set(df["Symbol"])


def test_regenerated_universe_row_counts_and_symbol_shape() -> None:
    """Pins the 2026-12-06 KRX regeneration (update when the snapshot is refreshed)."""
    irp = _read("korean_etf_univers.csv")
    kr = _read("korean_universe.csv")
    assert len(irp) == 1090
    assert len(kr) == 933
    assert irp["Symbol"].str.fullmatch(r"[0-9][0-9A-Z]{5}\.KS").all()
    etf_rows = kr[~kr["Symbol"].str.endswith(".KQ")]
    assert etf_rows["Symbol"].str.fullmatch(r"[0-9][0-9A-Z]{5}\.KS").all()
    # Long/short pair futures ETFs are excluded although KRX labels them "일반".
    assert not ({"360140.KS", "360150.KS"} & (set(irp["Symbol"]) | set(kr["Symbol"])))


def test_previously_manually_excluded_domestic_etfs_are_reincluded() -> None:
    kr = set(_read("korean_universe.csv")["Symbol"])
    irp = set(_read("korean_etf_univers.csv")["Symbol"])
    assert REINCLUDED_KR_ETFS <= kr
    assert REINCLUDED_KR_ETFS <= irp


def test_us_snapshot_if_present_has_schema_and_no_plain_etfs() -> None:
    if not os.path.exists(US_SNAPSHOT_PATH):
        pytest.skip("optional policy_data/us_leveraged_inverse_etfs.csv not generated")
    snap = pd.read_csv(US_SNAPSHOT_PATH, dtype=str)
    assert {"Symbol", "Name", "Category"} <= set(snap.columns)
    assert not ({"SPY", "QQQ", "SHV"} & set(snap["Symbol"]))
