"""
Loader-level tests for the leveraged / inverse exclusion (v5.2.0).

``universe_utils.load_universe_file`` / ``load_korean_universe`` must drop
leveraged & inverse rows defensively even if they sneak into the CSVs, and must
fail open (name / code-range / curated rules only) when ``policy_data/`` is absent.

Usage (from repo root)
----------------------
    python -m pytest tests/unit/test_universe_loader_leveraged_inverse.py -q
"""

from __future__ import annotations

import os

import pandas as pd
import pytest

import universe_utils
from core.krx_universe import TRACKING_LABEL_COL


def _write_csv(path: str, rows: dict) -> None:
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")


@pytest.fixture()
def workdir(tmp_path, monkeypatch):
    """Isolated cwd: loaders use repo-root-relative CSV paths."""
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _seed_free(workdir) -> None:
    _write_csv("screened_universe.csv", {"Symbol": ["AAPL", "TQQQ", "SH"]})
    _write_csv(
        "korean_universe.csv",
        {
            "Symbol": ["005930.KS", "114800.KS", "0112X0.KS", "122630.KS"],
            "Name": ["삼성전자", "KODEX 인버스", "마이티 200TR", "KODEX 레버리지"],
        },
    )
    _write_csv(
        "hongkong_universe.csv",
        {"Symbol": ["0005.HK", "7226.HK"], "Name": ["HSBC Holdings", "CSOP Hang Seng Index Daily (2x) Leveraged"]},
    )


def test_load_free_excludes_leveraged_inverse_in_all_markets(workdir) -> None:
    _seed_free(workdir)
    ok, symbols, msg = universe_utils.load_universe_file(universe_utils.MODE_FREE)
    assert ok is True
    assert symbols == ["AAPL", "005930.KS", "0112X0.KS", "0005.HK"]
    assert "레버리지/인버스 제외 5개" in msg


def test_load_korean_universe_excludes_inverse(workdir) -> None:
    _seed_free(workdir)
    ok, symbols, msg = universe_utils.load_korean_universe()
    assert ok is True
    assert symbols == ["005930.KS", "0112X0.KS"]
    assert "레버리지/인버스 제외 2개" in msg


def test_load_irp_excludes_long_short_and_keeps_krx_alpha_codes(workdir) -> None:
    _write_csv(
        "korean_etf_univers.csv",
        {
            "Symbol": ["069500.KS", "0112X0.KS", "123456.KS"],
            "Name": ["KODEX 200", "마이티 200TR", "TIGER 200 롱숏"],
        },
    )
    ok, symbols, msg = universe_utils.load_universe_file(universe_utils.MODE_IRP)
    assert ok is True
    assert symbols == ["069500.KS", "0112X0.KS"]
    assert "레버리지/인버스 제외 1개" in msg


def test_krx_snapshot_label_excludes_plain_looking_name(workdir) -> None:
    os.makedirs(universe_utils.POLICY_DATA_DIR, exist_ok=True)
    _write_csv(
        universe_utils.KRX_TRACKING_SNAPSHOT_PATH,
        {
            "Symbol": ["111111.KS", "222222.KS"],
            "Name": ["KODEX 평범", "KODEX 평범2"],
            TRACKING_LABEL_COL: ["일반", "2X 레버리지"],
            "MarketScope": ["국내", "국내"],
            "AsOf": ["2026-12-06", "2026-12-06"],
        },
    )
    _write_csv("korean_etf_univers.csv", {"Symbol": ["111111.KS", "222222.KS"], "Name": ["KODEX 평범", "KODEX 평범2"]})
    ok, symbols, _msg = universe_utils.load_universe_file(universe_utils.MODE_IRP)
    assert ok is True
    assert symbols == ["111111.KS"]


def test_policy_snapshots_fail_open_when_missing(workdir) -> None:
    assert universe_utils.load_krx_tracking_labels() == {}
    assert universe_utils.load_us_leveraged_inverse_denylist() == frozenset()


def test_us_snapshot_denylist_is_used_by_loader(workdir) -> None:
    os.makedirs(universe_utils.POLICY_DATA_DIR, exist_ok=True)
    _write_csv(
        universe_utils.US_LEVERAGED_INVERSE_SNAPSHOT_PATH,
        {"Symbol": ["NEWLI"], "Name": ["New LI"], "Category": ["Trading--Leveraged Equity"]},
    )
    _write_csv("screened_universe.csv", {"Symbol": ["AAPL", "NEWLI"]})
    ok, symbols, _msg = universe_utils.load_universe_file(universe_utils.MODE_FREE)
    assert ok is True
    assert symbols == ["AAPL"]
