"""
Offline contracts for scan save/load Tradeable filtering (v5.1.0).

Purpose
-------
- ``tradeable_only=True`` drops high-FMS but Tradeable=False names (안랩 scenario).
- ``tradeable_only=False`` keeps them.
- CSV Tradeable NaN is fail-closed (False).
- Legacy CSV without Tradeable falls back to Filter_Status / FMS != -999.

Isolates via ``monkeypatch.chdir(tmp_path)`` so production ``scan_results/``
is never touched. No network I/O.

Usage (from repo root)
----------------------
    python -m pytest tests/unit/test_scan_results_tradeable_filter.py -q
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from universe_utils import (
    MODE_FREE,
    load_latest_scan_results,
    save_scan_results,
)


def _sample_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "FMS": [5.0, 8.0, 1.5],
            "Tradeable": [True, False, True],
            "Filter_Status": ["정상", "치명적 변동성", "정상"],
            "R_3M": [0.2, 0.5, 0.1],
        },
        index=["KEEP_A", "HIGH_DQ", "KEEP_B"],
    )


def test_save_tradeable_only_excludes_high_fms_dq(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    df = _sample_frame()
    ok, msg, n = save_scan_results(
        df, fms_threshold=0.0, mode=MODE_FREE, tradeable_only=True
    )
    assert ok
    assert n == 2
    assert "Tradeable" in msg or "제외" in msg or "2" in msg
    latest = Path("scan_results") / "latest_scan_results_free.csv"
    assert latest.exists()
    saved = pd.read_csv(latest, index_col=0)
    assert "HIGH_DQ" not in saved.index
    assert set(saved.index) == {"KEEP_A", "KEEP_B"}


def test_save_tradeable_only_false_keeps_dq(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    df = _sample_frame()
    ok, _, n = save_scan_results(
        df, fms_threshold=0.0, mode=MODE_FREE, tradeable_only=False
    )
    assert ok
    assert n == 3
    saved = pd.read_csv(
        Path("scan_results") / "latest_scan_results_free.csv", index_col=0
    )
    assert "HIGH_DQ" in saved.index


def test_load_tradeable_only_and_nan_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    scan_dir = Path("scan_results")
    scan_dir.mkdir()
    frame = pd.DataFrame(
        {
            "FMS": [4.0, 9.0, 3.0],
            "Tradeable": [True, False, float("nan")],
            "Filter_Status": ["정상", "치명적 변동성", "정상"],
        },
        index=["OK", "DQ", "NAN_TRADEABLE"],
    )
    path = scan_dir / "scan_results_free_20261205_120000.csv"
    frame.to_csv(path)

    ok, loaded, _ = load_latest_scan_results(
        fms_threshold=0.0, mode=MODE_FREE, tradeable_only=True
    )
    assert ok
    assert "OK" in loaded.index
    assert "DQ" not in loaded.index
    assert "NAN_TRADEABLE" not in loaded.index  # NaN → False fail-closed


def test_load_legacy_csv_without_tradeable_column(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    scan_dir = Path("scan_results")
    scan_dir.mkdir()
    legacy = pd.DataFrame(
        {
            "FMS": [2.0, -999.0, 1.0],
            "Filter_Status": ["정상", "치명적 변동성", "정상"],
        },
        index=["LEGACY_OK", "LEGACY_DQ", "LEGACY_OK2"],
    )
    legacy.to_csv(scan_dir / "scan_results_free_20250101_000000.csv")

    ok, loaded, _ = load_latest_scan_results(
        fms_threshold=0.0, mode=MODE_FREE, tradeable_only=True
    )
    assert ok
    assert "LEGACY_DQ" not in loaded.index
    assert set(loaded.index) == {"LEGACY_OK", "LEGACY_OK2"}
