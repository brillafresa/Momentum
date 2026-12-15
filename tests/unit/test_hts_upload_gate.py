"""HTS upload gate: continuity restore vs same-PC saved uploads."""

from __future__ import annotations

from pathlib import Path

from ui.hts_upload_gate import (
    MSG_CONTINUITY_RESTORE_OK_SUFFIX,
    MSG_MISSING_0621_0655_NO_DISK,
    MSG_NEED_HTS_REUPLOAD,
    MSG_RECONCILE_WITH_SAVED,
    MSG_SECTION1_NO_UPLOADS,
    commit_not_ready_message,
    format_restore_status,
    missing_0621_0655_error,
    primary_balance_cash_present,
)


def test_primary_balance_cash_present(tmp_path: Path) -> None:
    stage = tmp_path / "2026-12-15"
    stage.mkdir()
    assert primary_balance_cash_present(stage) is False
    (stage / "0621_balance.csv").write_text("a", encoding="utf-8")
    assert primary_balance_cash_present(stage) is False
    (stage / "0655_cash.csv").write_text("b", encoding="utf-8")
    assert primary_balance_cash_present(stage) is True


def test_commit_not_ready_distinguishes_disk_uploads() -> None:
    assert (
        commit_not_ready_message(has_preview=True, committed=False, uploads_on_disk=False)
        is None
    )
    assert (
        commit_not_ready_message(has_preview=False, committed=True, uploads_on_disk=True)
        is None
    )
    assert (
        commit_not_ready_message(has_preview=False, committed=False, uploads_on_disk=True)
        == MSG_RECONCILE_WITH_SAVED
    )
    msg = commit_not_ready_message(
        has_preview=False, committed=False, uploads_on_disk=False
    )
    assert msg == MSG_NEED_HTS_REUPLOAD
    assert "연속성 ZIP" in msg
    assert "0621" in msg and "0655" in msg


def test_missing_0621_0655_error_mentions_continuity_when_no_disk() -> None:
    err = missing_0621_0655_error(uploads_on_disk=False)
    assert err == MSG_MISSING_0621_0655_NO_DISK
    assert "연속성 ZIP" in err
    assert "재선택" in err


def test_format_restore_status_reminds_hts_reupload() -> None:
    text = format_restore_status(11)
    assert text.startswith("복원 완료 · 11개 파일")
    assert MSG_CONTINUITY_RESTORE_OK_SUFFIX in text
    assert "0621" in text


def test_section1_no_uploads_copy_is_operator_clear() -> None:
    assert "연속성 ZIP" in MSG_SECTION1_NO_UPLOADS
    assert "0621" in MSG_SECTION1_NO_UPLOADS
