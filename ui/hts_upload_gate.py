"""Pure helpers: when HTS 0621/0655 disk uploads exist vs continuity-restore gap.

Ops continuity zip intentionally excludes ``state/uploads`` (PII). After unpack,
ledger/sessions/audit restore but morning CSVs do not — operators must re-upload
before re-reconcile. Restore itself shows the snapshot session. Same-PC browser
refresh can re-run reconcile from saved uploads without reselect.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

PRIMARY_0621 = "0621_balance.csv"
PRIMARY_0655 = "0655_cash.csv"

# Operator-facing copy (Korean) — keep in sync with tests / OPERATOR_MANUAL.
MSG_RECONCILE_WITH_SAVED = (
    "확정 버튼이 아직 준비되지 않았습니다. "
    "위에서 `[정합 및 지시 분석 실행]`을 한 번 눌러 주세요 "
    "(파일 재선택 없이, 오늘 저장된 업로드로 동작합니다)."
)

MSG_NEED_HTS_REUPLOAD = (
    "확정 버튼이 아직 준비되지 않았습니다. "
    "운용 연속성 ZIP에는 HTS 원본(CSV)이 포함되지 않습니다. "
    "위에서 **0621·0655를 다시 업로드**한 뒤 `[정합 및 지시 분석 실행]`을 누르세요."
)

MSG_MISSING_0621_0655_NO_DISK = (
    "0621·0655 필수입니다. "
    "파일을 선택하세요. "
    "(운용데이터 복원 직후이거나 오늘 업로드가 없으면 재선택이 필요합니다 — "
    "연속성 ZIP은 HTS CSV를 담지 않습니다.)"
)

MSG_MISSING_0621_0655_UNEXPECTED = (
    "0621·0655 필수 (파일 선택 또는 이전에 저장한 업로드 필요)"
)

MSG_CONTINUITY_RESTORE_OK_SUFFIX = (
    " · HTS CSV(uploads)는 제외됨 — 「오늘의 실행」에서 0621·0655를 다시 올리세요"
)

MSG_SECTION1_NO_UPLOADS = (
    "오늘 저장된 0621·0655가 없습니다. "
    "브라우저 새로고침만 한 경우라면 파일을 다시 선택하세요. "
    "운용데이터 복원 직후라면 정상입니다(연속성 ZIP에 HTS CSV 미포함)."
)


def primary_balance_cash_present(stage_dir: Path) -> bool:
    """True when today's primary 0621/0655 files exist under ``state/uploads/<day>/``."""
    return (stage_dir / PRIMARY_0621).is_file() and (stage_dir / PRIMARY_0655).is_file()


def commit_not_ready_message(
    *,
    has_preview: bool,
    committed: bool,
    uploads_on_disk: bool,
) -> Optional[str]:
    """Warning under 2-b when commit is not ready; None if committed or preview ready."""
    if committed or has_preview:
        return None
    if uploads_on_disk:
        return MSG_RECONCILE_WITH_SAVED
    return MSG_NEED_HTS_REUPLOAD


def missing_0621_0655_error(*, uploads_on_disk: bool) -> str:
    """Error when reconcile pressed but 0621/0655 still unavailable."""
    if uploads_on_disk:
        # Should be rare (race / partial write); keep generic fallback.
        return MSG_MISSING_0621_0655_UNEXPECTED
    return MSG_MISSING_0621_0655_NO_DISK


def format_restore_status(n_files: int) -> str:
    """Status line after successful continuity unpack."""
    return f"복원 완료 · {n_files}개 파일{MSG_CONTINUITY_RESTORE_OK_SUFFIX}"
