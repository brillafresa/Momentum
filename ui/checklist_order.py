"""Sort execution-checklist rows for operator HTS entry order."""

from __future__ import annotations

from typing import Any, List, Mapping, Optional, Sequence


def infer_market(ticker: str, market: str = "") -> str:
    """Normalize market to KR / US (overseas). Unknown suffixes count as US."""
    m = str(market or "").strip().upper()
    if m in {"KR", "US"}:
        return m
    t = str(ticker or "").strip().upper()
    if t.endswith((".KS", ".KQ")):
        return "KR"
    return "US"


def market_rank(market: str) -> int:
    """Domestic first, then overseas."""
    m = str(market or "").strip().upper()
    if m == "KR":
        return 0
    if m == "US":
        return 1
    return 2


def sort_name_for_item(
    item: Any,
    *,
    names: Optional[Mapping[str, str]] = None,
) -> str:
    """Resolve display name used for 가나다 / A–Z ordering inside a market group."""
    data = item.__dict__ if hasattr(item, "__dict__") else dict(item)
    ticker = str(data.get("ticker") or "").strip()
    raw = str(data.get("name") or data.get("Name") or "").strip()
    if not raw and names and ticker:
        raw = str(names.get(ticker) or "").strip()
    if raw.endswith("(소수)"):
        raw = raw[: -len("(소수)")].strip()
    # Prefer name; fall back to ticker so unnamed rows still sort stably.
    key = raw or ticker or ""
    return key.casefold()


def sort_checklist_items(
    items: Sequence[Any],
    *,
    names: Optional[Mapping[str, str]] = None,
) -> List[Any]:
    """Order by (국내 KR, 해외 US), then 종목명 가나다/알파벳.

    Does not mutate ``items``. Stable for equal keys.
    """
    decorated = []
    for idx, item in enumerate(items):
        data = item.__dict__ if hasattr(item, "__dict__") else dict(item)
        ticker = str(data.get("ticker") or "").strip()
        market = infer_market(ticker, str(data.get("market") or ""))
        decorated.append(
            (
                market_rank(market),
                sort_name_for_item(item, names=names),
                ticker.casefold(),
                idx,
                item,
            )
        )
    decorated.sort(key=lambda row: (row[0], row[1], row[2], row[3]))
    return [row[4] for row in decorated]
