"""HTS upload slot / format validation (0621·0655·0632·9453·8570·9380).

Fail-closed: wrong slot or ambiguous look-alike files warn and block.
Pure filesystem + pandas — no Streamlit / network.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

import pandas as pd

from strategy.hts_parser import read_hts_csv

PathLike = Union[str, Path]

HTS_SLOTS: Tuple[str, ...] = ("0621", "0655", "0632", "9453", "8570", "9380")

_KR_CODE_RE = re.compile(r"^A?\d{6}(\.KS|\.KQ)?$", re.IGNORECASE)
_US_TICKER_RE = re.compile(r"^[A-Z]{1,5}(\.[A-Z]+)?$")

_SLOT_LABELS: Mapping[str, str] = {
    "0621": "0621 종합잔고",
    "0655": "0655 예수금",
    "0632": "0632 국내주식예약주문내역",
    "9453": "9453 해외주식예약주문내역",
    "8570": "8570 국내주식서버자동주문",
    "9380": "9380 해외주식서버자동주문",
}


@dataclass(frozen=True)
class HtsSlotCheck:
    """Result of validating one uploaded CSV against an expected HTS slot."""

    ok: bool
    slot: str
    message: str
    detected_as: Optional[str] = None
    scores: Tuple[Tuple[str, float], ...] = ()

    def to_dict(self) -> Dict[str, object]:
        return {
            "ok": self.ok,
            "slot": self.slot,
            "message": self.message,
            "detected_as": self.detected_as,
            "scores": list(self.scores),
        }


def _norm_col(name: object) -> str:
    return str(name or "").strip().replace(" ", "").lower()


def _colset(df: pd.DataFrame) -> Set[str]:
    return {_norm_col(c) for c in df.columns}


def _has_any(cols: Set[str], *needles: str) -> bool:
    want = {_norm_col(n) for n in needles}
    return bool(cols & want)


def _has_substr(cols: Set[str], *parts: str) -> bool:
    for c in cols:
        for p in parts:
            if _norm_col(p) in c:
                return True
    return False


def _code_columns(df: pd.DataFrame) -> List[str]:
    preferred = ("종목번호", "종목코드", "코드", "Symbol", "symbol")
    found: List[str] = []
    lower_map = {_norm_col(c): c for c in df.columns}
    for name in preferred:
        key = _norm_col(name)
        if key in lower_map:
            found.append(str(lower_map[key]))
    return found


def _market_votes(df: pd.DataFrame) -> Tuple[int, int]:
    """Count KR-like vs US-like ticker cells in known code columns."""
    kr = 0
    us = 0
    for col in _code_columns(df):
        for raw in df[col].tolist():
            text = str(raw or "").strip().replace(" ", "")
            if not text or text.lower() in {"nan", "none", "-"}:
                continue
            if _KR_CODE_RE.match(text):
                kr += 1
            elif _US_TICKER_RE.match(text.upper()) and not text.isdigit():
                us += 1
    return kr, us


_KR_EXCHANGE_TOKENS = ("KRX", "한국", "코스피", "코스닥", "KOSPI", "KOSDAQ")
_US_EXCHANGE_TOKENS = (
    "NASDAQ",
    "NYSE",
    "AMEX",
    "아멕스",
    "나스닥",
    "뉴욕",
)


def _column_values(df: pd.DataFrame, *names: str) -> List[str]:
    lower_map = {_norm_col(c): c for c in df.columns}
    out: List[str] = []
    for name in names:
        key = _norm_col(name)
        if key not in lower_map:
            continue
        col = lower_map[key]
        out.extend(str(v) for v in df[col].tolist())
    return out


def _exchange_votes(df: pd.DataFrame) -> Tuple[int, int]:
    """Count KR-like vs US-like labels in 거래소 / 주문거래소 cells."""
    kr = 0
    us = 0
    for raw in _column_values(df, "거래소", "주문거래소"):
        text = str(raw or "").strip()
        if not text or text.lower() in {"nan", "none", "-"}:
            continue
        upper = text.upper()
        if any(tok in text or tok in upper for tok in _KR_EXCHANGE_TOKENS):
            kr += 1
        elif any(tok in text or tok in upper for tok in _US_EXCHANGE_TOKENS):
            us += 1
    return kr, us


def _apply_market_exchange_votes(score: float, df: pd.DataFrame, *, prefer_kr: bool) -> float:
    """Blend ticker + exchange votes; prefer_kr=True for 0632/8570."""
    kr_t, us_t = _market_votes(df)
    kr_e, us_e = _exchange_votes(df)
    kr = kr_t + kr_e
    us = us_t + us_e
    if kr + us > 0:
        if prefer_kr:
            if kr >= us:
                score += 3.0 + min(kr, 5) * 0.2
            else:
                score -= 4.0 + min(us, 5) * 0.3
        else:
            if us >= kr:
                score += 3.0 + min(us, 5) * 0.2
            else:
                score -= 4.0 + min(kr, 5) * 0.3
    elif _nonempty_rows(df) == 0:
        # Header-only look-alike — fail-closed later via rival tie unless
        # column fingerprints already separated the pair.
        score += 0.2
    return score


def _nonempty_rows(df: pd.DataFrame) -> int:
    if df.empty:
        return 0
    mask = df.astype(str).apply(
        lambda s: s.map(lambda v: bool(str(v).strip()) and str(v).strip().lower() != "nan")
    )
    return int(mask.any(axis=1).sum())


def _score_0655(cols: Set[str], df: pd.DataFrame) -> float:
    score = 0.0
    if _has_substr(cols, "추정현금성자산", "추정현금"):
        score += 6.0
    if _has_any(cols, "항목", "항목명", "금액", "잔액"):
        score += 1.5
    # Content: D+2 style labels (long fixture puts label in 항목 cells)
    blob = " ".join(str(v) for v in df.astype(str).values.ravel()[:200])
    compact = blob.replace(" ", "").replace("＋", "+")
    compact_u = compact.upper()
    if "추정현금성자산(D+2)" in compact or "추정현금성자산D+2" in compact:
        score += 5.0
    elif "D+2" in compact_u and "추정현금" in compact:
        score += 4.0
    elif "D+2" in compact_u:
        score += 2.0
    if _has_any(cols, "예약번호", "등록번호", "보유량", "보유수량", "평가금액"):
        score -= 4.0
    return score


def _score_0621(cols: Set[str], df: pd.DataFrame) -> float:
    score = 0.0
    if _has_any(cols, "보유량", "보유수량"):
        score += 4.0
    if _has_any(cols, "평가금액", "평가액"):
        score += 3.0
    if _has_any(cols, "종목명", "name"):
        score += 1.0
    if _has_any(cols, "종목번호", "종목코드", "symbol"):
        score += 1.0
    if _has_any(cols, "평균단가", "현재가"):
        score += 1.0
    if _has_any(cols, "예약번호"):
        score -= 8.0
    if _has_substr(cols, "추정현금성자산"):
        score -= 6.0
    if _has_any(cols, "등록번호") and _has_any(cols, "이하조건", "조건가격"):
        score -= 5.0
    return score


def _score_reserve_base(cols: Set[str]) -> float:
    score = 0.0
    if _has_any(cols, "예약번호"):
        score += 4.0
    if _has_any(cols, "처리구분", "상태", "status"):
        score += 2.0
    if _has_any(cols, "매매구분"):
        score += 1.5
    if _has_any(cols, "예약수량", "주문수량"):
        score += 1.0
    if _has_any(cols, "예약실행일", "예약일자", "예약등록일", "접수일자", "주문일자"):
        score += 1.0
    if _has_any(cols, "보유량", "보유수량", "평가금액"):
        score -= 5.0
    if _has_substr(cols, "추정현금"):
        score -= 5.0
    if _has_any(cols, "등록번호") and _has_any(cols, "이하조건", "조건가격"):
        score -= 4.0
    return score


def _score_0632(cols: Set[str], df: pd.DataFrame) -> float:
    score = _score_reserve_base(cols)
    if score < 4.0:
        return score
    # Kairos KR 0632 headers (실파일에 종목코드가 없어도 구분 가능)
    if _has_any(cols, "주문실행기간", "예약등록일", "예약주문구분", "최종주문일"):
        score += 3.0
    # US-only Kairos markers — NOT bare 거래소 (KR 0632도 거래소=KRX 컬럼을 가짐)
    if _has_any(cols, "예약시간종류", "예약구분", "외화주문금액"):
        score -= 3.0
    if _has_any(cols, "종목번호") and not _has_any(cols, "종목코드"):
        score -= 1.0
    return _apply_market_exchange_votes(score, df, prefer_kr=True)


def _score_9453(cols: Set[str], df: pd.DataFrame) -> float:
    score = _score_reserve_base(cols)
    if score < 4.0:
        return score
    # Kairos US 9453 markers (거래소 컬럼 단독은 KR 0632와 공유 → 내용/다른 헤더로 판별)
    if _has_any(cols, "예약시간종류", "예약구분", "외화주문금액"):
        score += 3.0
    if _has_any(cols, "주문실행기간", "예약등록일", "예약주문구분", "최종주문일"):
        score -= 3.0
    if _has_any(cols, "종목번호"):
        score += 1.5
    return _apply_market_exchange_votes(score, df, prefer_kr=False)


def _score_auto_base(cols: Set[str]) -> float:
    score = 0.0
    if _has_any(cols, "등록번호"):
        score += 3.5
    if _has_any(cols, "이하조건", "조건가격", "감시가격"):
        score += 3.0
    if _has_any(cols, "처리상태", "상태", "status"):
        score += 1.5
    if _has_any(cols, "매매구분"):
        score += 1.0
    if _has_any(cols, "예약번호"):
        score -= 6.0
    if _has_any(cols, "보유량", "보유수량", "평가금액"):
        score -= 5.0
    if _has_substr(cols, "추정현금"):
        score -= 5.0
    return score


def _score_8570(cols: Set[str], df: pd.DataFrame) -> float:
    score = _score_auto_base(cols)
    if score < 4.0:
        return score
    # Kairos KR uses 주문거래소; bare 거래소 is the US 9380 header fingerprint
    if _has_any(cols, "주문거래소"):
        score += 1.5
    if _has_any(cols, "거래소") and not _has_any(cols, "주문거래소"):
        score -= 1.5
    score = _apply_market_exchange_votes(score, df, prefer_kr=True)
    if _has_any(cols, "주문거래소"):
        blob = " ".join(_column_values(df, "주문거래소")[:20])
        if "KRX" in blob.upper() or "한국" in blob:
            score += 1.5
        if any(x in blob.upper() or x in blob for x in _US_EXCHANGE_TOKENS):
            score -= 2.0
    return score


def _score_9380(cols: Set[str], df: pd.DataFrame) -> float:
    score = _score_auto_base(cols)
    if score < 4.0:
        return score
    if _has_any(cols, "거래소") and not _has_any(cols, "주문거래소"):
        score += 1.5
    if _has_any(cols, "주문거래소"):
        score -= 1.5
    score = _apply_market_exchange_votes(score, df, prefer_kr=False)
    if _has_any(cols, "주문거래소"):
        blob = " ".join(_column_values(df, "주문거래소")[:20])
        if any(x in blob.upper() or x in blob for x in _US_EXCHANGE_TOKENS):
            score += 1.5
        if "KRX" in blob.upper():
            score -= 2.0
    elif _has_any(cols, "거래소"):
        blob = " ".join(_column_values(df, "거래소")[:20])
        if any(x in blob.upper() or x in blob for x in _US_EXCHANGE_TOKENS):
            score += 1.5
        if "KRX" in blob.upper():
            score -= 2.0
    return score


_SCORERS = {
    "0621": _score_0621,
    "0655": _score_0655,
    "0632": _score_0632,
    "9453": _score_9453,
    "8570": _score_8570,
    "9380": _score_9380,
}

# Minimum absolute score to accept a slot match
_MIN_ACCEPT = {
    "0621": 5.0,
    "0655": 5.0,
    "0632": 5.0,
    "9453": 5.0,
    "8570": 5.0,
    "9380": 5.0,
}


def score_hts_slots(df: pd.DataFrame) -> Dict[str, float]:
    """Return raw fingerprint scores for every known HTS slot."""
    cols = _colset(df)
    return {slot: float(fn(cols, df)) for slot, fn in _SCORERS.items()}


def classify_hts_csv(df: pd.DataFrame) -> Optional[str]:
    """Best-guess slot, or None when empty / ambiguous / below threshold."""
    scores = score_hts_slots(df)
    ordered = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    if not ordered:
        return None
    best_slot, best = ordered[0]
    if best < _MIN_ACCEPT.get(best_slot, 5.0):
        return None
    if len(ordered) > 1 and ordered[1][1] >= best - 1e-9:
        # Tie or near-tie → refuse to classify (look-alike)
        if ordered[1][1] >= best - 0.05:
            return None
    return best_slot


def validate_hts_slot(slot: str, path: PathLike) -> HtsSlotCheck:
    """Validate that ``path`` content matches the expected HTS ``slot``.

    Wrong-slot and look-alike uploads return ``ok=False`` with a Korean message.
    """
    expected = str(slot).strip()
    if expected not in _SCORERS:
        return HtsSlotCheck(
            ok=False,
            slot=expected,
            message=f"알 수 없는 HTS 슬롯: {expected}",
        )
    label = _SLOT_LABELS.get(expected, expected)
    try:
        df = read_hts_csv(path)
    except Exception as exc:  # noqa: BLE001 — surface to operator
        return HtsSlotCheck(
            ok=False,
            slot=expected,
            message=f"{label}: CSV를 읽을 수 없습니다 ({exc})",
        )

    scores = score_hts_slots(df)
    ranked = tuple(sorted(scores.items(), key=lambda kv: kv[1], reverse=True))
    own = float(scores.get(expected, 0.0))
    detected = classify_hts_csv(df)

    if own < _MIN_ACCEPT[expected]:
        hint = ""
        if detected and detected != expected:
            hint = f" (감지: {_SLOT_LABELS.get(detected, detected)})"
        elif ranked and ranked[0][0] != expected and ranked[0][1] >= _MIN_ACCEPT.get(ranked[0][0], 5.0):
            hint = f" (감지: {_SLOT_LABELS.get(ranked[0][0], ranked[0][0])})"
        return HtsSlotCheck(
            ok=False,
            slot=expected,
            message=f"{label} 형식이 아닙니다. 올바른 HTS 화면에서 저장한 CSV를 올려 주세요.{hint}",
            detected_as=detected or (ranked[0][0] if ranked else None),
            scores=ranked,
        )

    # Unique winner required — block look-alikes (0632↔9453, 8570↔9380, …)
    rivals = [
        (s, v)
        for s, v in scores.items()
        if s != expected and v >= own - 0.05 and v >= _MIN_ACCEPT.get(s, 5.0) * 0.8
    ]
    strong_rivals = [(s, v) for s, v in rivals if v >= own - 1e-9]
    if strong_rivals:
        rival = max(strong_rivals, key=lambda kv: kv[1])[0]
        return HtsSlotCheck(
            ok=False,
            slot=expected,
            message=(
                f"{label} 슬롯에 다른 화면 파일이 올라온 것 같습니다. "
                f"감지: {_SLOT_LABELS.get(rival, rival)}. "
                f"슬롯과 파일이 일치하는지 확인하세요."
            ),
            detected_as=rival,
            scores=ranked,
        )

    if detected is not None and detected != expected:
        return HtsSlotCheck(
            ok=False,
            slot=expected,
            message=(
                f"{label} 슬롯과 파일 내용이 일치하지 않습니다. "
                f"감지: {_SLOT_LABELS.get(detected, detected)}."
            ),
            detected_as=detected,
            scores=ranked,
        )

    return HtsSlotCheck(
        ok=True,
        slot=expected,
        message="ok",
        detected_as=expected,
        scores=ranked,
    )


def validate_hts_uploads(
    mapping: Mapping[str, Optional[PathLike]],
) -> List[HtsSlotCheck]:
    """Validate each provided ``{slot: path}`` entry; skip ``None`` paths."""
    out: List[HtsSlotCheck] = []
    for slot, path in mapping.items():
        if path is None:
            continue
        out.append(validate_hts_slot(str(slot), path))
    return out


def first_hts_upload_error(
    mapping: Mapping[str, Optional[PathLike]],
) -> Optional[HtsSlotCheck]:
    """Return the first failing check, or None when all present files are ok."""
    for check in validate_hts_uploads(mapping):
        if not check.ok:
            return check
    return None
