"""Mirae Kairos HTS CSV parsers (0621 / 0655 / 8570 / 9380 / 0632 / 9453).

Filesystem I/O only — no network. Encoding try-order: cp949 → utf-8-sig → utf-8.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union

import pandas as pd

from strategy.models import (
    AutoWatchOrder,
    HtsHolding,
    HtsParseResult,
    ReservationOrder,
)

PathLike = Union[str, Path]
_ENCODINGS: Tuple[str, ...] = ("cp949", "utf-8-sig", "utf-8")
_EXCEL_EPOCH = datetime(1899, 12, 30)
_CURRENCY_CODE_RE = re.compile(
    r"^(?:USD|KRW|HKD|JPY|EUR|GBP|CNY|CNH)\s*",
    re.IGNORECASE,
)
_CURRENCY_PREFIX_RE = re.compile(r"^[₩$€¥£]\s*")
_THOUSAND_SPACE_RE = re.compile(r"(?<=\d)\s+(?=\d)")
_PCT_RE = re.compile(r"%")
_SHARE_UNIT_RE = re.compile(r"주")
_LEADING_QUOTE_RE = re.compile(r"^'+")
_KR_CODE_RE = re.compile(r"^A?(\d{6})$", re.IGNORECASE)


def read_hts_csv(path: PathLike) -> pd.DataFrame:
    """Load an HTS CSV trying cp949 → utf-8-sig → utf-8."""
    p = Path(path)
    last_err: Optional[Exception] = None
    for enc in _ENCODINGS:
        try:
            return pd.read_csv(p, encoding=enc, dtype=str).fillna("")
        except Exception as exc:  # noqa: BLE001 — try next encoding
            last_err = exc
    raise ValueError(f"Failed to read HTS CSV {p}: {last_err}")


def normalize_number(raw: Any) -> Optional[float]:
    """Strip ISO currency codes, currency symbols, thousand spaces, %, 주; return float or None.

    Kairos 9380 ``이하조건`` cells look like ``USD 17.8500``. KR rows keep
    ``₩`` / thousand-space forms such as ``₩1,000`` and ``198 600``.
    """
    if raw is None:
        return None
    try:
        if isinstance(raw, float) and math.isnan(raw):
            return None
    except TypeError:
        pass
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return float(raw)
    text = str(raw).strip()
    if not text or text.lower() in {"nan", "none", "-", "—"}:
        return None
    text = _CURRENCY_CODE_RE.sub("", text)
    text = _CURRENCY_PREFIX_RE.sub("", text)
    text = _THOUSAND_SPACE_RE.sub("", text)
    text = text.replace(",", "")
    text = _PCT_RE.sub("", text)
    text = _SHARE_UNIT_RE.sub("", text)
    text = text.replace(" ", "")
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def normalize_qty(raw: Any) -> Tuple[Optional[float], bool]:
    """Parse quantity; returns (qty, qty_is_pct)."""
    if raw is None:
        return None, False
    text = str(raw).strip()
    is_pct = "%" in text
    val = normalize_number(text)
    return val, is_pct


def normalize_time_token(raw: Any) -> str:
    """Strip leading apostrophes from Excel-exported time cells."""
    return _LEADING_QUOTE_RE.sub("", str(raw or "").strip())


def excel_serial_to_date(raw: Any) -> Optional[str]:
    """Convert Excel serial (epoch 1899-12-30) or ISO-like string to YYYY-MM-DD."""
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    # Already ISO-ish
    for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%Y.%m.%d"):
        try:
            return datetime.strptime(text[:10], fmt).strftime("%Y-%m-%d")
        except ValueError:
            pass
    num = normalize_number(text)
    if num is None:
        return None
    try:
        dt = _EXCEL_EPOCH + timedelta(days=int(num))
        return dt.strftime("%Y-%m-%d")
    except (OverflowError, ValueError):
        return None


_EXEC_PERIOD_RE = re.compile(
    r"(\d{4}[-/.]\d{1,2}[-/.]\d{1,2})\s*[~\-–—]\s*(\d{4}[-/.]\d{1,2}[-/.]\d{1,2})"
)


def parse_execution_period_end(raw: Any) -> Optional[str]:
    """Parse Kairos ``주문실행기간`` like ``2026-12-15 ~ 2026-12-15`` → end YYYY-MM-DD.

    The end date is the open/past cutoff: a window fully before asof is stale;
    a window whose end is asof or later still counts as live for netting.
    """
    text = str(raw or "").strip()
    if not text:
        return None
    m = _EXEC_PERIOD_RE.search(text.replace(" ", ""))
    if not m:
        # Single date in the cell
        return excel_serial_to_date(text)
    end = excel_serial_to_date(m.group(2))
    if end is not None:
        return end
    return excel_serial_to_date(m.group(1))


def reservation_target_date(
    row: Mapping[str, Any],
    *,
    excel_date: bool = False,
) -> Optional[str]:
    """Resolve execution target date for 0632/9453 (never prefer 등록/접수 alone).

    Priority:
    1. ``주문실행기간`` end (Kairos KR)
    2. ``예약실행일`` / ``예약일자`` / ``최종주문일`` / ``주문일자``
    3. Last resort: ``예약등록일`` / ``접수일자`` / generic day columns
    """
    period = _col(row, "주문실행기간", "실행기간", "주문기간")
    if period:
        end = parse_execution_period_end(period)
        if end:
            return end

    date_raw = _col(row, "예약실행일", "예약일자", "최종주문일", "주문일자")
    if not date_raw:
        date_raw = _col(row, "예약등록일", "접수일자", "일자", "날짜")
    if not date_raw:
        return None
    if excel_date:
        return excel_serial_to_date(date_raw)
    return excel_serial_to_date(date_raw) or (date_raw[:10] if len(date_raw) >= 10 else None)


def load_name_symbol_map(path: PathLike) -> Dict[str, str]:
    """Load Name → Symbol map (korean_universe style). First win on duplicate names."""
    df = pd.read_csv(path, dtype=str).fillna("")
    out: Dict[str, str] = {}
    for _, row in df.iterrows():
        name = str(row.get("Name") or "").strip()
        sym = str(row.get("Symbol") or "").strip()
        if name and sym and name not in out:
            out[name] = sym
    return out


def _col(row: Mapping[str, Any], *candidates: str, default: str = "") -> str:
    for c in candidates:
        if c in row:
            return str(row[c]).strip()
    # case-insensitive fallback
    lower = {str(k).strip().lower(): k for k in row.keys()}
    for c in candidates:
        key = lower.get(c.lower())
        if key is not None:
            return str(row[key]).strip()
    return default


def _map_kr_ticker(name: str, code: str, name_map: Mapping[str, str]) -> Optional[str]:
    if name in name_map:
        return name_map[name]
    m = _KR_CODE_RE.match(code.replace(" ", ""))
    if m:
        bare = m.group(1)
        # Prefer KS when only bare code known — callers should inject full map.
        for suffix in (".KS", ".KQ"):
            cand = f"{bare}{suffix}"
            # reverse lookup in values
            if cand in set(name_map.values()):
                return cand
        return f"{bare}.KS"
    return None


def is_auto_foreign_rp_row(name: str, code: str, row_type: str) -> bool:
    """True for Mirae overnight USD auto-buy RP (not holdings, not manual 외화RP).

    Match among ``row_type == "rp"`` only: name contains ``자동매수형``, or
    code starts with ``USDRP``. Ordinary 외화RP / bonds / USD cash / 2563 stay out.
    """
    if row_type != "rp":
        return False
    name_s = str(name or "")
    code_s = str(code or "").strip().upper()
    return ("자동매수형" in name_s) or code_s.startswith("USDRP")


def auto_rp_cash_krw_from_ignored(ignored: Sequence[Mapping[str, Any]]) -> float:
    """Sum KRW eval of ignored auto foreign RP rows (0 if absent or zero)."""
    total = 0.0
    for item in ignored or []:
        if not item.get("is_auto_rp"):
            continue
        total += float(item.get("eval_amount_krw") or 0.0)
    return float(total)


def _classify_row_type(product: str, name: str, code: str) -> str:
    blob = f"{product}|{name}|{code}".lower()
    prod = (product or "").strip().lower()
    if any(k in blob for k in ("채권", "bond", "rp", "외화rp", "통화", "cash", "예수금")):
        if "rp" in blob or "2563" in code:
            return "rp"
        if "채권" in blob or "bond" in blob:
            return "bond"
        if "통화" in blob or "cash" in blob or "예수금" in blob:
            return "cash_row"
    # Kairos: 소수주식 / 소수해외 are fractional lots (still classified by market)
    if "해외" in prod or prod.startswith("소수해외"):
        if _KR_CODE_RE.match(code.replace(" ", "").lstrip("A")):
            return "stock_kr"
        return "stock_us"
    if code.isalpha() or ("." not in code and code.isupper() and not code.startswith("A")):
        if _KR_CODE_RE.match(code.replace(" ", "")):
            return "stock_kr"
        # Pure ticker symbols (VOO, ACM) without leading A-digits
        if code and not _KR_CODE_RE.match(code.lstrip("A")):
            return "stock_us"
    return "stock_kr"


def parse_0621(
    path: PathLike,
    name_map: Mapping[str, str],
    *,
    ignored_tickers: Sequence[str] = ("2563",),
) -> Tuple[List[HtsHolding], List[Dict[str, Any]], Dict[str, Any]]:
    """Parse 잔고(0621). Cash/RP/bond rows are ignored (cash from 0655 + auto RP).

    Auto foreign RP (``자동매수형`` name or ``USDRP*`` code) stays in ``ignored``
    with ``is_auto_rp=True`` so ``parse_hts_bundle`` can add the KRW eval to cash
    without treating the row as a momentum holding.
    """
    df = read_hts_csv(path)
    holdings: List[HtsHolding] = []
    ignored: List[Dict[str, Any]] = []
    fractional: List[Dict[str, Any]] = []
    fx_warnings: List[Dict[str, Any]] = []
    ignored_set = {str(x).strip() for x in ignored_tickers}
    auto_rp_cash = 0.0

    for _, row in df.iterrows():
        name = _col(row, "종목명", "Name")
        # Kairos uses 종목번호; older exports use 종목코드
        code = _col(row, "종목번호", "종목코드", "종목코드 ", "Symbol", "코드")
        product = _col(row, "상품유형", "상품", "유형")
        # Kairos uses 보유량; fixtures use 보유수량
        shares = normalize_number(_col(row, "보유량", "보유수량", "수량", "잔고수량")) or 0.0
        avg = normalize_number(_col(row, "평균단가", "평균가", "매입단가")) or 0.0
        last = normalize_number(_col(row, "현재가", "종가", "기준가")) or 0.0
        eval_krw = normalize_number(_col(row, "평가금액", "평가액")) or 0.0
        pnl = normalize_number(_col(row, "평가손익", "손익")) or 0.0
        ret = normalize_number(_col(row, "수익률", "수익율")) or 0.0
        currency = _col(row, "통화", "Currency") or "KRW"
        row_type = _classify_row_type(product, name, code)

        bare = code.lstrip("A").strip()
        if bare in ignored_set or code in ignored_set or row_type in {"bond", "rp", "cash_row"}:
            auto_rp = is_auto_foreign_rp_row(name, code, row_type)
            ignored.append(
                {
                    "name": name,
                    "code": code,
                    "reason": row_type if row_type != "stock_kr" else "ignored_ticker",
                    "eval_amount_krw": eval_krw,
                    "is_auto_rp": bool(auto_rp),
                }
            )
            if auto_rp:
                auto_rp_cash += float(eval_krw or 0.0)
            continue

        # Explicit fractional product labels (Kairos 소수*) always warn-skip
        prod_compact = product.replace(" ", "")
        labeled_fractional = prod_compact.startswith("소수")
        is_fractional = (
            labeled_fractional
            or abs(shares - round(shares)) > 1e-9
            or shares < 1
        )
        # Allow integer shares == 0? skip empty
        if shares <= 0:
            ignored.append({"name": name, "code": code, "reason": "zero_shares"})
            continue

        if is_fractional and (labeled_fractional or shares != int(shares) or shares < 1):
            fractional.append({"name": name, "code": code, "shares": shares})
            continue

        market = "KR"
        ticker: Optional[str] = None
        if row_type == "stock_us" or (currency.upper() == "USD" and not _KR_CODE_RE.match(code.lstrip("A"))):
            market = "US"
            ticker = code.upper() if code.isalpha() or code.replace(".", "").isalnum() else name.upper()
            if not ticker.isalpha() and "." not in ticker:
                # e.g. VOO already
                ticker = code.upper()
        else:
            ticker = _map_kr_ticker(name, code, name_map)
            market = "KR"

        if not ticker:
            ignored.append({"name": name, "code": code, "reason": "unmapped"})
            continue

        cost = shares * avg
        implied_fx = None
        if market == "US":
            # eval ≈ shares * last * fx. Never store the USD notional as KRW.
            denom = shares * last
            if avg > 0 and eval_krw > 0 and last > 0 and denom > 0:
                implied_fx = eval_krw / denom
            if implied_fx is None or not (implied_fx > 0):
                fx_warnings.append(
                    {
                        "ticker": ticker,
                        "reason": "missing_or_nonpositive_fx",
                        "avg_price_usd": float(avg),
                        "eval_amount_krw": float(eval_krw),
                    }
                )
                implied_fx = None
                cost = float(eval_krw) if eval_krw > 0 else 0.0
            else:
                cost = shares * avg * float(implied_fx)

        holdings.append(
            HtsHolding(
                ticker=ticker,
                name=name,
                market=market,
                shares=float(int(round(shares))) if abs(shares - round(shares)) < 1e-9 else float(shares),
                avg_price=float(avg),
                last_price=float(last),
                cost_basis_krw=float(cost if market == "KR" else cost),
                eval_amount_krw=float(eval_krw),
                pnl_krw=float(pnl),
                return_pct=float(ret),
                row_type=row_type,
                implied_fx=float(implied_fx) if implied_fx is not None else None,
                is_momentum=True,
            )
        )

    warnings: Dict[str, Any] = {}
    if fractional:
        warnings["fractional_holdings"] = fractional
    if fx_warnings:
        warnings["us_missing_fx"] = fx_warnings
    warnings["auto_rp_cash_krw"] = float(auto_rp_cash)
    return holdings, ignored, warnings


def _cell_text(raw: Any) -> str:
    return str(raw or "").strip()


def _is_d2_label(text: str) -> bool:
    """True for D+2 / D＋2 style settlement labels (not D+1/D+0)."""
    t = text.replace(" ", "").replace("＋", "+").upper()
    if "D+2" not in t:
        return False
    # Reject pure D+1 / D+0 when the token is only that label
    if t in {"D+1", "D+0", "D+1일", "D+0일"}:
        return False
    return True


def _cash_like_column(name: str) -> bool:
    n = str(name or "").replace(" ", "")
    return "추정현금성자산" in n or ("추정현금" in n and "성자산" in n)


def parse_0655(path: PathLike) -> float:
    """Return available_cash_krw from D+2 추정현금성자산.

    Supports:
    - Long fixture style: item cell ``추정현금성자산(D+2)`` + amount column
    - Kairos wide export: row label ``D+2`` + column ``추정현금성자산``
    - Wide column named with both D+2 and 추정현금*
    """
    df = read_hts_csv(path)

    # 1) Long / mixed rows: item text embeds both D+2 and 추정현금*
    for _, row in df.iterrows():
        item = _col(row, "항목", "구분", "항목명", "Item")
        item_compact = item.replace(" ", "").replace("＋", "+")
        if "D+2" in item_compact and "추정현금" in item_compact:
            val = normalize_number(_col(row, "금액", "잔액", "Amount", "추정현금성자산"))
            if val is not None:
                return float(val)
        if item_compact in {"추정현금성자산(D+2)", "추정현금성자산D+2"}:
            val = normalize_number(_col(row, "금액", "잔액", "Amount"))
            if val is not None:
                return float(val)

    # 2) Kairos wide: first/label col is D+2, value under 추정현금성자산
    cash_cols = [c for c in df.columns if _cash_like_column(str(c))]
    if cash_cols:
        cash_col = cash_cols[0]
        for _, row in df.iterrows():
            # Any cell in the row may carry the D+2 label (usually first col)
            labels = [_cell_text(v) for v in row.values]
            if any(_is_d2_label(lab) and "추정현금" not in lab.replace(" ", "") for lab in labels):
                val = normalize_number(row.get(cash_col, ""))
                if val is not None:
                    return float(val)
            # Also accept label-only match on known label columns
            label = _col(row, "Unnamed: 0", "구분", "항목", "일자", "결제일")
            if _is_d2_label(label) and "추정현금" not in label.replace(" ", ""):
                val = normalize_number(row.get(cash_col, ""))
                if val is not None:
                    return float(val)

    # 3) Wide format: a single column name embeds D+2 + 추정현금*
    for col in df.columns:
        c = str(col).replace(" ", "").replace("＋", "+")
        if "D+2" in c and "추정현금" in c:
            vals = [normalize_number(v) for v in df[col].tolist()]
            for v in vals:
                if v is not None:
                    return float(v)

    raise ValueError("0655: D+2 추정현금성자산 not found")


def parse_auto_orders(
    path: PathLike,
    *,
    market: str,
    name_map: Mapping[str, str],
) -> List[AutoWatchOrder]:
    """Parse 8570 (KR) or 9380 (US) auto-watch orders; keep 감시중+매도 only."""
    df = read_hts_csv(path)
    out: List[AutoWatchOrder] = []
    for _, row in df.iterrows():
        # Kairos 8570/9380 exports use 처리상태; fixtures use 상태.
        status = _col(row, "처리상태", "상태", "Status")
        side = _col(row, "매매구분", "구분", "Side")
        if status != "감시중" or side != "매도":
            continue
        name = _col(row, "종목명", "Name")
        code = _col(row, "종목코드", "코드", "Symbol")
        qty_raw = _col(row, "주문수량", "수량")
        qty, qty_is_pct = normalize_qty(qty_raw)
        trigger = normalize_number(_col(row, "이하조건", "조건가격", "감시가격", "가격"))
        reg_no = _col(row, "등록번호", "주문번호", "번호")
        order_type = _col(row, "주문유형", "PriceType")
        above_condition = _col(row, "이상조건")
        trailing_stop = _col(row, "트레일링스탑")
        if market == "KR":
            ticker = _map_kr_ticker(name, code, name_map) or code
            mkt = "KR"
        else:
            ticker = code.upper() if code else name.upper()
            mkt = "US"
        out.append(
            AutoWatchOrder(
                ticker=ticker,
                name=name,
                market=mkt,
                side="SELL",
                status=status,
                qty=qty,
                qty_is_pct=qty_is_pct,
                trigger_price=trigger,
                reg_no=reg_no,
                raw={str(k): str(v) for k, v in row.items()},
                order_type=order_type,
                above_condition=above_condition,
                trailing_stop=trailing_stop,
            )
        )
    return out


def parse_reservations(
    path: PathLike,
    *,
    market: str,
    name_map: Mapping[str, str],
    excel_date: bool = False,
) -> List[ReservationOrder]:
    """Parse 0632 (KR) / 9453 (US) reservations; drop 처리구분==오류."""
    df = read_hts_csv(path)
    out: List[ReservationOrder] = []
    for _, row in df.iterrows():
        proc = _col(row, "처리구분", "상태", "Status")
        is_error = proc == "오류"
        name = _col(row, "종목명", "Name")
        # Kairos US 9453 uses 종목번호 for ticker; KR/fixtures use 종목코드.
        code = _col(row, "종목번호", "종목코드", "코드", "Symbol")
        side_raw = _col(row, "매매구분", "구분")
        # Prefer 매매구분; bare 구분 on Kairos 9453 is often "현금" (not side).
        if "매도" not in side_raw and "매수" not in side_raw:
            side_raw = _col(row, "매매구분")
        side = "SELL" if "매도" in side_raw else ("BUY" if "매수" in side_raw else "")
        # Kairos 0632/9453: 예약수량 / 총체결수량 (fixtures may use 주문수량)
        qty = normalize_number(_col(row, "예약수량", "주문수량", "수량")) or 0.0
        filled = normalize_number(_col(row, "총체결수량", "체결수량", "체결")) or 0.0
        rid = _col(row, "예약번호", "주문번호", "번호")
        # Execution window / order date — not 예약등록일/접수일자 alone (KR+US).
        target_date = reservation_target_date(row, excel_date=excel_date)
        # optional time normalize (side effect free)
        _ = normalize_time_token(_col(row, "예약시각", "예약시간", "시각", "시간"))
        # Kairos 0632 uses 가격유형; 9453 uses 가격조건. Fixtures may omit both.
        price_type = _col(row, "가격유형", "가격조건", "주문유형", "PriceType")
        if market == "KR":
            ticker = _map_kr_ticker(name, code, name_map) or code
            mkt = "KR"
        else:
            ticker = (code or "").strip().upper() or (name or "").strip().upper()
            mkt = "US"
        if is_error:
            continue
        if not ticker or not side:
            continue
        out.append(
            ReservationOrder(
                ticker=ticker,
                name=name,
                market=mkt,
                side=side,
                qty=float(qty),
                filled_qty=float(filled),
                status=proc,
                reservation_id=rid,
                target_date=target_date,
                is_error=False,
                raw={str(k): str(v) for k, v in row.items()},
                price_type=price_type,
            )
        )
    return out


@dataclass
class HtsPaths:
    balance_0621: Optional[PathLike] = None
    cash_0655: Optional[PathLike] = None
    auto_kr_8570: Optional[PathLike] = None
    auto_us_9380: Optional[PathLike] = None
    reserve_kr_0632: Optional[PathLike] = None
    reserve_us_9453: Optional[PathLike] = None


def parse_hts_bundle(
    paths: HtsPaths,
    name_map: Mapping[str, str],
    *,
    ignored_tickers: Sequence[str] = ("2563",),
) -> HtsParseResult:
    """Assemble full HtsParseResult from available CSV paths.

    Records ``loaded_reservation_markets`` as ``KR`` / ``US`` when the matching
    0632 / 9453 path is present, even if that file has zero reservation rows.
    """
    holdings: List[HtsHolding] = []
    ignored: List[Dict[str, Any]] = []
    warnings: Dict[str, Any] = {}
    auto_orders: List[AutoWatchOrder] = []
    reservations: List[ReservationOrder] = []
    cash = 0.0

    if paths.balance_0621 is not None:
        holdings, ignored, warnings = parse_0621(
            paths.balance_0621, name_map, ignored_tickers=ignored_tickers
        )
    if paths.cash_0655 is not None:
        cash = parse_0655(paths.cash_0655)
    if paths.auto_kr_8570 is not None:
        auto_orders.extend(parse_auto_orders(paths.auto_kr_8570, market="KR", name_map=name_map))
    if paths.auto_us_9380 is not None:
        auto_orders.extend(parse_auto_orders(paths.auto_us_9380, market="US", name_map=name_map))
    if paths.reserve_kr_0632 is not None:
        reservations.extend(
            parse_reservations(paths.reserve_kr_0632, market="KR", name_map=name_map)
        )
    if paths.reserve_us_9453 is not None:
        reservations.extend(
            parse_reservations(
                paths.reserve_us_9453, market="US", name_map=name_map, excel_date=True
            )
        )
    loaded_reservation_markets: List[str] = []
    if paths.reserve_kr_0632 is not None:
        loaded_reservation_markets.append("KR")
    if paths.reserve_us_9453 is not None:
        loaded_reservation_markets.append("US")

    auto_rp_cash = auto_rp_cash_krw_from_ignored(ignored)
    if auto_rp_cash == 0.0:
        auto_rp_cash = float(warnings.get("auto_rp_cash_krw") or 0.0)
    available = float(cash) + float(auto_rp_cash)
    momentum_eval = sum(h.eval_amount_krw for h in holdings if h.is_momentum)
    equity = momentum_eval + available
    return HtsParseResult(
        holdings=holdings,
        available_cash_krw=float(available),
        equity_krw=float(equity),
        momentum_eval_krw=float(momentum_eval),
        auto_rp_cash_krw=float(auto_rp_cash),
        auto_orders=auto_orders,
        reservations=reservations,
        ignored_holdings=ignored,
        warnings=warnings,
        loaded_reservation_markets=loaded_reservation_markets,
    )
