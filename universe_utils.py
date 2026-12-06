# -*- coding: utf-8 -*-
"""
KRW Momentum Radar - 유니버스 관리 유틸리티
Finviz를 사용한 유니버스 스크리닝 및 파일 관리 기능
"""

import os
import re
import math
import time
import glob
import pandas as pd
from datetime import datetime
import pytz
from typing import Tuple, Optional, Any

from core.krx_universe import TRACKING_LABEL_COL as KRX_TRACKING_LABEL_COL
from core.universe_policy import filter_leveraged_or_inverse

import requests
from bs4 import BeautifulSoup

KST = pytz.timezone("Asia/Seoul")

# 모드 상수 정의
MODE_FREE = "FREE"
MODE_IRP = "IRP"

# ---------------------------------------------------------------------------
# US Finviz performance prefilter vs local post-filter
# ---------------------------------------------------------------------------
# Prefilter only shrinks the batch early. On the same Perf axes it MUST never
# be stricter than the local post-filter (enforced by
# ``tests/contract/test_prefilter_not_stricter_than_local.py``).
#
# Strictness model: exclusive floor ``f`` means "pass if return > f".
# Higher floor ⇒ stricter. Finviz label → floor via ``finviz_perf_exclusive_floor``.

LOCAL_PERF_QUARTER_GT = 0.0  # pass if Perf Quarter > this
LOCAL_PERF_HALF_GT = 0.0     # pass if Perf Half > this

FINVIZ_PERF_QUARTER_LABEL = "Quarter Up"
FINVIZ_PERF_HALF_LABEL = "Half Up"

# Known Finviz Performance labels → exclusive floor (return must exceed this).
# "+N%" screens are treated as requiring >= N% ⇒ exclusive floor = N/100.
_FINVIZ_PERF_EXCLUSIVE_FLOOR = {
    "Quarter Up": 0.0,
    "Quarter +5%": 0.05,
    "Quarter +10%": 0.10,
    "Half Up": 0.0,
    "Half +5%": 0.05,
    "Half +10%": 0.10,
    "Half +20%": 0.20,
    "Year Up": 0.0,
    "Year +10%": 0.10,
    "Year +20%": 0.20,
}


def finviz_perf_exclusive_floor(label: str) -> float:
    """Map a Finviz Performance filter label to an exclusive return floor.

    Raises ``KeyError`` for unknown labels so new Finviz options are registered
    explicitly before use.
    """
    key = str(label).strip()
    if key not in _FINVIZ_PERF_EXCLUSIVE_FLOOR:
        raise KeyError(
            f"Unknown Finviz Performance label {label!r}; "
            f"add it to _FINVIZ_PERF_EXCLUSIVE_FLOOR with an exclusive floor"
        )
    return float(_FINVIZ_PERF_EXCLUSIVE_FLOOR[key])


def us_finviz_performance_filters() -> dict:
    """Server-side Finviz Performance filters used by ``update_universe_file``."""
    return {
        "Performance": FINVIZ_PERF_QUARTER_LABEL,
        "Performance 2": FINVIZ_PERF_HALF_LABEL,
    }


def assert_prefilter_not_stricter_than_local() -> None:
    """Raise ``AssertionError`` if Finviz Perf gates are stricter than local.

    Invariant: for each axis, ``finviz_floor <= local_floor``.
    """
    q_f = finviz_perf_exclusive_floor(FINVIZ_PERF_QUARTER_LABEL)
    h_f = finviz_perf_exclusive_floor(FINVIZ_PERF_HALF_LABEL)
    if q_f > LOCAL_PERF_QUARTER_GT:
        raise AssertionError(
            f"Finviz Quarter prefilter floor {q_f} > local {LOCAL_PERF_QUARTER_GT} "
            f"(label={FINVIZ_PERF_QUARTER_LABEL!r})"
        )
    if h_f > LOCAL_PERF_HALF_GT:
        raise AssertionError(
            f"Finviz Half prefilter floor {h_f} > local {LOCAL_PERF_HALF_GT} "
            f"(label={FINVIZ_PERF_HALF_LABEL!r})"
        )


def normalize_finviz_tickers(tickers) -> list:
    """
    Repair Finviz Overview ticker strings when the first character is duplicated.

    As of 2026-07 (finvizfinance 1.2.x / Finviz HTML), Overview often returns
    Agilent as ``AA`` (should be ``A``), Apple as ``AAAPL`` (should be ``AAPL``),
    OKTA as ``OOKTA``, MSFT as ``MMSFT``. Detect via known anchors, then strip
    one duplicated leading character from each ticker.
    """
    cleaned = [str(t).strip() for t in list(tickers) if str(t).strip()]
    if not cleaned:
        return cleaned

    ticker_set = set(cleaned)
    # Strong signal: Apple appears as AAAPL while AAPL is absent
    apple_corrupted = ('AAAPL' in ticker_set) and ('AAPL' not in ticker_set)
    # Broad corruption: doubled-prefix aliases for mega-caps without the real tickers
    mega_aliases = {'AAAPL', 'MMSFT', 'TTSLA', 'NNVDA', 'AAMZN', 'GGOOG', 'MMETA', 'OOKTA'}
    mega_real = {'AAPL', 'MSFT', 'TSLA', 'NVDA', 'AMZN', 'GOOG', 'META', 'OKTA'}
    mega_corrupted = bool(ticker_set & mega_aliases) and not bool(ticker_set & mega_real)

    if not (apple_corrupted or mega_corrupted):
        return cleaned

    fixed = []
    for t in cleaned:
        if len(t) >= 2 and t[0].isalpha() and t[0] == t[1]:
            fixed.append(t[1:])
        else:
            fixed.append(t)
    return fixed


FINVIZ_SCREENER_URL = "https://finviz.com/screener.ashx"
FINVIZ_PAGE_SIZE = 20
FINVIZ_CONNECT_TIMEOUT = 10
FINVIZ_READ_TIMEOUT = 45
FINVIZ_PAGE_MAX_RETRIES = 5
FINVIZ_PAGE_INITIAL_BACKOFF = 2.0
FINVIZ_HTTP_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    ),
}


_FINVIZ_TOTAL_RE = re.compile(r"/\s*([0-9,]+)\s+Total", flags=re.I)
_FINVIZ_OF_RE = re.compile(r"of\s+([0-9,]+)", flags=re.I)

# Current grid labels that differ from the legacy ``screener_table`` header text.
# Local filters and ``number_covert`` key off the legacy names (``Change``, ``Price``).
_FV_HEADER_ALIASES = {
    "Change %": "Change",
}


def _parse_total_count_text(text: str) -> Optional[int]:
    """Extract an integer total from ``#1 / 1,090 Total`` or ``of 1,090`` text."""
    match = _FINVIZ_TOTAL_RE.search(text) or _FINVIZ_OF_RE.search(text)
    if not match:
        return None
    return int(match.group(1).replace(",", ""))


def parse_finviz_total_count(soup: BeautifulSoup) -> Optional[int]:
    """Parse the screener result total from current or legacy Finviz HTML.

    Current pages put ``#1 / N Total`` on ``.fv-table_toolbar-count``. The
    legacy ``.count-text`` node now holds filter codes (``Filters: sh_price:o10``)
    and is only used when it still contains a total phrase.
    """
    for class_name in ("fv-table_toolbar-count", "count-text"):
        for el in soup.find_all(class_=class_name):
            parsed = _parse_total_count_text(el.get_text(" ", strip=True))
            if parsed is not None:
                return parsed
    return None


def finviz_reported_page_count(soup: BeautifulSoup) -> int:
    """Return Finviz ``pageSelect`` option count (may over-report vs total rows)."""
    try:
        return len(soup.find(id="pageSelect").find_all("option"))
    except Exception:
        return 0


def _fv_grid_headers(soup: BeautifulSoup) -> list:
    """Column names for the current ``fv-table`` grid, in DOM order.

    Uses the long label (``Market Cap``) and ignores the short label
    (``Mkt Cap``) so names stay aligned with the legacy Overview table.
    """
    headers = []
    for cell in soup.select(".fv-table_header-cell"):
        label = cell.select_one(".fv-table_header-label")
        if label is not None:
            name = label.get_text(" ", strip=True)
        else:
            name = (cell.get("data-column-id") or "").strip()
        headers.append(_FV_HEADER_ALIASES.get(name, name))
    return headers


def _fv_cell_value(cell: Any, header: str) -> Any:
    """One grid cell, with ticker and numeric columns matching the legacy parser.

    The ticker link renders a logo initial plus the symbol (``A`` + ``A``), so
    the visible text is ``A A``. ``data-ticker`` is the symbol the screener
    actually filtered on.
    """
    from finvizfinance.constants import NUMBER_COL
    from finvizfinance.util import number_covert

    col_id = (cell.get("data-column-id") or "").strip().lower()
    if col_id == "ticker" or header == "Ticker":
        ticker = (cell.get("data-ticker") or "").strip()
        if ticker:
            return ticker
        spans = cell.find_all("span")
        if spans:
            return spans[-1].get_text(" ", strip=True)
    text = cell.get_text(" ", strip=True)
    if header in NUMBER_COL:
        try:
            return number_covert(text)
        except (TypeError, ValueError):
            return text
    return text


def parse_finviz_grid_page(df: Optional[pd.DataFrame], soup: BeautifulSoup, limit: int = -1) -> pd.DataFrame:
    """Parse one current Finviz ``fv-table`` page and append it to ``df``.

    Args:
        df: Rows already collected. ``None`` or empty starts a new frame.
        soup: One screener page.
        limit: Max rows to take from this page. ``-1`` keeps every row.

    Returns:
        Combined DataFrame. Column names match the legacy Overview headers
        that ``update_universe_file`` filters on (``Ticker``, ``Price``, …).
    """
    headers = list(df.columns) if df is not None and len(df.columns) else _fv_grid_headers(soup)
    rows = soup.select(".fv-table_row")
    if limit != -1:
        rows = rows[:limit]
    frame = []
    for row in rows:
        cells = row.select(".fv-table_cell")
        info = {}
        for i, header in enumerate(headers):
            if not header:
                continue
            info[header] = _fv_cell_value(cells[i], header) if i < len(cells) else None
        if info:
            frame.append(info)
    page_df = pd.DataFrame(frame, columns=[h for h in headers if h])
    if df is None or df.empty:
        return page_df
    return pd.concat([df, page_df], ignore_index=True)


def _parse_screener_page(overview: Any, df: Optional[pd.DataFrame], soup: BeautifulSoup, limit: int) -> pd.DataFrame:
    """Dispatch one page to the grid parser or the legacy ``screener_table`` parser."""
    if soup.select(".fv-table_row"):
        return parse_finviz_grid_page(df, soup, limit=limit)
    return overview._parse_table(df, soup, limit=limit)


def finviz_effective_page_count(soup: BeautifulSoup, page_size: int = FINVIZ_PAGE_SIZE) -> int:
    """Cap pageSelect by ceil(total/page_size) when Finviz exposes a total count.

    The current screener has no ``#pageSelect``. A toolbar total alone is enough:
    page count is ``ceil(total / page_size)``.
    """
    reported = finviz_reported_page_count(soup)
    total = parse_finviz_total_count(soup)
    if total is not None:
        needed = max(1, math.ceil(total / page_size))
        if reported:
            return min(reported, needed)
        return needed
    return reported


def fetch_finviz_screener_page(
    params: dict,
    *,
    max_retries: int = FINVIZ_PAGE_MAX_RETRIES,
    initial_backoff: float = FINVIZ_PAGE_INITIAL_BACKOFF,
) -> BeautifulSoup:
    """Fetch one Finviz screener page with connect/read timeouts and retries."""
    delay = max(float(initial_backoff), 0.0)
    last_err: Optional[BaseException] = None
    for attempt in range(1, max_retries + 1):
        try:
            response = requests.get(
                FINVIZ_SCREENER_URL,
                params=params,
                headers=FINVIZ_HTTP_HEADERS,
                timeout=(FINVIZ_CONNECT_TIMEOUT, FINVIZ_READ_TIMEOUT),
            )
            response.raise_for_status()
            return BeautifulSoup(response.text, "lxml")
        except (requests.Timeout, requests.ConnectionError, requests.HTTPError) as err:
            last_err = err
            if attempt >= max_retries:
                break
            print(
                f"[Universe] Finviz page fetch retry {attempt}/{max_retries} "
                f"(r={params.get('r', 1)}): {err}"
            )
            time.sleep(delay)
            delay = min(delay * 2, 60.0)
    raise RuntimeError(f"Finviz page fetch failed after {max_retries} retries: {last_err}")


def finviz_screener_view_resilient(
    overview: Any,
    order: str = "Ticker",
    ascend: bool = True,
    verbose: int = 1,
    sleep_sec: float = 1.25,
    allow_partial: bool = True,
) -> pd.DataFrame:
    """Paginated Finviz screener with per-page timeout, retry, and partial fallback.

    finvizfinance's ``screener_view`` uses a single timeout and no per-page retry.
    After dozens of sequential requests Finviz may stall on the final page; this
    wrapper retries that page and can return partial results instead of hanging.
    """
    from finvizfinance.constants import order_dict
    from finvizfinance.util import progress_bar

    if order not in order_dict:
        order_keys = list(order_dict.keys())
        raise ValueError(f"Invalid order {order!r}. Possible order: {order_keys}")

    overview.request_params["o"] = ("" if ascend else "-") + order_dict[order]
    params = dict(overview.request_params)

    soup = fetch_finviz_screener_page(params)
    page_count = finviz_effective_page_count(soup, page_size=overview.size)
    if page_count <= 0:
        overview.reset()
        return pd.DataFrame()

    df = _parse_screener_page(overview, None, soup, limit=100_000)
    if page_count <= 1 or len(df) < overview.size:
        overview.reset()
        return df

    for page_idx in range(1, page_count):
        if sleep_sec > 0:
            time.sleep(sleep_sec)
        if verbose == 1:
            progress_bar(page_idx, page_count)

        params["r"] = page_idx * overview.size + 1
        try:
            soup = fetch_finviz_screener_page(params)
        except RuntimeError as err:
            if allow_partial and not df.empty:
                print(
                    f"[Universe] Finviz page {page_idx + 1}/{page_count} failed; "
                    f"using partial results ({len(df)} rows). Cause: {err}"
                )
                overview.reset()
                return df
            raise

        prev_len = len(df)
        df = _parse_screener_page(overview, df, soup, limit=100_000)
        added = len(df) - prev_len
        if added <= 0:
            if verbose:
                print(f"\n[Universe] Finviz early stop at page {page_idx + 1}: empty page")
            break
        if added < overview.size:
            break

    overview.reset()
    return df


# ---------------------------------------------------------------------------
# Leveraged / inverse exclusion policy (v5.2.0)
# ---------------------------------------------------------------------------
# Pure judgement lives in ``core.universe_policy``. The helpers below only read the optional ``policy_data/`` snapshots (missing
# files fail open: name / code-range / curated rules still apply).

POLICY_DATA_DIR = "policy_data"
KRX_TRACKING_SNAPSHOT_PATH = os.path.join(POLICY_DATA_DIR, "krx_etf_tracking_multiple.csv")
US_LEVERAGED_INVERSE_SNAPSHOT_PATH = os.path.join(POLICY_DATA_DIR, "us_leveraged_inverse_etfs.csv")


def load_krx_tracking_labels(path: str = KRX_TRACKING_SNAPSHOT_PATH) -> dict:
    """Load ``{Symbol: TrackingLabel}`` from the KRX snapshot ({} if missing/unreadable)."""
    try:
        if not os.path.exists(path):
            return {}
        snap = pd.read_csv(path, dtype=str)
        if "Symbol" not in snap.columns or KRX_TRACKING_LABEL_COL not in snap.columns:
            return {}
        return dict(zip(snap["Symbol"].astype(str), snap[KRX_TRACKING_LABEL_COL].astype(str)))
    except Exception:
        return {}


def load_us_leveraged_inverse_denylist(path: str = US_LEVERAGED_INVERSE_SNAPSHOT_PATH) -> frozenset:
    """Load the Morningstar-category snapshot of US L&I tickers (empty set if missing)."""
    try:
        if not os.path.exists(path):
            return frozenset()
        snap = pd.read_csv(path, dtype=str)
        if "Symbol" not in snap.columns:
            return frozenset()
        return frozenset(s.strip().upper() for s in snap["Symbol"].dropna().astype(str) if s.strip())
    except Exception:
        return frozenset()


def _exclude_leveraged_inverse(df, *, symbol_col, name_col=None, fund_col=None):
    """Apply the L&I policy to a universe frame; returns ``(kept_df, excluded_symbols)``."""
    return filter_leveraged_or_inverse(
        df,
        symbol_col=symbol_col,
        name_col=name_col,
        fund_col=fund_col,
        tracking_labels=load_krx_tracking_labels(),
        denylist=load_us_leveraged_inverse_denylist(),
    )


def check_universe_file_freshness(mode: str = MODE_FREE):
    """
    유니버스 파일의 실제 업데이트 시간을 확인합니다.
    파일 타임스탬프 대신 별도 저장된 업데이트 시간을 사용합니다.
    
    Args:
        mode (str): 계좌 모드 ("FREE" 또는 "IRP", 기본값: "FREE")
        - FREE: screened_universe.csv (Finviz 스크리닝 결과)
        - IRP: korean_etf_univers.csv (수동 관리, 신선도 체크 불필요)
    
    Returns:
        tuple: (is_fresh, last_updated_time, hours_since_update)
    """
    try:
        # IRP 모드는 수동 관리 파일이므로 신선도 체크 불필요
        if mode == MODE_IRP:
            return True, None, None
        
        if not os.path.exists('screened_universe.csv'):
            return False, None, None
        
        # 실제 업데이트 시간이 저장된 파일 확인
        timestamp_file = 'universe_last_updated.txt'
        if os.path.exists(timestamp_file):
            with open(timestamp_file, 'r', encoding='utf-8') as f:
                timestamp_str = f.read().strip()
                last_updated = datetime.fromisoformat(timestamp_str)
        else:
            # 타임스탬프 파일이 없으면 파일 생성 시간으로 fallback
            file_mtime = os.path.getmtime('screened_universe.csv')
            last_updated = datetime.fromtimestamp(file_mtime, KST)
        
        hours_since_update = (datetime.now(KST) - last_updated).total_seconds() / 3600
        
        # 6시간 이내면 fresh로 간주
        is_fresh = hours_since_update < 6
        
        return is_fresh, last_updated, hours_since_update
        
    except Exception as e:
        # 유니버스 파일 신선도 확인 중 오류는 조용히 처리
        return False, None, None

def update_universe_file(progress_callback=None, status_callback=None):
    """
    Finviz를 사용하여 유니버스 파일을 업데이트합니다.
    추세 품질 중심의 필터링을 통해 안정적이고 지속적인 모멘텀을 가진 종목들을 선별합니다.
    진행 상황을 콜백 함수를 통해 실시간으로 전달합니다.
    
    필터링 조건:
    - 유동성: 가격 $10 이상, 평균 거래량 300K 이상
    - 추세 지속성: 분기(Quarter) Up(>0%), 반기(Half) Up(>0%)
    - 추세 안정성: 50일/200일 이동평균 위에 위치
    
    Args:
        progress_callback: 진행률 콜백 함수 (progress, message)
        status_callback: 상태 메시지 콜백 함수 (message)
    
    Returns:
        tuple: (success, message, symbol_count)
    """
    try:
        from finvizfinance.screener import Overview
        
        # 1단계: Finviz 스크리너 실행
        if progress_callback:
            progress_callback(0.0, "🔍 Finviz 스크리너 실행 중...")
        
        # 스크리닝 필터 조건 설정 (추세 품질 중심)
        filters = {
            # 1. 유동성 필터 (기준 강화)
            'Price': 'Over $10',           # 가격 $10 이상 (기존 $5에서 강화)
            'Average Volume': 'Over 300K', # 평균 거래량 300,000주 이상 (기존 200K에서 강화)

            # 2. 추세 지속성 필터 (SSOT: us_finviz_performance_filters / LOCAL_PERF_*_GT)
            **us_finviz_performance_filters(),

            # 3. 추세 안정성 필터 (핵심 신규 도입)
            '50-Day Simple Moving Average': 'Price above SMA50',  # 중기 상승 추세 확인
            '200-Day Simple Moving Average': 'Price above SMA200' # 장기 상승 추세 확인
        }
        
        if progress_callback:
            progress_callback(0.05, "📊 스크리닝 필터 적용 중...")
        
        # Finviz 스크리너 실행 (진행률 콜백 포함)
        foverview = Overview()
        # filters dict was previously unused → full ~8k dump then weak local filters.
        # Apply server-side filters so the batch universe matches the documented criteria.
        foverview.set_filter(filters_dict=filters)
        
        if progress_callback:
            progress_callback(0.1, "🔍 Finviz 데이터 다운로드 중...")
        
        if progress_callback:
            progress_callback(0.12, "📡 Finviz 서버에 연결 중...")
        
        if progress_callback:
            progress_callback(0.15, "📊 Finviz 스크리닝 결과 수집 중... (콘솔에서 실제 진행률 확인 가능)")
        
        # Finviz API 호출 (블로킹 작업)
        # 실제 진행률은 콘솔에 [Info] loading page [####------] 형태로 표시됩니다.
        df = finviz_screener_view_resilient(foverview, verbose=1, sleep_sec=1.25)

        # data-ticker is already the symbol. This only repairs a legacy doubled
        # prefix (AAAPL) if a page still returns that text.
        if not df.empty and 'Ticker' in df.columns:
            raw_tickers = df['Ticker'].astype(str).tolist()
            fixed_tickers = normalize_finviz_tickers(raw_tickers)
            if fixed_tickers != raw_tickers:
                df = df.copy()
                df['Ticker'] = fixed_tickers
                if status_callback:
                    status_callback("🔧 Finviz 티커 첫 글자 중복 보정 적용")
                print("[Universe] Applied Finviz ticker first-character dedupe normalization")
        
        if progress_callback:
            progress_callback(0.2, f"📥 전체 데이터 다운로드 완료: {len(df)}개 종목")
        
        # 2단계: 추세 품질 중심 필터링 적용
        if progress_callback:
            progress_callback(0.25, "🔍 추세 품질 중심 필터링 적용 중...")
        
        # 1. 유동성 필터 (기준 강화)
        if 'Price' in df.columns:
            df['Price_clean'] = df['Price'].astype(str).str.replace('$', '').str.replace(',', '').astype(float)
            df = df[df['Price_clean'] >= 10.0]  # $5 → $10으로 강화
            if progress_callback:
                progress_callback(0.35, f"💰 가격 $10 이상 필터링: {len(df)}개 종목")
        
        if 'Avg Volume' in df.columns:
            df['Volume_clean'] = df['Avg Volume'].str.replace(',', '').astype(float)
            df = df[df['Volume_clean'] >= 300000]  # 200K → 300K로 강화
            if progress_callback:
                progress_callback(0.45, f"📈 거래량 300K 이상 필터링: {len(df)}개 종목")
        
        # 2. 추세 지속성 필터 (서버와 동일 SSOT: LOCAL_PERF_*_GT 초과)
        if 'Perf Quarter' in df.columns:
            df['Perf_Quarter_clean'] = df['Perf Quarter'].str.replace('%', '').astype(float)
            df = df[df['Perf_Quarter_clean'] > LOCAL_PERF_QUARTER_GT]
            if progress_callback:
                progress_callback(0.55, f"📊 분기 수익률 >{LOCAL_PERF_QUARTER_GT:.0%} 필터링: {len(df)}개 종목")
        
        if 'Perf Half' in df.columns:
            df['Perf_Half_clean'] = df['Perf Half'].str.replace('%', '').astype(float)
            df = df[df['Perf_Half_clean'] > LOCAL_PERF_HALF_GT]
            if progress_callback:
                progress_callback(0.65, f"📊 반기 수익률 >{LOCAL_PERF_HALF_GT:.0%} 필터링: {len(df)}개 종목")
        
        # 3. 추세 안정성 필터 (핵심 신규 도입)
        if 'SMA50' in df.columns:
            df['Price_vs_SMA50'] = df['Price_clean'] / df['SMA50'].astype(str).str.replace('$', '').str.replace(',', '').astype(float)
            df = df[df['Price_vs_SMA50'] >= 1.0]  # 현재가 > 50일 이동평균
            if progress_callback:
                progress_callback(0.75, f"📈 50일 이동평균 위 종목 필터링: {len(df)}개 종목")
        
        if 'SMA200' in df.columns:
            df['Price_vs_SMA200'] = df['Price_clean'] / df['SMA200'].astype(str).str.replace('$', '').str.replace(',', '').astype(float)
            df = df[df['Price_vs_SMA200'] >= 1.0]  # 현재가 > 200일 이동평균
            if progress_callback:
                progress_callback(0.85, f"📈 200일 이동평균 위 종목 필터링: {len(df)}개 종목")
        
        # 4단계: 레버리지/인버스 ETF 제외 (강화된 필터링)
        if not df.empty and 'Ticker' in df.columns:
            if progress_callback:
                progress_callback(0.9, "🚫 레버리지/인버스 ETF 제외 필터링 중...")

            # Finviz Industry == 'Exchange Traded Fund' marks funds; stock rows skip the
            # English name rules (no Procter / Progressive style false positives).
            df, excluded_tickers = _exclude_leveraged_inverse(
                df,
                symbol_col='Ticker',
                name_col='Company' if 'Company' in df.columns else None,
                fund_col='Industry' if 'Industry' in df.columns else None,
            )

            if excluded_tickers:
                if progress_callback:
                    progress_callback(0.92, f"🚫 레버리지/인버스 ETF 제외: {len(excluded_tickers)}개, 남은 종목: {len(df)}개")
        
        # 5단계: 파일 저장
        if not df.empty and 'Ticker' in df.columns:
            if progress_callback:
                progress_callback(0.95, "💾 유니버스 파일 저장 중...")
            
            tickers = df['Ticker'].tolist()
            unique_tickers = sorted(list(set(tickers)))
            
            output_df = pd.DataFrame({'Symbol': unique_tickers})
            output_df.to_csv('screened_universe.csv', index=False)
            
            # 실제 업데이트 시간 저장
            timestamp_file = 'universe_last_updated.txt'
            current_time = datetime.now(KST)
            with open(timestamp_file, 'w', encoding='utf-8') as f:
                f.write(current_time.isoformat())
            
            if progress_callback:
                progress_callback(1.0, f"✅ 유니버스 업데이트 완료: {len(unique_tickers)}개 종목")
            
            return True, f"유니버스 업데이트 완료: {len(unique_tickers)}개 종목", len(unique_tickers)
        else:
            if progress_callback:
                progress_callback(1.0, "⚠️ 스크리닝 결과가 비어있습니다.")
            return False, "스크리닝 결과가 비어있습니다.", 0
            
    except Exception as e:
        error_msg = f"유니버스 업데이트 중 오류: {str(e)}"
        if progress_callback:
            progress_callback(1.0, f"❌ {error_msg}")
        return False, error_msg, 0

def _li_suffix(excluded) -> str:
    """Message suffix describing how many leveraged/inverse rows were dropped."""
    return f", 레버리지/인버스 제외 {len(excluded)}개" if excluded else ""


def load_universe_file(mode: str = MODE_FREE):
    """
    모드별 유니버스 파일을 로드합니다.

    레버리지·인버스(롱숏 포함) ETF는 CSV에 섞여 있어도 로드 단계에서 방어적으로
    제외합니다 (v5.2.0, ``core.universe_policy``). 관심종목 수동 추가에는 적용하지 않습니다.
    
    Args:
        mode (str): 계좌 모드 ("FREE" 또는 "IRP", 기본값: "FREE")
        - FREE: screened_universe.csv (미국) + korean_universe.csv (한국)
               + hongkong_universe.csv (홍콩, HSI/HSCEI/HSTECH 합집합, 수동 관리)
        - IRP: korean_etf_univers.csv (국내상장 ETF 전 종목, 레버리지·인버스 제외)
    
    Returns:
        tuple: (success, symbols_list, message)
    """
    try:
        if mode == MODE_IRP:
            # IRP 모드: 국내상장 ETF 유니버스
            if not os.path.exists('korean_etf_univers.csv'):
                return False, [], "IRP 유니버스 파일이 없습니다."
            
            universe_df = pd.read_csv('korean_etf_univers.csv')
            universe_df, li_excluded = _exclude_leveraged_inverse(
                universe_df,
                symbol_col='Symbol',
                name_col='Name' if 'Name' in universe_df.columns else None,
            )
            symbols = universe_df['Symbol'].tolist()
            
            return (
                True,
                symbols,
                f"IRP 유니버스 로드 완료: {len(symbols)}개 종목{_li_suffix(li_excluded)}",
            )
        else:
            # FREE 모드: 미국 + 한국 + 홍콩 유니버스 병합
            usa_symbols = []
            kor_symbols = []
            hkg_symbols = []
            li_excluded = []
            
            # 미국 유니버스 로드
            if os.path.exists('screened_universe.csv'):
                usa_df = pd.read_csv('screened_universe.csv')
                usa_df, excl = _exclude_leveraged_inverse(
                    usa_df,
                    symbol_col='Symbol',
                    name_col='Name' if 'Name' in usa_df.columns else None,
                )
                li_excluded += excl
                usa_symbols = usa_df['Symbol'].tolist()
            
            # 한국 유니버스 로드
            if os.path.exists('korean_universe.csv'):
                kor_df = pd.read_csv('korean_universe.csv')
                kor_df, excl = _exclude_leveraged_inverse(
                    kor_df,
                    symbol_col='Symbol',
                    name_col='Name' if 'Name' in kor_df.columns else None,
                )
                li_excluded += excl
                kor_symbols = kor_df['Symbol'].tolist()

            # 홍콩 유니버스 로드 (FREE 모드 전용)
            if os.path.exists('hongkong_universe.csv'):
                hkg_df = pd.read_csv('hongkong_universe.csv')
                if 'Symbol' in hkg_df.columns:
                    hkg_df, excl = _exclude_leveraged_inverse(
                        hkg_df,
                        symbol_col='Symbol',
                        name_col='Name' if 'Name' in hkg_df.columns else None,
                    )
                    li_excluded += excl
                    hkg_symbols = hkg_df['Symbol'].tolist()
            
            # 유지: USA→KR→HK 순서 우선, 중복 제거는 안정적으로 수행
            all_symbols = usa_symbols + kor_symbols + hkg_symbols
            all_symbols = list(dict.fromkeys(all_symbols))
            
            if not all_symbols:
                return False, [], "유니버스 파일이 없습니다."
            
            return (
                True,
                all_symbols,
                "유니버스 로드 완료: "
                f"미국 {len(usa_symbols)}개 + 한국 {len(kor_symbols)}개 + 홍콩 {len(hkg_symbols)}개 = 총 {len(all_symbols)}개 종목"
                f"{_li_suffix(li_excluded)}",
            )
        
    except Exception as e:
        return False, [], f"유니버스 파일 로드 중 오류: {str(e)}"

def load_korean_universe():
    """
    korean_universe.csv 파일을 로드합니다.
    KOSPI 200 + KOSDAQ 150 + 국내 지수 ETF(1배, 레버리지·인버스 모두 제외) 리스트를 반환합니다.
    
    Returns:
        tuple: (success, symbols_list, message)
    """
    try:
        if not os.path.exists('korean_universe.csv'):
            return False, [], "한국 유니버스 파일이 없습니다."
        
        universe_df = pd.read_csv('korean_universe.csv')
        universe_df, li_excluded = _exclude_leveraged_inverse(
            universe_df,
            symbol_col='Symbol',
            name_col='Name' if 'Name' in universe_df.columns else None,
        )
        symbols = universe_df['Symbol'].tolist()
        
        return (
            True,
            symbols,
            f"한국 유니버스 로드 완료: {len(symbols)}개 종목{_li_suffix(li_excluded)}",
        )
        
    except Exception as e:
        return False, [], f"한국 유니버스 파일 로드 중 오류: {str(e)}"

def _parse_tradeable_series(series: pd.Series) -> pd.Series:
    """Parse CSV/bool Tradeable values; NaN and unknown → False (fail-closed)."""
    def _one(v) -> bool:
        if v is None or (isinstance(v, float) and pd.isna(v)):
            return False
        if isinstance(v, bool):
            return v
        if isinstance(v, (int, float)) and not pd.isna(v):
            return bool(v) and v != 0
        s = str(v).strip().lower()
        if s in {"true", "1", "yes", "y", "t"}:
            return True
        if s in {"false", "0", "no", "n", "f", ""}:
            return False
        return False  # unknown → fail-closed

    return series.map(_one).astype(bool)


def _apply_tradeable_filter(
    df: pd.DataFrame, *, tradeable_only: bool
) -> Tuple[pd.DataFrame, int]:
    """Filter to Tradeable==True when requested; return (filtered, n_excluded)."""
    if not tradeable_only or df.empty:
        return df, 0
    if "Tradeable" in df.columns:
        mask = _parse_tradeable_series(df["Tradeable"])
        filtered = df.loc[mask].copy()
        return filtered, int((~mask).sum())
    # Legacy CSV fallback: Filter_Status == 정상 and FMS != -999
    mask = pd.Series(True, index=df.index)
    if "Filter_Status" in df.columns:
        mask &= df["Filter_Status"].astype(str) == "정상"
    if "FMS" in df.columns:
        mask &= df["FMS"].astype(float) != -999.0
    filtered = df.loc[mask].copy()
    return filtered, int((~mask).sum())


def save_scan_results(
    scan_results_df,
    fms_threshold=2.0,
    mode: str = MODE_FREE,
    tradeable_only: bool = True,
):
    """
    FMS 스캔 결과를 모드별 파일로 저장합니다.
    FMS 임계값 이상인 종목만 저장합니다. ``tradeable_only``(기본 True)이면
    ``Tradeable == True``만 저장합니다 (신규 편입 후보용).
    
    Args:
        scan_results_df (pd.DataFrame): 스캔 결과 DataFrame
        fms_threshold (float): FMS 임계값 (기본값: 2.0)
        mode (str): 계좌 모드 ("FREE" 또는 "IRP", 기본값: "FREE")
        tradeable_only (bool): Tradeable==True만 저장 (기본값: True)
    
    Returns:
        tuple: (success, message, saved_count)
    """
    try:
        if scan_results_df.empty:
            return False, "저장할 스캔 결과가 없습니다.", 0
        
        # FMS 임계값 이상인 종목만 필터링
        filtered_results = scan_results_df[scan_results_df['FMS'] >= fms_threshold].copy()
        n_below_fms = len(scan_results_df) - len(filtered_results)
        filtered_results, n_not_tradeable = _apply_tradeable_filter(
            filtered_results, tradeable_only=tradeable_only
        )
        
        if filtered_results.empty:
            return False, f"FMS {fms_threshold} 이상인 종목이 없습니다.", 0
        
        # scan_results 디렉토리 확인 및 생성
        scan_results_dir = "scan_results"
        if not os.path.exists(scan_results_dir):
            os.makedirs(scan_results_dir, exist_ok=True)
        
        # 파일명에 타임스탬프 및 모드 포함
        timestamp = datetime.now(KST).strftime("%Y%m%d_%H%M%S")
        mode_suffix = mode.lower()
        filename = f"scan_results_{mode_suffix}_{timestamp}.csv"
        
        # scan_results 디렉토리에 저장
        filepath = os.path.join(scan_results_dir, filename)
        filtered_results.to_csv(filepath, index=True)
        
        # 최신 결과 포인터 파일도 저장
        latest_pointer = os.path.join(scan_results_dir, f"latest_scan_results_{mode_suffix}.csv")
        filtered_results.to_csv(latest_pointer, index=True)
        
        extra = ""
        if tradeable_only and n_not_tradeable:
            extra = f", Tradeable 제외 {n_not_tradeable}개"
        if n_below_fms:
            extra += f", FMS<{fms_threshold} 제외 {n_below_fms}개"
        return (
            True,
            f"스캔 결과 저장 완료: {len(filtered_results)}개 종목 "
            f"(FMS ≥ {fms_threshold}{extra})",
            len(filtered_results),
        )
        
    except Exception as e:
        return False, f"스캔 결과 저장 중 오류: {str(e)}", 0

def load_latest_scan_results(
    fms_threshold=2.0,
    mode: str = MODE_FREE,
    tradeable_only: bool = True,
):
    """
    모드별 가장 최근의 스캔 결과 파일을 로드합니다.
    
    Args:
        fms_threshold (float): FMS 임계값 (기본값: 2.0)
        mode (str): 계좌 모드 ("FREE" 또는 "IRP", 기본값: "FREE")
        tradeable_only (bool): Tradeable==True만 반환 (기본값: True).
            Tradeable 컬럼이 없으면 Filter_Status/FMS!=-999 폴백.
    
    Returns:
        tuple: (success, results_df, message)
    """
    try:
        mode_suffix = mode.lower()
        
        # scan_results 디렉토리에서 모드별 스캔 결과 파일 찾기
        scan_results_dir = "scan_results"
        if not os.path.exists(scan_results_dir):
            return False, pd.DataFrame(), f"{mode} 모드의 저장된 스캔 결과가 없습니다."
        
        # 모드별 스캔 결과 파일 찾기
        pattern_new = os.path.join(scan_results_dir, f"scan_results_{mode_suffix}_*.csv")
        
        scan_files = glob.glob(pattern_new)
        
        if not scan_files:
            return False, pd.DataFrame(), f"{mode} 모드의 저장된 스캔 결과가 없습니다."
        
        # 가장 최근 파일 선택 (타임스탬프 기준)
        if not scan_files:
            return False, pd.DataFrame(), f"{mode} 모드의 저장된 스캔 결과가 없습니다."
        
        latest_file = max(scan_files, key=os.path.getctime)
        
        # 파일 로드
        results_df = pd.read_csv(latest_file, index_col=0)
        
        # FMS 임계값 필터링
        if 'FMS' in results_df.columns:
            filtered_results = results_df[results_df['FMS'] >= fms_threshold].copy()
        else:
            filtered_results = results_df

        filtered_results, _ = _apply_tradeable_filter(
            filtered_results, tradeable_only=tradeable_only
        )
        
        # 파일 수정 시간 정보
        file_mtime = os.path.getmtime(latest_file)
        file_time = datetime.fromtimestamp(file_mtime, KST)
        
        return True, filtered_results, f"스캔 결과 로드 완료: {len(filtered_results)}개 종목 (파일: {file_time.strftime('%Y-%m-%d %H:%M:%S')})"
        
    except Exception as e:
        return False, pd.DataFrame(), f"스캔 결과 로드 중 오류: {str(e)}"

def get_scan_results_info(mode: str = MODE_FREE):
    """
    모드별 저장된 스캔 결과 파일들의 정보를 반환합니다.
    
    Args:
        mode (str): 계좌 모드 ("FREE" 또는 "IRP", 기본값: "FREE")
    
    Returns:
        list: 파일 정보 리스트
    """
    try:
        mode_suffix = mode.lower()
        scan_results_dir = "scan_results"
        
        # scan_results 디렉토리가 없으면 빈 리스트 반환
        if not os.path.exists(scan_results_dir):
            return []
        
        # 모드별 스캔 결과 파일 찾기 (scan_results 디렉토리 내)
        pattern_new = os.path.join(scan_results_dir, f"scan_results_{mode_suffix}_*.csv")
        
        scan_files = glob.glob(pattern_new)
        
        if not scan_files:
            return []
        
        file_info = []
        for file in scan_files:
            try:
                mtime = os.path.getmtime(file)
                file_time = datetime.fromtimestamp(mtime, KST)
                
                # 파일 크기 및 종목 수 확인
                df = pd.read_csv(file, index_col=0)
                symbol_count = len(df)
                
                file_info.append({
                    'filename': file,
                    'timestamp': file_time,
                    'symbol_count': symbol_count,
                    'formatted_time': file_time.strftime('%Y-%m-%d %H:%M:%S')
                })
            except Exception:
                continue
        
        # 시간순 정렬 (최신순)
        file_info.sort(key=lambda x: x['timestamp'], reverse=True)
        
        return file_info
        
    except Exception as e:
        # 스캔 결과 정보 조회 중 오류는 조용히 처리
        return []
