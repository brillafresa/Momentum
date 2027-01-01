"""Shared v6 strategy dataclasses (positions, plans, parse results, reason codes)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Tuple

BUY_PRICE_CAP_SLACK_KRW = 90_000.0
MAX_FORCE_LIQ_PER_DAY = 10


def _coerce_optional_float(value: Any) -> Optional[float]:
    """Parse an optional ledger float; missing or non-finite values stay None."""
    if value is None:
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if parsed != parsed:  # NaN
        return None
    return parsed


def _coerce_optional_int(value: Any) -> Optional[int]:
    """Parse an optional ledger int; missing or invalid values stay None."""
    if value is None or value == "":
        return None
    try:
        return int(round(float(value)))
    except (TypeError, ValueError):
        return None


def _coerce_optional_bool(value: Any) -> Optional[bool]:
    """Parse an optional ledger bool; missing values stay None."""
    if value is None:
        return None
    if isinstance(value, str) and not value.strip():
        return None
    return bool(value)


class SlotStatus(str, Enum):
    IN = "IN"
    OUT = "OUT"


class OutReason(str, Enum):
    SELL_TREND = "SELL_TREND"
    SELL_FORCE = "SELL_FORCE"


class ReasonCode(str, Enum):
    BUY_TIER1 = "BUY_TIER1"
    BUY_TIER2 = "BUY_TIER2"
    NEW_ENTRY = "NEW_ENTRY"
    READMIT = "READMIT"
    HUMAN_REJECTED = "HUMAN_REJECTED"
    BLOCK_CAP = "BLOCK_CAP"
    BLOCK_TRAILING_LOCK = "BLOCK_TRAILING_LOCK"
    BLOCK_PRICE_CAP = "BLOCK_PRICE_CAP"
    BLOCK_REGIME = "BLOCK_REGIME"
    BLOCK_UNTRADEABLE = "BLOCK_UNTRADEABLE"
    EXIT_HARD_STOP = "EXIT_HARD_STOP"
    EXIT_FMS_LT_1_5 = "EXIT_FMS_LT_1.5"
    EXIT_MISSED_TRAILING = "EXIT_MISSED_TRAILING"
    FORCE_LIQ_G1 = "FORCE_LIQ_G1"
    FORCE_LIQ_G2 = "FORCE_LIQ_G2"
    HOLD = "HOLD"
    SCHEDULED_LIQ = "SCHEDULED_LIQ"
    RP_LIQUIDATE = "RP_LIQUIDATE"


class Side(str, Enum):
    BUY = "BUY"
    SELL = "SELL"


class OrderUrgency(str, Enum):
    EMERGENCY = "EMERGENCY"
    SCHEDULED = "SCHEDULED"


class AutoOrderAction(str, Enum):
    REGISTER = "REGISTER"
    MODIFY = "MODIFY"
    DELETE = "DELETE"
    UNCHANGED = "UNCHANGED"


class VerifyStatus(str, Enum):
    EXECUTED = "EXECUTED"
    RESERVED_OK = "RESERVED_OK"
    QTY_MISMATCH = "QTY_MISMATCH"
    MISSING = "MISSING"
    AUTO_ORDER_OK = "AUTO_ORDER_OK"
    MISMATCH = "MISMATCH"
    CANCELLED_OK = "CANCELLED_OK"


@dataclass
class PositionState:
    ticker: str
    name: str = ""
    market: str = "US"  # KR | US
    slot_status: str = SlotStatus.IN.value
    out_reason: Optional[str] = None
    shares: int = 0
    avg_price: float = 0.0
    cost_basis_krw: float = 0.0
    highest_3d_median: float = 0.0
    trailing_armed: bool = False
    trailing_sold: bool = False
    missed_trailing: bool = False
    entry_date: str = ""
    liquidation_start_date: Optional[str] = None
    liquidation_start_shares: int = 0
    liquidation_start_val_krw: float = 0.0
    liquidation_days_passed: int = 0
    last_liq_asof: Optional[str] = None
    last_trail_asof: Optional[str] = None
    prev_hwm: Optional[float] = None
    trailing_disarmed: Optional[bool] = None
    entry_market_asof: Optional[str] = None
    post_entry_closes: Optional[List[Dict[str, Any]]] = None
    trail_pending_shares: Optional[int] = None
    trail_pending_hwm: Optional[float] = None
    trail_pending_prev_hwm: Optional[float] = None
    trail_pending_sold: Optional[bool] = None
    trail_pending_armed: Optional[bool] = None
    trail_pending_disarmed: Optional[bool] = None

    def __post_init__(self) -> None:
        """Resolve an unset T2 disarm flag from the legacy sold/armed pair."""
        if self.trailing_disarmed is None:
            self.trailing_disarmed = bool(self.trailing_sold and not self.trailing_armed)
        else:
            self.trailing_disarmed = bool(self.trailing_disarmed)

    @property
    def is_in(self) -> bool:
        return self.slot_status == SlotStatus.IN.value

    @property
    def is_selling(self) -> bool:
        return self.slot_status == SlotStatus.OUT.value and self.out_reason in {
            OutReason.SELL_TREND.value,
            OutReason.SELL_FORCE.value,
        }

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "PositionState":
        known = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        data = {k: v for k, v in raw.items() if k in known}
        if "prev_hwm" in data:
            data["prev_hwm"] = _coerce_optional_float(data.get("prev_hwm"))
        if "trail_pending_shares" in data:
            data["trail_pending_shares"] = _coerce_optional_int(data.get("trail_pending_shares"))
        if "trail_pending_hwm" in data:
            data["trail_pending_hwm"] = _coerce_optional_float(data.get("trail_pending_hwm"))
        if "trail_pending_prev_hwm" in data:
            data["trail_pending_prev_hwm"] = _coerce_optional_float(
                data.get("trail_pending_prev_hwm")
            )
        if "trail_pending_sold" in data:
            data["trail_pending_sold"] = _coerce_optional_bool(data.get("trail_pending_sold"))
        if "trail_pending_armed" in data:
            data["trail_pending_armed"] = _coerce_optional_bool(data.get("trail_pending_armed"))
        if "trail_pending_disarmed" in data:
            data["trail_pending_disarmed"] = _coerce_optional_bool(
                data.get("trail_pending_disarmed")
            )
        if "last_liq_asof" in data:
            raw_asof = data.get("last_liq_asof")
            text = str(raw_asof).strip() if raw_asof is not None else ""
            data["last_liq_asof"] = text or None
        if "last_trail_asof" in data:
            raw_trail = data.get("last_trail_asof")
            trail_text = str(raw_trail).strip() if raw_trail is not None else ""
            data["last_trail_asof"] = trail_text or None
        if data.get("trailing_disarmed") is None:
            data["trailing_disarmed"] = bool(
                data.get("trailing_sold") and not data.get("trailing_armed")
            )
        else:
            data["trailing_disarmed"] = bool(data["trailing_disarmed"])
        raw_entry = data.get("entry_market_asof")
        entry_text = str(raw_entry).strip() if raw_entry is not None else ""
        data["entry_market_asof"] = entry_text or None
        raw_closes = data.get("post_entry_closes")
        if "post_entry_closes" not in raw and (_coerce_optional_float(data.get("shares", 0)) or 0) <= 0:
            # Legacy unfilled placeholder: start collecting post-entry closes.
            data["post_entry_closes"] = []
        elif isinstance(raw_closes, (list, tuple)):
            data["post_entry_closes"] = [
                dict(item) for item in raw_closes if isinstance(item, dict)
            ]
        else:
            data["post_entry_closes"] = None
        return cls(**data)


@dataclass
class PortfolioState:
    asof: str = ""
    positions: Dict[str, PositionState] = field(default_factory=dict)
    meta: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "asof": self.asof,
            "positions": {k: v.to_dict() for k, v in self.positions.items()},
            "meta": dict(self.meta),
        }

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "PortfolioState":
        pos_raw = raw.get("positions") or {}
        positions = {
            str(k): PositionState.from_dict(v) if isinstance(v, dict) else v
            for k, v in pos_raw.items()
        }
        return cls(
            asof=str(raw.get("asof") or ""),
            positions=positions,
            meta=dict(raw.get("meta") or {}),
        )

    def copy(self) -> "PortfolioState":
        return PortfolioState.from_dict(self.to_dict())


@dataclass(frozen=True)
class HtsHolding:
    ticker: str
    name: str
    market: str  # KR | US
    shares: float
    avg_price: float
    last_price: float
    cost_basis_krw: float
    eval_amount_krw: float
    pnl_krw: float
    return_pct: float
    row_type: str
    implied_fx: Optional[float] = None
    is_momentum: bool = True


@dataclass(frozen=True)
class AutoWatchOrder:
    ticker: str
    name: str
    market: str
    side: str
    status: str
    qty: Optional[float]
    qty_is_pct: bool
    trigger_price: Optional[float]
    reg_no: str
    raw: Dict[str, Any] = field(default_factory=dict)
    order_type: str = ""
    above_condition: str = ""
    trailing_stop: str = ""


@dataclass(frozen=True)
class ReservationOrder:
    ticker: str
    name: str
    market: str
    side: str
    qty: float
    filled_qty: float
    status: str
    reservation_id: str
    target_date: Optional[str]
    is_error: bool
    raw: Dict[str, Any] = field(default_factory=dict)
    price_type: str = ""


@dataclass
class HtsParseResult:
    """Parsed HTS bundle. ``loaded_reservation_markets`` is KR/US for uploaded 0632/9453."""

    holdings: List[HtsHolding] = field(default_factory=list)
    available_cash_krw: float = 0.0
    equity_krw: float = 0.0
    momentum_eval_krw: float = 0.0
    auto_rp_cash_krw: float = 0.0
    auto_orders: List[AutoWatchOrder] = field(default_factory=list)
    reservations: List[ReservationOrder] = field(default_factory=list)
    ignored_holdings: List[Dict[str, Any]] = field(default_factory=list)
    warnings: Dict[str, Any] = field(default_factory=dict)
    loaded_reservation_markets: List[str] = field(default_factory=list)


@dataclass
class OrderIntent:
    ticker: str
    side: str
    qty: int
    urgency: str
    reason_code: str
    limit_price: Optional[float] = None
    target_value_krw: Optional[float] = None
    note: str = ""
    market: str = "US"


@dataclass
class TrailingAutoDiff:
    ticker: str
    action: str
    market: str
    target_trigger: float
    target_qty: int
    existing_trigger: Optional[float] = None
    existing_qty: Optional[float] = None
    existing_qty_is_pct: bool = False
    reg_no: str = ""


def _cancel_buy_reservation_row(raw: Any) -> Dict[str, Any]:
    """Normalize a conflict row (dict or object) for ExecutionPlan.to_dict."""
    if isinstance(raw, dict):
        return dict(raw)
    if hasattr(raw, "__dict__"):
        return dict(getattr(raw, "__dict__", {}) or {})
    return {"ticker": str(raw or "")}


@dataclass
class ExecutionPlan:
    emergency_sells: List[OrderIntent] = field(default_factory=list)
    scheduled_sells: List[OrderIntent] = field(default_factory=list)
    scheduled_buys: List[OrderIntent] = field(default_factory=list)
    trailing_auto_orders: List[TrailingAutoDiff] = field(default_factory=list)
    cancel_buy_reservations: List[Dict[str, Any]] = field(default_factory=list)
    cancel_sell_reservations: List[Dict[str, Any]] = field(default_factory=list)
    rp_sells: List[OrderIntent] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "emergency_sells": [asdict(x) for x in self.emergency_sells],
            "scheduled_sells": [asdict(x) for x in self.scheduled_sells],
            "scheduled_buys": [asdict(x) for x in self.scheduled_buys],
            "trailing_auto_orders": [asdict(x) for x in self.trailing_auto_orders],
            "cancel_buy_reservations": [
                _cancel_buy_reservation_row(x) for x in self.cancel_buy_reservations
            ],
            "cancel_sell_reservations": [
                _cancel_buy_reservation_row(x) for x in self.cancel_sell_reservations
            ],
            "rp_sells": [asdict(x) for x in self.rp_sells],
        }


@dataclass
class DecisionResult:
    intents: List[OrderIntent]
    next_state: PortfolioState
    reason_by_ticker: Dict[str, str]
    diagnostics: Dict[str, Any] = field(default_factory=dict)
    dry_run: bool = True


@dataclass
class VerifyItem:
    ticker: str
    category: str
    status: str
    detail: str = ""


@dataclass
class VerifyResult:
    items: List[VerifyItem] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {"items": [asdict(x) for x in self.items]}
