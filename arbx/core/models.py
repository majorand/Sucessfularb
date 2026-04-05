"""
Canonical data models for ARBX.

These models form the lingua franca of the system — every adapter, strategy,
and UI component speaks in these terms. They are intentionally strict and
verbose; ambiguity here propagates as bugs everywhere else.

Design principles:
- Immutable snapshots where possible (frozen dataclasses / frozen pydantic)
- Explicit optionals (no sentinel strings like "UNKNOWN")
- All timestamps in milliseconds UTC since epoch for consistency
- Prices always in [0.0, 1.0] probability space internally
- USD notional kept as float with explicit precision notes
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from decimal import Decimal
from enum import Enum, auto
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

from arbx.core.constants import (
    HEALTH_OK,
    MARKET_MONEYLINE,
    MODE_PAPER,
    OPP_THEORETICAL,
    RISK_GREEN,
    SIDE_YES,
    VENUE_KALSHI,
)
from arbx.core.types import (
    BasisPoints,
    CanonicalEventKey,
    CanonicalMarketKey,
    ContractPrice,
    Dollars,
    MatchPairId,
    MilliTimestamp,
    NanoTimestamp,
    OpportunityId,
    OrderId,
    PositionId,
    Probability,
    VenueContractId,
    VenueMarketId,
)


def _now_ms() -> MilliTimestamp:
    return MilliTimestamp(int(time.time() * 1000))


def _now_ns() -> NanoTimestamp:
    return NanoTimestamp(time.perf_counter_ns())


# ── Enums ─────────────────────────────────────────────────────────────────────

class Sport(str, Enum):
    NBA = "nba"
    NFL = "nfl"
    MLB = "mlb"
    NHL = "nhl"
    NCAAB = "ncaab"
    NCAAF = "ncaaf"
    MLS = "mls"
    EPL = "epl"
    UFC = "ufc"
    TENNIS = "tennis"
    OTHER = "other"


class MarketType(str, Enum):
    MONEYLINE = "moneyline"
    SPREAD = "spread"
    TOTAL = "total"
    PLAYER_PROP = "player_prop"
    SERIES = "series"
    FUTURES = "futures"
    FIRST_HALF = "first_half"
    LIVE = "live"
    OTHER = "other"


class Side(str, Enum):
    YES = "yes"
    NO = "no"
    HOME = "home"
    AWAY = "away"
    OVER = "over"
    UNDER = "under"


class ContractStatus(str, Enum):
    ACTIVE = "active"
    CLOSED = "closed"
    SETTLED = "settled"
    HALTED = "halted"
    UNKNOWN = "unknown"


class OrderSide(str, Enum):
    BUY = "buy"
    SELL = "sell"


class OrderType(str, Enum):
    MARKET = "market"
    LIMIT = "limit"
    IOC = "ioc"   # Immediate-or-cancel
    FOK = "fok"   # Fill-or-kill


class OrderStatus(str, Enum):
    PENDING = "pending"
    OPEN = "open"
    PARTIALLY_FILLED = "partially_filled"
    FILLED = "filled"
    CANCELLED = "cancelled"
    REJECTED = "rejected"
    EXPIRED = "expired"


class ExecutionMode(str, Enum):
    SCAN_ONLY = "scan_only"
    PAPER = "paper"
    REPLAY = "replay"
    LIVE_GUARDED = "live_guarded"


class RiskState(str, Enum):
    GREEN = "green"
    CAUTION = "caution"
    DANGER = "danger"
    HALTED = "halted"


class OpportunityClass(str, Enum):
    THEORETICAL = "theoretical"       # Math checks out but execution uncertain
    EXECUTABLE = "executable"         # High confidence, liquid, low latency risk
    PAPER_ONLY = "paper_only"         # Valid signal but conditions limit live exec
    AMBIGUOUS = "ambiguous"           # Contract match uncertain
    TOO_RISKY = "too_risky"           # Risk limits would be breached


class AdapterHealth(str, Enum):
    OK = "ok"
    DEGRADED = "degraded"
    STALE = "stale"
    DISCONNECTED = "disconnected"
    ERROR = "error"


class StrategyType(str, Enum):
    DIRECT_BINARY = "direct_binary"
    SYNTHETIC_INVERSION = "synthetic_inversion"
    CROSS_VENUE_DIRECTIONAL = "cross_venue_directional"
    STALE_QUOTE = "stale_quote"
    LINE_DISCREPANCY = "line_discrepancy"
    DEPTH_SENSITIVE = "depth_sensitive"


# ── Price level (single order book rung) ──────────────────────────────────────

class PriceLevel(BaseModel):
    model_config = ConfigDict(frozen=True)

    price: ContractPrice        # [0.0, 1.0]
    size: float                 # number of contracts
    num_orders: Optional[int] = None  # if venue provides it

    @field_validator("price")
    @classmethod
    def validate_price(cls, v: float) -> float:
        if not (0.0 <= v <= 1.0):
            raise ValueError(f"Price {v} out of [0, 1] range")
        return v

    @property
    def notional(self) -> Dollars:
        """Dollar notional at this level assuming $1 contracts."""
        return Dollars(self.price * self.size)


# ── Order book ────────────────────────────────────────────────────────────────

class OrderBook(BaseModel):
    model_config = ConfigDict(frozen=True)

    venue: str
    contract_id: VenueContractId
    bids: list[PriceLevel] = Field(default_factory=list)  # sorted desc by price
    asks: list[PriceLevel] = Field(default_factory=list)  # sorted asc by price
    last_update_ms: MilliTimestamp = Field(default_factory=_now_ms)
    sequence: Optional[int] = None  # venue sequence number if available

    @property
    def best_bid(self) -> Optional[PriceLevel]:
        return self.bids[0] if self.bids else None

    @property
    def best_ask(self) -> Optional[PriceLevel]:
        return self.asks[0] if self.asks else None

    @property
    def mid_price(self) -> Optional[ContractPrice]:
        if self.best_bid and self.best_ask:
            return ContractPrice((self.best_bid.price + self.best_ask.price) / 2.0)
        return None

    @property
    def spread(self) -> Optional[float]:
        if self.best_bid and self.best_ask:
            return self.best_ask.price - self.best_bid.price
        return None

    @property
    def bid_depth_notional(self) -> Dollars:
        return Dollars(sum(lvl.notional for lvl in self.bids))

    @property
    def ask_depth_notional(self) -> Dollars:
        return Dollars(sum(lvl.notional for lvl in self.asks))

    def bid_size_through(self, price_floor: float) -> float:
        """Total bid size at prices >= price_floor."""
        return sum(lvl.size for lvl in self.bids if lvl.price >= price_floor)

    def ask_size_through(self, price_ceil: float) -> float:
        """Total ask size at prices <= price_ceil."""
        return sum(lvl.size for lvl in self.asks if lvl.price <= price_ceil)

    def age_ms(self) -> int:
        return int(time.time() * 1000) - self.last_update_ms


# ── Canonical contract ────────────────────────────────────────────────────────

class CanonicalContract(BaseModel):
    """
    A normalized representation of a single tradeable binary outcome
    across any supported venue. This is the atom of the matching engine.
    """
    model_config = ConfigDict(frozen=True)

    # Identity
    venue: str
    venue_market_id: VenueMarketId
    venue_contract_id: VenueContractId

    # Event context
    sport: Sport
    league: str
    event_date: str           # YYYY-MM-DD in UTC
    event_time_utc: Optional[str] = None  # HH:MM UTC if known
    home_team: Optional[str] = None
    away_team: Optional[str] = None

    # Market specification
    market_type: MarketType
    line_value: Optional[float] = None  # spread/total line if applicable
    side: Side
    outcome_description: str   # human-readable description of what resolves YES

    # Settlement
    resolution_basis: Optional[str] = None  # "regulation", "final", "includes_ot", etc.
    settlement_timestamp_ms: Optional[MilliTimestamp] = None

    # Status
    status: ContractStatus = ContractStatus.ACTIVE

    # Price & book
    book: Optional[OrderBook] = None
    last_trade_price: Optional[ContractPrice] = None
    last_trade_size: Optional[float] = None
    volume_24h: Optional[float] = None
    open_interest: Optional[float] = None

    # Derived keys
    canonical_event_key: CanonicalEventKey = CanonicalEventKey("")
    canonical_market_key: CanonicalMarketKey = CanonicalMarketKey("")

    # Metadata
    ingested_at_ms: MilliTimestamp = Field(default_factory=_now_ms)
    raw_source: Optional[dict[str, Any]] = None  # stripped-down source snapshot

    @property
    def best_bid(self) -> Optional[ContractPrice]:
        return self.book.best_bid.price if self.book and self.book.best_bid else None

    @property
    def best_ask(self) -> Optional[ContractPrice]:
        return self.book.best_ask.price if self.book and self.book.best_ask else None

    @property
    def mid_price(self) -> Optional[ContractPrice]:
        return self.book.mid_price if self.book else None

    @property
    def quote_age_ms(self) -> int:
        return int(time.time() * 1000) - self.ingested_at_ms


# ── Canonical event ───────────────────────────────────────────────────────────

class CanonicalEvent(BaseModel):
    """
    A sports event (e.g., Lakers vs Celtics 2024-01-15).
    Multiple markets/contracts roll up to one event.
    """
    model_config = ConfigDict(frozen=False)

    key: CanonicalEventKey
    sport: Sport
    league: str
    event_date: str
    home_team: str
    away_team: str
    event_time_utc: Optional[str] = None
    contracts: dict[str, CanonicalContract] = Field(default_factory=dict)
    # venue -> list of contracts from that venue
    venue_contracts: dict[str, list[VenueContractId]] = Field(default_factory=dict)


# ── Contract match pair ────────────────────────────────────────────────────────

class MatchConfidence(BaseModel):
    """Structured confidence breakdown for a contract match decision."""
    model_config = ConfigDict(frozen=True)

    score: float                         # [0.0, 1.0] composite confidence
    event_match_score: float             # How confident the event matches
    market_type_match_score: float       # Market type equivalence confidence
    line_match_score: float              # Line value alignment confidence
    settlement_match_score: float        # Settlement basis equivalence
    side_equivalence_score: float        # YES/NO polarity alignment

    reasons: list[str]                   # What drove this match
    warnings: list[str]                  # Potential gotchas
    rejection_reasons: list[str]         # If rejected, why

    notes: str = ""                      # Free-form equivalence notes


class MatchedPair(BaseModel):
    """
    A confirmed match between a Kalshi contract and a Polymarket contract
    representing the same underlying binary outcome.

    This is the fundamental unit of arbitrage opportunity detection.
    """
    model_config = ConfigDict(frozen=True)

    pair_id: MatchPairId
    kalshi_contract_id: VenueContractId
    polymarket_contract_id: VenueContractId
    confidence: MatchConfidence
    canonical_event_key: CanonicalEventKey
    canonical_market_key: CanonicalMarketKey

    # Are YES outcomes on both venues truly equivalent?
    # False means one side is inverted (YES on Kalshi = NO on Polymarket)
    yes_polarity_aligned: bool = True

    created_at_ms: MilliTimestamp = Field(default_factory=_now_ms)
    last_validated_ms: MilliTimestamp = Field(default_factory=_now_ms)


# ── Arbitrage opportunity ─────────────────────────────────────────────────────

class MicrostructureEstimate(BaseModel):
    """Quantitative microstructure estimates for one side of a paired trade."""
    model_config = ConfigDict(frozen=True)

    # Fill probability at best ask (aggressive taker)
    fill_prob_aggressive: Probability
    # Fill probability posting at mid
    fill_prob_passive: Probability
    # Expected slippage in price units for given size
    expected_slippage: float
    # Available size without moving price more than 1 tick
    immediate_liquidity: float
    # Estimated order-to-ack latency in ms
    expected_latency_ms: float
    # Queue position estimate if posting passively
    queue_position_est: Optional[int] = None
    # How long (ms) until edge decays to zero given current dynamics
    edge_half_life_ms: Optional[float] = None


class ArbOpportunity(BaseModel):
    """
    A fully-scored arbitrage opportunity detected between Kalshi and Polymarket.

    The fee/slippage/size waterfall:
      gross_edge_bps
        - fee_cost_bps
        - slippage_bps
        - latency_risk_bps
        = net_edge_bps

    Capital requirement is based on max_executable_size and entry prices.
    """
    model_config = ConfigDict(frozen=False)

    opportunity_id: OpportunityId
    pair_id: MatchPairId
    strategy: StrategyType

    # Which contract we buy on which venue
    buy_venue: str
    buy_contract_id: VenueContractId
    buy_price: ContractPrice          # Entry price (ask side)

    sell_venue: str
    sell_contract_id: VenueContractId
    sell_price: ContractPrice         # Entry price (bid side if exists, else complement)

    # Raw edge = combined probability implied by buying YES+NO < 1.0
    # For direct binary: buy_price_yes + buy_price_no < 1.0
    # = (1 - buy_price_yes - buy_price_no)
    gross_edge_bps: BasisPoints

    # Fee-adjusted edge
    fee_cost_bps: BasisPoints
    fee_adjusted_edge_bps: BasisPoints

    # Slippage-adjusted edge
    slippage_bps: BasisPoints
    slippage_adjusted_edge_bps: BasisPoints

    # Latency risk penalty
    latency_risk_bps: BasisPoints
    net_edge_bps: BasisPoints

    # Depth/size analysis
    max_executable_size: float        # contracts limited by order book depth
    required_capital: Dollars         # capital needed for max size
    guaranteed_payout: Optional[Dollars] = None  # if truly locked

    # Probability-weighted expected value
    expected_value: Dollars
    fill_probability: Probability     # prob both legs fill

    # Risk and confidence
    match_confidence: float           # from MatchConfidence.score
    opportunity_class: OpportunityClass = OpportunityClass.THEORETICAL

    # Composite ranking score [0, 100]
    ranking_score: float = 0.0

    # Microstructure details per leg
    buy_leg_micro: Optional[MicrostructureEstimate] = None
    sell_leg_micro: Optional[MicrostructureEstimate] = None

    # Timing
    detected_at_ms: MilliTimestamp = Field(default_factory=_now_ms)
    buy_quote_age_ms: int = 0
    sell_quote_age_ms: int = 0

    # Worst-case scenario
    worst_case_loss: Optional[Dollars] = None

    # Human context
    event_description: str = ""
    market_description: str = ""


# ── Orders ─────────────────────────────────────────────────────────────────────

class Order(BaseModel):
    """An order placed (or simulated) at a venue."""
    model_config = ConfigDict(frozen=False)

    order_id: OrderId
    opportunity_id: OpportunityId
    venue: str
    contract_id: VenueContractId
    side: OrderSide
    order_type: OrderType
    price: ContractPrice
    size: float
    status: OrderStatus = OrderStatus.PENDING
    filled_size: float = 0.0
    avg_fill_price: Optional[ContractPrice] = None
    fees_paid: Dollars = Dollars(0.0)
    placed_at_ms: MilliTimestamp = Field(default_factory=_now_ms)
    last_update_ms: MilliTimestamp = Field(default_factory=_now_ms)
    venue_order_id: Optional[str] = None  # exchange-assigned ID
    reject_reason: Optional[str] = None
    is_paper: bool = True

    @property
    def is_complete(self) -> bool:
        return self.status in (
            OrderStatus.FILLED,
            OrderStatus.CANCELLED,
            OrderStatus.REJECTED,
            OrderStatus.EXPIRED,
        )

    @property
    def fill_ratio(self) -> float:
        if self.size == 0:
            return 0.0
        return self.filled_size / self.size

    @property
    def notional(self) -> Dollars:
        return Dollars(self.price * self.size)


# ── Positions ─────────────────────────────────────────────────────────────────

class LegPosition(BaseModel):
    """One leg of an arbitrage position (one side at one venue)."""
    model_config = ConfigDict(frozen=False)

    venue: str
    contract_id: VenueContractId
    side: OrderSide
    entry_price: ContractPrice
    size: float
    fees_paid: Dollars = Dollars(0.0)
    order_ids: list[OrderId] = Field(default_factory=list)


class ArbPosition(BaseModel):
    """A two-legged arbitrage position (or partial position)."""
    model_config = ConfigDict(frozen=False)

    position_id: PositionId
    opportunity_id: OpportunityId
    pair_id: MatchPairId
    strategy: StrategyType

    buy_leg: LegPosition
    sell_leg: Optional[LegPosition] = None  # None if only one leg filled

    # Hedge state
    is_fully_hedged: bool = False
    is_partially_hedged: bool = False
    unhedged_notional: Dollars = Dollars(0.0)

    # P&L
    realized_pnl: Dollars = Dollars(0.0)
    unrealized_pnl: Dollars = Dollars(0.0)
    total_fees: Dollars = Dollars(0.0)

    # Entry metadata
    entry_edge_bps: BasisPoints = BasisPoints(0.0)
    entry_score: float = 0.0
    opened_at_ms: MilliTimestamp = Field(default_factory=_now_ms)
    closed_at_ms: Optional[MilliTimestamp] = None

    # Resolution
    is_open: bool = True
    event_description: str = ""


# ── Adapter health snapshot ───────────────────────────────────────────────────

class AdapterHealthSnapshot(BaseModel):
    """Health metrics emitted by each exchange adapter."""
    model_config = ConfigDict(frozen=False)

    venue: str
    health: AdapterHealth = AdapterHealth.OK
    connected: bool = False
    last_message_ms: MilliTimestamp = Field(default_factory=_now_ms)
    reconnect_count: int = 0
    message_rate_per_sec: float = 0.0
    stale_contract_count: int = 0
    error_count_1m: int = 0
    p50_latency_ms: float = 0.0
    p95_latency_ms: float = 0.0
    p99_latency_ms: float = 0.0
    active_contracts: int = 0
    rate_limit_remaining: Optional[int] = None
    last_error: Optional[str] = None
    snapshot_at_ms: MilliTimestamp = Field(default_factory=_now_ms)


# ── System snapshot (for dashboard) ──────────────────────────────────────────

class SystemSnapshot(BaseModel):
    """Aggregated system state for the dashboard panel."""
    model_config = ConfigDict(frozen=False)

    mode: ExecutionMode = ExecutionMode.PAPER
    risk_state: RiskState = RiskState.GREEN
    adapters: dict[str, AdapterHealthSnapshot] = Field(default_factory=dict)
    top_opportunities: list[ArbOpportunity] = Field(default_factory=list)
    open_positions: list[ArbPosition] = Field(default_factory=list)
    realized_pnl: Dollars = Dollars(0.0)
    unrealized_pnl: Dollars = Dollars(0.0)
    total_capital_deployed: Dollars = Dollars(0.0)
    opportunity_count: int = 0
    executable_opportunity_count: int = 0
    last_update_ms: MilliTimestamp = Field(default_factory=_now_ms)
