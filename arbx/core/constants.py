"""
System-wide constants. These are architectural constants, not configuration.
Tunable parameters belong in config.py.
"""

from __future__ import annotations

# ── Venue identifiers ─────────────────────────────────────────────────────────
VENUE_KALSHI = "kalshi"
VENUE_POLYMARKET = "polymarket"
ALL_VENUES = (VENUE_KALSHI, VENUE_POLYMARKET)

# ── Sports ────────────────────────────────────────────────────────────────────
SPORT_NBA = "nba"
SPORT_NFL = "nfl"
SPORT_MLB = "mlb"
SPORT_NHL = "nhl"
SPORT_NCAAB = "ncaab"
SPORT_NCAAF = "ncaaf"
SPORT_MLS = "mls"
SPORT_EPL = "epl"
SPORT_UFC = "ufc"
SPORT_TENNIS = "tennis"

# ── Market types ──────────────────────────────────────────────────────────────
MARKET_MONEYLINE = "moneyline"      # who wins the game
MARKET_SPREAD = "spread"            # point spread cover
MARKET_TOTAL = "total"              # over/under total points
MARKET_PLAYER_PROP = "player_prop"  # individual player stat
MARKET_SERIES = "series"            # playoff series winner
MARKET_FUTURES = "futures"          # season champion etc.
MARKET_FIRST_HALF = "first_half"
MARKET_LIVE = "live"

# ── Contract sides ────────────────────────────────────────────────────────────
SIDE_YES = "yes"
SIDE_NO = "no"
SIDE_HOME = "home"
SIDE_AWAY = "away"
SIDE_OVER = "over"
SIDE_UNDER = "under"

# ── Order sides ───────────────────────────────────────────────────────────────
ORDER_BUY = "buy"
ORDER_SELL = "sell"

# ── Execution modes ───────────────────────────────────────────────────────────
MODE_SCAN_ONLY = "scan_only"
MODE_PAPER = "paper"
MODE_REPLAY = "replay"
MODE_LIVE_GUARDED = "live_guarded"

# ── Risk states ───────────────────────────────────────────────────────────────
RISK_GREEN = "green"
RISK_CAUTION = "caution"
RISK_DANGER = "danger"
RISK_HALTED = "halted"

# ── Opportunity classification ────────────────────────────────────────────────
OPP_THEORETICAL = "theoretical"
OPP_EXECUTABLE = "executable"
OPP_PAPER_ONLY = "paper_only"
OPP_AMBIGUOUS = "ambiguous"
OPP_TOO_RISKY = "too_risky"

# ── Adapter health states ─────────────────────────────────────────────────────
HEALTH_OK = "ok"
HEALTH_DEGRADED = "degraded"
HEALTH_STALE = "stale"
HEALTH_DISCONNECTED = "disconnected"
HEALTH_ERROR = "error"

# ── Precision / numeric guards ────────────────────────────────────────────────
MIN_PRICE = 0.001          # Minimum valid contract price
MAX_PRICE = 0.999          # Maximum valid contract price
MIN_PROBABILITY = 0.001
MAX_PROBABILITY = 0.999
PRICE_EPSILON = 1e-6       # Floating point comparison tolerance

# ── Kalshi fee schedule (approximate; verify against official schedule) ───────
# Kalshi charges maker/taker fees. These are conservative estimates.
# ASSUMPTION: Maker ~0%, Taker ~7% of profit. Verify at kalshi.com/fee-schedule
KALSHI_TAKER_FEE_RATE = 0.07    # 7% of profit
KALSHI_MAKER_FEE_RATE = 0.00    # Maker rebate varies
KALSHI_MAX_CONTRACTS = 25_000   # Single order size cap (estimate)

# ── Polymarket fee schedule ───────────────────────────────────────────────────
# ASSUMPTION: 2% taker fee on notional. Verify against official docs.
POLYMARKET_TAKER_FEE_RATE = 0.02  # 2% of notional
POLYMARKET_MAKER_FEE_RATE = 0.00  # Maker rebates apply

# ── Latency budgets (milliseconds) ────────────────────────────────────────────
LATENCY_TARGET_INGEST_MS = 5.0      # Target ingestion processing latency
LATENCY_TARGET_MATCHING_MS = 2.0    # Target matching computation latency
LATENCY_TARGET_ARB_COMPUTE_MS = 3.0 # Target arb recomputation latency
LATENCY_TARGET_EXECUTION_MS = 50.0  # Target order placement latency

# ── Queue / channel sizes ─────────────────────────────────────────────────────
QUEUE_MARKET_DATA = 10_000   # Raw market data queue depth
QUEUE_NORM_EVENTS = 5_000    # Normalized events queue depth
QUEUE_OPPORTUNITIES = 1_000  # Opportunity queue depth
QUEUE_EXECUTIONS = 500       # Execution queue depth

# ── Safety gate phrase (must match exactly) ───────────────────────────────────
LIVE_ARMED_PHRASE = "I_UNDERSTAND_LIVE_TRADING_RISKS"
