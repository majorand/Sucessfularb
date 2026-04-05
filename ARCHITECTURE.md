# ARBX Architecture Overview

## 1. Language and Stack Justification

**Python 3.12 + asyncio + uvloop** chosen for this problem:

| Concern | Solution | Rationale |
|---------|----------|-----------|
| I/O latency | uvloop + orjson | uvloop replaces CPython event loop with libuv C bindings. Near-Go I/O throughput. orjson deserializes JSON 10x faster than stdlib. |
| Concurrency | asyncio structured tasks | Single-threaded cooperative concurrency. Zero lock contention on hot path. Predictable task scheduling. |
| Quant modeling | NumPy | Vectorized math for microstructure. No equivalent in Rust/Go for this domain. |
| Terminal UI | Textual | The only production-grade async TUI framework. CSS-styled, reactive, component-based. Nothing comparable in other languages. |
| Validation | Pydantic v2 (Rust-backed) | Runtime type validation at API boundaries without performance penalty. |
| API ecosystem | aiohttp + websockets | Both venues have documented REST+WebSocket APIs. Strong async Python client support. |

**Why not Rust/Go?**
- Rust: 10x implementation cost, no terminal UI story (Ratatui is primitive vs Textual), no prediction market client ecosystem.
- Go: Inferior quant/NumPy ecosystem. goroutines are powerful but asyncio + uvloop is sufficient for this I/O profile.
- The performance bottleneck is **network I/O** (80-150ms venue round-trip), not CPU computation. Python is adequate.

---

## 2. System Architecture

### Component Topology

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                              ArbxEngine                                     │
│                                                                             │
│  ┌─────────────────┐   ┌────────────────────┐                              │
│  │  KalshiAdapter  │   │  PolymarketAdapter  │                             │
│  │  ┌───────────┐  │   │  ┌──────────────┐  │                             │
│  │  │ WS Client │  │   │  │  WS Client   │  │                             │
│  │  │ REST poll │  │   │  │  REST poll   │  │                             │
│  │  │ Depth ref │  │   │  │  Depth ref   │  │                             │
│  │  └───────────┘  │   │  └──────────────┘  │                             │
│  └────────┬────────┘   └─────────┬──────────┘                             │
│           │                      │                                          │
│           └──────────┬───────────┘                                          │
│                      ↓                                                      │
│              market_data_queue                                              │
│              (asyncio.Queue, bounded)                                       │
│                      │                                                      │
│                      ↓                                                      │
│              ┌──────────────┐                                               │
│              │ IngestLoop   │ ← hot path, minimal allocations              │
│              └──────┬───────┘                                               │
│                     │                                                       │
│              ┌──────┴───────────────────┐                                  │
│              ↓                          ↓                                  │
│   ┌──────────────────┐     ┌────────────────────────────────────┐         │
│   │  MatchingEngine  │     │           ArbEngine                │         │
│   │                  │     │                                    │         │
│   │  Stage 1: Exact  │     │  DirectBinaryStrategy              │         │
│   │  Stage 2: Alias  │ ──→ │  SyntheticInversionStrategy        │         │
│   │  Stage 3: Fuzzy  │     │  CrossVenueDirectionalStrategy     │         │
│   │  Stage 4: Reject │     │                                    │         │
│   └──────────────────┘     └─────────────┬──────────────────────┘         │
│                                           │                                │
│                                   opportunity_queue                        │
│                                           │                                │
│                                           ↓                                │
│                                   ┌──────────────┐                        │
│                                   │  RiskEngine  │                        │
│                                   │  pre-trade   │                        │
│                                   │  checks      │                        │
│                                   └──────┬───────┘                        │
│                                          │                                 │
│                                          ↓                                 │
│                                  ┌───────────────────┐                    │
│                                  │  ExecutionEngine  │                    │
│                                  │  Paper / Live     │                    │
│                                  └───────┬───────────┘                    │
│                                          │                                 │
│                              ┌───────────┴──────────────┐                 │
│                              ↓                           ↓                 │
│                    ┌──────────────────┐     ┌─────────────────────┐       │
│                    │ PortfolioTracker │     │     Database         │       │
│                    │ P&L computation  │     │     (SQLite/aiosqlite│       │
│                    └──────────────────┘     └─────────────────────┘       │
│                                                                             │
│                            snapshot_queue → TUI                            │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 3. Critical Path Analysis

The detection-to-decision critical path:

```
market_data_update  [0ms]
  → normalize contract  [+<1ms]
  → MatchingEngine.ingest  [+<2ms]
    (only recomputes affected pairs)
  → ArbEngine.ingest_contract  [+<3ms]
    (incremental: only recomputes pairs for updated contract)
  → Strategy evaluation  [+<1ms per strategy, 3 strategies]
  → Ranking  [+<0.5ms]
  → Opportunity queue emit  [+<0.1ms]
  → RiskEngine.check_opportunity  [+<0.5ms]
  → ExecutionEngine.execute (decision)  [+<1ms]
─────────────────────────────────────────
Total detection-to-decision: ~9ms

Network order-to-ack latency: 80-150ms (venue dependent)
```

**How we keep this path fast:**

1. **Incremental recomputation**: `ArbEngine._contract_to_pairs` index means we only recompute the ~1-3 pairs that involve the updated contract, not all pairs.

2. **No blocking I/O on critical path**: All database writes are `asyncio.ensure_future()` (fire and forget). All logging uses buffered handlers.

3. **Bounded queues**: `asyncio.Queue(maxsize=...)` prevents unbounded memory growth. Backpressure is logged and dropped gracefully.

4. **Fast JSON**: `orjson` deserializes ~10x faster than stdlib json. Critical for high-frequency WebSocket message parsing.

5. **Zero-copy normalization where possible**: Kalshi/Polymarket models are parsed once into CanonicalContract; no repeated parsing downstream.

6. **uvloop**: Replaces CPython's asyncio event loop with libuv C bindings. ~2-4x faster I/O event processing.

---

## 4. Module Structure

```
arbx/
├── core/               # Foundation: models, types, config, constants
│   ├── models.py       # Canonical data models (Pydantic v2)
│   ├── types.py        # NewType semantic type aliases
│   ├── config.py       # Layered configuration (pydantic-settings)
│   └── constants.py    # System-wide constants
│
├── adapters/           # Venue-specific ingestion
│   ├── base.py         # Abstract adapter interface
│   ├── kalshi/
│   │   ├── client.py   # REST + WebSocket client
│   │   ├── normalizer.py  # Kalshi → canonical
│   │   └── adapter.py  # Lifecycle management
│   └── polymarket/
│       ├── client.py
│       ├── normalizer.py
│       └── adapter.py
│
├── matching/           # Contract equivalence detection
│   ├── engine.py       # Multi-stage matching pipeline
│   └── aliases.py      # Team name alias database
│
├── arbitrage/          # Opportunity detection and scoring
│   ├── engine.py       # Central arb engine
│   ├── microstructure.py  # Fill prob, slippage, decay models
│   ├── ranking.py      # Composite opportunity scoring
│   └── strategies/
│       ├── direct_binary.py
│       ├── synthetic_inversion.py
│       └── cross_venue_directional.py
│
├── risk/               # Risk management
│   └── engine.py       # Hard limits, circuit breakers, state machine
│
├── execution/          # Order placement
│   └── engine.py       # Paper sim + live routing
│
├── portfolio/          # Position and P&L tracking
│   └── tracker.py
│
├── research/           # Replay and backtesting
│   └── replay.py
│
├── storage/            # Persistence
│   └── database.py     # SQLite + JSONL snapshots
│
├── observability/      # Logging and metrics
│   └── logging.py
│
├── tui/                # Terminal UI
│   ├── app.py          # Main Textual application
│   └── styles.tcss     # CSS styling
│
├── cli/                # CLI entry points
│   └── main.py         # Typer CLI commands
│
└── engine.py           # Main orchestrator
```

---

## 5. Contract Matching Engine Design

The matching engine uses a 4-stage pipeline:

**Stage 1 — Exact canonical key match**
- Build canonical_event_key from: `{league}:{date}:{away}_vs_{home}`
- Build canonical_market_key from: `{event_key}:{market_type}{line}:{side}`
- If both venues produce identical keys, match is confirmed at highest confidence.

**Stage 2 — Alias-normalized match**
- Resolve both team names through TeamAliasDB
- Compare resolved names using fuzzy_match_score
- Handles: abbreviations, city names, mascots, spelling variants

**Stage 3 — Date-fuzzy + team fuzzy**
- Allow ±1 day date tolerance for timezone differences
- Last resort: scan all same-sport contracts for similar team names

**Stage 4 — Rejection**
- If no stage produced confidence ≥ threshold, pair is rejected
- Rejection reasons stored for diagnostic inspection via `arbx match --show-ambiguous`

**Confidence scoring** (weighted composite):
- Event identity: 40%
- Market type: 25%
- Line value: 15%
- Settlement basis: 10%
- Side/polarity: 10%

---

## 6. Arbitrage Strategy Math

### Direct Binary Arbitrage

Structure: Buy YES on venue A, buy NO (complement) on venue B.
Both positions together pay out exactly $1.00 regardless of outcome.

```
cost = YES_ask_A + NO_ask_B
     = YES_ask_A + (1 - YES_bid_B)   # if using implied NO

gross_edge = 1.0 - cost
gross_edge_bps = gross_edge * 10,000
```

After fees:
```
kalshi_fee = KALSHI_TAKER_FEE_RATE * gross_edge_bps / 2  # ~7% of profit
poly_fee   = POLYMARKET_TAKER_FEE_RATE * 10,000          # ~2% of notional
fee_adj_edge = gross_edge_bps - kalshi_fee - poly_fee
```

After slippage (square-root impact model):
```
impact_A = coeff * sqrt(order_size / available_depth_A) * spread_A
impact_B = coeff * sqrt(order_size / available_depth_B) * spread_B
slip_bps = (impact_A + impact_B) * 10,000
```

After latency penalty (exponential decay):
```
decay = exp(-age_ms * ln(2) / half_life_ms)
latency_penalty = gross_edge_bps * (1 - decay)
```

Net edge:
```
net_edge_bps = gross_edge_bps - fee_cost - slip_bps - latency_penalty
```

### Fill Probability Model

```
P(fill | aggressive) = 1 - exp(-λ * available_size / order_size)
P(fill | passive)    = base * exp(-queue_decay * queue_position)

joint_fill_prob = P(fill_leg_A) * P(fill_leg_B)
```

### Edge Half-Life

```
E(t) = E(0) * exp(-t * ln(2) / half_life_ms)

half_life = base_half_life * (spread / ref_spread) / sqrt(depth / ref_depth)
```

---

## 7. Microstructure Assumptions

All microstructure model parameters are documented in `arbitrage/microstructure.py`.
Key assumptions:

1. **Fill probability**: Taker orders have ~85% fill rate at market. Degrades with order size relative to available depth.

2. **Slippage**: Square-root impact model: `impact ∝ sqrt(size / depth)`. Conservative vs linear model.

3. **Kalshi latency**: ~80ms base order-to-ack. Based on typical prediction market REST API performance. Not empirically measured.

4. **Polymarket latency**: ~120ms base. Polygon network adds ~20ms vs direct HTTP.

5. **Edge half-life**: Default 5 seconds. Wider spreads → slower markets → longer half-life.

6. **Partial fills**: IOC orders may partially fill. Modeled as Bernoulli with p=fill_prob_aggressive.

---

## 8. Risk Engine State Machine

```
     ┌───────────────────────────────────────────────────┐
     │                                                   │
     ▼                                                   │
 [GREEN] ──capital>60%──→ [CAUTION] ──capital>80%──→ [DANGER] ──breach──→ [HALTED]
     ▲                       │                          │
     └──utilization<40%──────┘                          │
                                                    manual reset only
```

Automated halts triggered by:
- Fill mismatch rate ≥ 5 in 5 minutes
- Adapter error rate ≥ 10 in 1 minute
- Unmatched notional > limit
- Consecutive order rejections ≥ 5
- Capital utilization > 100%
- Daily drawdown > limit

---

## 9. Venue-Specific Uncertainties

### Kalshi

| Item | Status | Notes |
|------|--------|-------|
| Auth mechanism | ASSUMPTION | RSA-SHA256 JWT per documented API v2 |
| Fee schedule | APPROXIMATE | ~7% of profit. Verify at kalshi.com/fee-schedule |
| Rate limits | ASSUMED | ~100 req/min REST. Not officially documented |
| WebSocket format | ASSUMPTION | Based on documented message types |
| IOC order support | ASSUMED | Verify with actual API testing |
| Order size caps | APPROXIMATE | ~25,000 contracts per order |

### Polymarket

| Item | Status | Notes |
|------|--------|-------|
| Auth mechanism | ASSUMPTION | HMAC API key auth per CLOB docs |
| Geographic restrictions | KNOWN | US IP blocked for trading. Data may be accessible. |
| Fee schedule | APPROXIMATE | ~2% taker fee. Verify official docs |
| WebSocket format | ASSUMPTION | Token ID subscription model |
| Polygon settlement | KNOWN | USDC on Polygon (chain_id=137) |
| FOK/IOC behavior | ASSUMED | time_in_force parameter |

---

## 10. Storage Design

**SQLite chosen for:**
- Zero dependency (no external service)
- WAL mode enables concurrent reads
- aiosqlite for non-blocking async writes
- Sufficient for this workload (< 100K rows/day)
- Easy to inspect and debug

**JSONL snapshots for:**
- Replay/research (append-only, line-delimited)
- No schema required
- Streamable (don't need to load full file into memory)

**Tradeoffs vs alternatives:**
- PostgreSQL: more scalable but requires running service
- Redis: faster for hot state but volatile without AOF/RDB
- DuckDB: better for analytical queries over large datasets

---

## 11. Performance Considerations

### Async Task Topology

Each component runs as one or more asyncio Tasks:
- `KalshiAdapter`: ws_loop + rest_poll + depth_refresh + health_monitor
- `PolymarketAdapter`: ws_loop + market_refresh + depth_refresh + health_monitor
- `ArbxEngine`: ingest_loop + execution_loop + position_loop + snapshot_loop

Tasks communicate via bounded `asyncio.Queue` objects. No shared mutable state
except through controlled interfaces.

### Memory Usage

- Contract cache: ~1-2KB per contract. 1,000 contracts = ~2MB
- Opportunity store: one per pair. O(pairs) space
- Queue sizes are bounded. Backpressure drops instead of OOM

### Hot Path Profiling

To measure actual latencies:
```python
import cProfile
import asyncio

# Profile the ingest loop
profiler = cProfile.Profile()
profiler.enable()
await engine._ingest_loop()  # run for a period
profiler.disable()
profiler.print_stats(sort='cumulative')
```

---

## 12. Roadmap

### Near-term
- [ ] WebSocket subscription tracking (subscribe per matched pair, not all markets)
- [ ] Orderbook delta updates (reduce REST polling)
- [ ] More strategy variants (line discrepancy, depth-sensitive sizing)
- [ ] Player prop matching (requires richer normalization)
- [ ] Better latency measurement (empirical per-venue histograms)

### Medium-term
- [ ] Database migration to DuckDB for better analytics
- [ ] Prometheus metrics endpoint
- [ ] Strategy parameter optimization via replay backtesting
- [ ] Multi-account position management
- [ ] Historical data collection daemon

### Long-term
- [ ] Co-location or VPS near venue data centers
- [ ] Direct blockchain order placement (Polymarket)
- [ ] ML-based opportunity ranking
- [ ] Cross-sport correlation models
- [ ] Options/synthetic position construction
