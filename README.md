# ARBX — Ultra-Low-Latency Sports Prediction Market Arbitrage Engine

> Kalshi × Polymarket cross-venue misprice detection and execution  
> Production-grade terminal workstation for quantitative arb trading

---

## What Is This

ARBX is a professional-grade, terminal-native arbitrage detection and execution
platform for sports prediction markets. It monitors Kalshi and Polymarket in
real time, normalizes contracts across the two structurally different venues,
detects exploitable mispricings, and (optionally) executes trades with full
risk management.

Key characteristics:
- Async concurrent market data ingestion (asyncio + uvloop)
- Multi-stage contract matching engine with confidence scoring
- Quantitative edge modeling (fees, slippage, microstructure, latency)
- Hard-limit risk engine with circuit breakers
- Paper trading with realistic fill simulation
- Live execution mode with strict safety gating
- Replay/backtesting framework
- Full structured observability
- Futuristic TUI built with Textual

---

## Quick Start

### 1. Install

```bash
pip install -e ".[dev]"
arbx doctor
```

### 2. Configure

```bash
cp .env.template .env
# Edit .env — no credentials needed for paper mode
```

### 3. Run

```bash
# Full TUI monitor
arbx monitor

# Headless scanner
arbx scan --min-edge-bps 35

# Replay sample data
arbx replay ./data/sample_snapshots.jsonl --speed 10

# Health check
arbx health
```

---

## Commands

| Command | Description |
|---------|-------------|
| `arbx monitor` | Full TUI dashboard |
| `arbx scan` | Headless scanner |
| `arbx paper` | Paper trading mode |
| `arbx execute --live` | Live execution (requires arming) |
| `arbx replay <file>` | Replay snapshots |
| `arbx positions` | Show open positions |
| `arbx pnl` | P&L summary |
| `arbx health` | System health check |
| `arbx config` | Show configuration |
| `arbx doctor` | Diagnostic checks |

---

## TUI Keyboard Shortcuts

| Key | Action |
|-----|--------|
| `d` | Dashboard |
| `o` | Opportunities |
| `b` | Order book depth |
| `p` | Positions |
| `m` | Match diagnostics |
| `h` | Emergency halt |
| `q` | Quit |

---

## Architecture

```
KalshiAdapter  ──┐
                 ├── market_data_queue ──→ IngestLoop ──→ MatchingEngine
PolyAdapter ─────┘                                    └──→ ArbEngine
                                                              │
                                                     opportunity_queue
                                                              │
                                                      RiskEngine check
                                                              │
                                                     ExecutionEngine
                                                              │
                                                     PortfolioTracker
                                                              │
                                                         TUI (Textual)
```

See `ARCHITECTURE.md` for full detail.

---

## Live Trading Safety Gate

1. Mode must be `live_guarded`
2. `ARBX_LIVE_ARMED=I_UNDERSTAND_LIVE_TRADING_RISKS` env var
3. Valid venue credentials
4. `--live` flag on CLI
5. 5-second countdown

**Default: PAPER mode. Live requires explicit repeated opt-in.**

---

## Testing

```bash
pytest tests/ -v
```

---

## Performance Target

Detection-to-decision critical path: **< 12ms** (network RTT dominates at 80-150ms).

---

*ARBX is a research/educational tool. Verify regulatory compliance in your jurisdiction.*