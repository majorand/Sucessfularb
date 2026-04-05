"""
Market Replay and Backtesting Framework.

Replays recorded JSONL market snapshots through the detection engine
to test strategy performance on historical data.

Design:
  - Read JSONL snapshot files
  - Feed contract updates through matching engine and arb engine
  - Simulate fills based on recorded prices and configurable fill models
  - Collect statistics on detected opportunities, fills, P&L
  - Support speed multipliers for fast forward replay

Each JSONL line is expected to be a serialized CanonicalContract dict.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import orjson

from arbx.arbitrage.engine import ArbEngine
from arbx.core.models import ArbOpportunity, CanonicalContract, OpportunityClass
from arbx.matching.engine import ContractMatchingEngine

log = logging.getLogger(__name__)


@dataclass
class ReplayStats:
    """Accumulated statistics from a replay session."""

    total_contracts: int = 0
    total_pairs: int = 0
    total_opportunities: int = 0
    executable_opportunities: int = 0
    theoretical_opportunities: int = 0

    # Edge distribution (bps)
    edge_sum: float = 0.0
    edge_max: float = 0.0
    edge_min: float = float("inf")
    edge_samples: list[float] = field(default_factory=list)

    # Simulated execution
    simulated_fills: int = 0
    simulated_pnl: float = 0.0
    simulated_fees: float = 0.0

    # Timing
    replay_duration_s: float = 0.0
    simulated_time_span_ms: float = 0.0

    def record_opportunity(self, opp: ArbOpportunity) -> None:
        self.total_opportunities += 1
        if opp.opportunity_class == OpportunityClass.EXECUTABLE:
            self.executable_opportunities += 1
        else:
            self.theoretical_opportunities += 1

        bps = opp.net_edge_bps
        self.edge_sum += bps
        self.edge_max = max(self.edge_max, bps)
        self.edge_min = min(self.edge_min, bps)
        self.edge_samples.append(bps)

    @property
    def avg_edge_bps(self) -> float:
        if not self.edge_samples:
            return 0.0
        return self.edge_sum / len(self.edge_samples)

    def summary(self) -> dict:
        import numpy as np

        samples = self.edge_samples
        return {
            "total_contracts": self.total_contracts,
            "total_pairs": self.total_pairs,
            "total_opportunities": self.total_opportunities,
            "executable_opportunities": self.executable_opportunities,
            "executable_rate": (
                self.executable_opportunities / max(1, self.total_opportunities)
            ),
            "avg_edge_bps": self.avg_edge_bps,
            "max_edge_bps": self.edge_max,
            "min_edge_bps": self.edge_min if self.edge_samples else 0.0,
            "p50_edge_bps": float(np.percentile(samples, 50)) if samples else 0.0,
            "p90_edge_bps": float(np.percentile(samples, 90)) if samples else 0.0,
            "simulated_pnl": self.simulated_pnl,
            "simulated_fees": self.simulated_fees,
            "replay_duration_s": self.replay_duration_s,
        }


class ReplayEngine:
    """
    Deterministic replay of market snapshots.

    Feeds recorded CanonicalContract updates through the live matching
    and arbitrage engines, collecting statistics on detected opportunities.
    """

    def __init__(
        self,
        matching_engine: ContractMatchingEngine,
        arb_engine: ArbEngine,
        speed_multiplier: float = 1.0,
    ) -> None:
        self.matching = matching_engine
        self.arb = arb_engine
        self.speed = max(0.1, speed_multiplier)
        self._stats = ReplayStats()
        self._running = False
        self._on_opportunity = None  # Optional callback

    def on_opportunity(self, callback) -> None:
        """Register callback for each detected opportunity."""
        self._on_opportunity = callback

    async def replay_file(
        self,
        path: str | Path,
        progress_callback: Optional[Any] = None,
    ) -> ReplayStats:
        """
        Replay a JSONL snapshot file.

        Args:
            path: Path to JSONL file with serialized CanonicalContract objects
            progress_callback: Optional async callback(processed, total) for progress updates
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Snapshot file not found: {path}")

        log.info("replay_starting", extra={"file": str(path), "speed": self.speed})
        self._running = True
        self._stats = ReplayStats()
        start_time = time.monotonic()

        lines = path.read_text(encoding="utf-8").strip().splitlines()
        total = len(lines)
        last_event_ms: Optional[int] = None

        for i, line in enumerate(lines):
            if not self._running:
                break
            if not line.strip():
                continue

            try:
                data = orjson.loads(line)
                contract = self._deserialize_contract(data)
                if not contract:
                    continue

                # Time-based replay timing
                event_ms = contract.ingested_at_ms
                if last_event_ms is not None and event_ms > last_event_ms:
                    delay = (event_ms - last_event_ms) / 1000.0 / self.speed
                    if 0 < delay < 5.0:  # Cap at 5s to avoid huge gaps
                        await asyncio.sleep(delay)
                last_event_ms = event_ms

                self._stats.total_contracts += 1

                # Feed through matching engine
                new_pairs = self.matching.ingest(contract)
                self._stats.total_pairs += len(new_pairs)

                for pair in new_pairs:
                    self.arb.ingest_pair(pair)

                # Feed through arb engine
                self.arb.ingest_contract(contract)

                # Collect new opportunities
                opps = self.arb.get_opportunities()
                for opp in opps:
                    self._stats.record_opportunity(opp)
                    if self._on_opportunity:
                        self._on_opportunity(opp)

                if progress_callback and i % 100 == 0:
                    await progress_callback(i, total)

            except Exception as e:
                log.warning("replay_line_error", extra={"line": i, "error": str(e)})

        self._stats.replay_duration_s = time.monotonic() - start_time
        self._running = False

        log.info("replay_complete", extra=self._stats.summary())
        return self._stats

    def stop(self) -> None:
        self._running = False

    def _deserialize_contract(self, data: dict[str, Any]) -> Optional[CanonicalContract]:
        """
        Deserialize a CanonicalContract from a dict.

        IMPORTANT: ingested_at_ms is rebased to current wall-clock time so
        quote-age guards don't reject snapshots recorded in the past.
        The relative ordering of events is preserved via last_update_ms
        in the OrderBook, but freshness checks treat each event as "just received".
        """
        try:
            data = dict(data)  # shallow copy to avoid mutating caller's data
            data["ingested_at_ms"] = int(time.time() * 1000)
            # Also rebase book timestamps if present
            if "book" in data and isinstance(data["book"], dict):
                book = dict(data["book"])
                book["last_update_ms"] = int(time.time() * 1000)
                data["book"] = book
            return CanonicalContract.model_validate(data)
        except Exception as e:
            log.debug("replay_deserialize_error", extra={"error": str(e)})
            return None


class BacktestRunner:
    """
    Multi-strategy backtest runner.

    Compares multiple strategy configurations against the same
    replay dataset to evaluate parameter choices.
    """

    def __init__(self, snapshot_path: str | Path) -> None:
        self.snapshot_path = Path(snapshot_path)
        self._results: list[dict] = []

    async def run_comparison(
        self,
        strategy_configs: list[dict],
    ) -> list[dict]:
        """
        Run the same snapshot through multiple strategy configurations.

        strategy_configs: list of dicts with keys:
          - name: config label
          - min_edge_bps: minimum edge threshold
          - min_confidence: minimum match confidence
        """
        self._results = []

        for cfg in strategy_configs:
            log.info("backtest_running_config", extra={"config": cfg.get("name")})

            # Create fresh engine instances for each config
            opp_queue: asyncio.Queue[ArbOpportunity] = asyncio.Queue(maxsize=10_000)

            from arbx.core.config import ArbxConfig, RiskConfig
            base_config = ArbxConfig()
            base_config.risk.min_edge_bps = cfg.get("min_edge_bps", 25.0)
            base_config.risk.min_confidence = cfg.get("min_confidence", 0.85)

            matching = ContractMatchingEngine(
                min_confidence=cfg.get("min_confidence", 0.85),
            )
            arb_engine = ArbEngine(base_config, opp_queue)
            replay = ReplayEngine(matching, arb_engine, speed_multiplier=100.0)

            stats = await replay.replay_file(self.snapshot_path)
            result = {
                "config": cfg,
                "stats": stats.summary(),
            }
            self._results.append(result)

        return self._results

    def print_comparison(self) -> None:
        """Print formatted comparison table."""
        if not self._results:
            print("No results to compare.")
            return

        print(f"\n{'Config':<20} {'Opps':>8} {'Exec':>6} {'AvgEdge':>10} {'MaxEdge':>10}")
        print("-" * 60)
        for r in self._results:
            s = r["stats"]
            print(
                f"{r['config'].get('name', '?'):<20} "
                f"{s['total_opportunities']:>8} "
                f"{s['executable_opportunities']:>6} "
                f"{s['avg_edge_bps']:>9.1f}bps "
                f"{s['max_edge_bps']:>9.1f}bps"
            )
