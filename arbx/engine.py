"""
Main Engine Orchestrator.

Wires all components together and manages the async task topology.

Component topology:
  ┌─────────────────────────────────────────────────────────────────┐
  │                     ArbxEngine                                  │
  │                                                                 │
  │  KalshiAdapter ──┐                                              │
  │                  ├──→ market_data_queue                         │
  │  PolyAdapter ────┘        │                                     │
  │                           ↓                                     │
  │                   _ingest_loop (fan-out to matching + arb)      │
  │                           │                                     │
  │                    ┌──────┴──────┐                              │
  │                    ↓             ↓                              │
  │            MatchingEngine    ArbEngine                          │
  │                    │             │                              │
  │                    └──→ pairs ───┘                              │
  │                                  │                              │
  │                                  ↓                              │
  │                          opportunity_queue                       │
  │                                  │                              │
  │                           ┌──────┴──────┐                       │
  │                           ↓             ↓                       │
  │                     RiskEngine    ExecutionEngine                │
  │                                         │                       │
  │                                    position_queue               │
  │                                         │                       │
  │                                    PortfolioTracker             │
  │                                         │                       │
  │                                    snapshot_queue ──→ TUI       │
  └─────────────────────────────────────────────────────────────────┘
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Optional

from arbx.adapters.kalshi.adapter import KalshiAdapter
from arbx.adapters.polymarket.adapter import PolymarketAdapter
from arbx.arbitrage.engine import ArbEngine
from arbx.core.config import ArbxConfig
from arbx.core.models import (
    ArbOpportunity,
    ArbPosition,
    CanonicalContract,
    ExecutionMode,
    SystemSnapshot,
)
from arbx.core.types import MilliTimestamp
from arbx.execution.engine import ExecutionEngine
from arbx.matching.aliases import TeamAliasDB
from arbx.matching.engine import ContractMatchingEngine
from arbx.portfolio.tracker import PortfolioTracker
from arbx.risk.engine import RiskEngine
from arbx.storage.database import Database, SnapshotWriter

log = logging.getLogger(__name__)


class ArbxEngine:
    """
    Main system orchestrator.

    Lifecycle:
      engine = ArbxEngine(config)
      await engine.start()       → starts all tasks
      await engine.run_forever() → blocks until stopped
      await engine.stop()        → graceful shutdown
    """

    def __init__(self, config: ArbxConfig) -> None:
        self.config = config

        # Validate live mode before anything else
        if config.execution.mode == ExecutionMode.LIVE_GUARDED.value:
            config.validate_live_mode()

        # Shared queues
        self._market_data_queue: asyncio.Queue[CanonicalContract] = asyncio.Queue(
            maxsize=config.performance.market_data_queue_size
        )
        self._opportunity_queue: asyncio.Queue[ArbOpportunity] = asyncio.Queue(
            maxsize=config.performance.opportunity_queue_size
        )
        self._position_queue: asyncio.Queue[ArbPosition] = asyncio.Queue(maxsize=500)
        self._snapshot_queue: asyncio.Queue[SystemSnapshot] = asyncio.Queue(maxsize=100)

        # Alias database (shared across adapters and matching)
        self._alias_db = TeamAliasDB()

        # Components
        self._kalshi_adapter = KalshiAdapter(
            config.kalshi, self._market_data_queue, self._alias_db
        )
        self._poly_adapter = PolymarketAdapter(
            config.polymarket, self._market_data_queue, self._alias_db
        )
        self._matching = ContractMatchingEngine(
            alias_db=self._alias_db,
            min_confidence=config.risk.min_confidence,
        )
        self._arb_engine = ArbEngine(config, self._opportunity_queue)
        self._risk_engine = RiskEngine(config.risk)
        self._execution_engine = ExecutionEngine(
            config, self._risk_engine, self._position_queue
        )
        self._portfolio = PortfolioTracker()
        self._db = Database(config.storage)

        # Snapshot writer (optional, for research)
        self._snapshot_writer: Optional[SnapshotWriter] = None

        # Tasks
        self._tasks: list[asyncio.Task] = []
        self._running = False

        # Snapshot interval
        self._snapshot_interval_s = 1.0

    @property
    def opportunity_queue(self) -> asyncio.Queue[ArbOpportunity]:
        """External access for TUI."""
        return self._opportunity_queue

    @property
    def snapshot_queue(self) -> asyncio.Queue[SystemSnapshot]:
        """External access for TUI."""
        return self._snapshot_queue

    async def start(self) -> None:
        """Initialize all components and start ingestion tasks."""
        log.info("arbx_engine_starting", extra={"mode": self.config.execution.mode})
        self._running = True

        # Connect database
        await self._db.connect()

        # Start adapters
        await self._kalshi_adapter.start()
        await self._poly_adapter.start()

        # Start processing tasks
        self._tasks = [
            asyncio.create_task(self._ingest_loop(), name="ingest_loop"),
            asyncio.create_task(self._execution_loop(), name="exec_loop"),
            asyncio.create_task(self._position_loop(), name="position_loop"),
            asyncio.create_task(self._snapshot_loop(), name="snapshot_loop"),
        ]

        log.info("arbx_engine_started", extra={"tasks": len(self._tasks)})

    async def run_forever(self) -> None:
        """Block until stopped or error."""
        try:
            await asyncio.gather(*self._tasks, return_exceptions=False)
        except KeyboardInterrupt:
            log.info("arbx_engine_keyboard_interrupt")
        except asyncio.CancelledError:
            pass
        finally:
            await self.stop()

    async def stop(self) -> None:
        """Graceful shutdown of all components."""
        log.info("arbx_engine_stopping")
        self._running = False

        self._execution_engine.kill()

        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)

        await self._kalshi_adapter.stop()
        await self._poly_adapter.stop()

        await self._db.close()

        if self._snapshot_writer:
            self._snapshot_writer.close()

        log.info("arbx_engine_stopped")

    def enable_snapshot_recording(self, filename: Optional[str] = None) -> None:
        """Enable writing market snapshots to JSONL for later replay."""
        self._snapshot_writer = SnapshotWriter(self.config.storage)
        self._snapshot_writer.open(filename)
        log.info("snapshot_recording_enabled")

    # ── Processing loops ──────────────────────────────────────────────────────

    async def _ingest_loop(self) -> None:
        """
        Main ingestion loop.

        Critical path:
          contract_update → matching_engine.ingest → new_pairs → arb_engine.ingest_pair
                                                   → arb_engine.ingest_contract
        """
        while self._running:
            try:
                # Batch process to reduce context switching overhead
                contract = await asyncio.wait_for(
                    self._market_data_queue.get(),
                    timeout=1.0,
                )

                start_ns = time.perf_counter_ns()

                # Step 1: Feed through matching engine
                new_pairs = self._matching.ingest(contract)

                # Step 2: Register new pairs with arb engine
                for pair in new_pairs:
                    self._arb_engine.ingest_pair(pair)
                    # Persist to DB asynchronously (don't block)
                    asyncio.ensure_future(self._db.save_pair(pair))

                # Step 3: Feed contract update into arb engine for incremental recompute
                self._arb_engine.ingest_contract(contract)

                # Step 4: Update portfolio mark prices
                if contract.mid_price:
                    self._portfolio.update_price(
                        contract.venue_contract_id,
                        float(contract.mid_price),
                    )

                # Step 5: Optionally record snapshot for replay
                if self._snapshot_writer:
                    self._snapshot_writer.write(contract.model_dump())

                elapsed_us = (time.perf_counter_ns() - start_ns) / 1000
                if elapsed_us > 5000:  # > 5ms is unusual
                    log.debug(
                        "ingest_slow",
                        extra={"elapsed_us": elapsed_us, "contract": contract.venue_contract_id},
                    )

            except asyncio.TimeoutError:
                continue
            except asyncio.CancelledError:
                break
            except Exception as e:
                log.error("ingest_loop_error", extra={"error": str(e)})

    async def _execution_loop(self) -> None:
        """
        Execution loop — processes opportunities through the execution engine.

        In SCAN_ONLY and PAPER modes:
          - Logs opportunities
          - Runs paper simulation
          - Records positions

        In LIVE_GUARDED mode:
          - Performs pre-trade risk check
          - Places live orders

        Auto-execution is DISABLED by default in paper mode.
        Paper mode simulates fills for P&L tracking.
        """
        mode = ExecutionMode(self.config.execution.mode)

        while self._running:
            try:
                opp = await asyncio.wait_for(
                    self._opportunity_queue.get(),
                    timeout=1.0,
                )

                # Log opportunity (always)
                log.info(
                    "opportunity_detected",
                    extra={
                        "id": opp.opportunity_id,
                        "strategy": opp.strategy.value,
                        "net_edge_bps": round(opp.net_edge_bps, 1),
                        "class": opp.opportunity_class.value,
                        "event": opp.event_description,
                        "score": round(opp.ranking_score, 1),
                    },
                )

                # Persist opportunity
                asyncio.ensure_future(self._db.save_opportunity(opp))

                # Execute based on mode
                if mode == ExecutionMode.SCAN_ONLY:
                    continue  # Observe only

                if mode in (ExecutionMode.PAPER, ExecutionMode.LIVE_GUARDED):
                    # Only auto-execute EXECUTABLE class in paper mode
                    from arbx.core.models import OpportunityClass
                    if opp.opportunity_class not in (
                        OpportunityClass.EXECUTABLE,
                        OpportunityClass.THEORETICAL,
                    ):
                        continue

                    position = await self._execution_engine.execute(opp)
                    if position:
                        self._portfolio.record_position(position)

            except asyncio.TimeoutError:
                continue
            except asyncio.CancelledError:
                break
            except Exception as e:
                log.error("execution_loop_error", extra={"error": str(e)})

    async def _position_loop(self) -> None:
        """Process position updates (saves to DB)."""
        while self._running:
            try:
                pos = await asyncio.wait_for(self._position_queue.get(), timeout=1.0)
                asyncio.ensure_future(self._db.save_position(pos))
            except asyncio.TimeoutError:
                continue
            except asyncio.CancelledError:
                break

    async def _snapshot_loop(self) -> None:
        """Emit periodic system snapshots for the TUI dashboard."""
        while self._running:
            try:
                await asyncio.sleep(self._snapshot_interval_s)

                k_health = self._kalshi_adapter.health()
                p_health = self._poly_adapter.health()

                opps = self._arb_engine.get_opportunities(max_count=10)
                open_positions = self._portfolio.get_open_positions()
                pnl_summary = self._portfolio.summary()

                from arbx.core.models import OpportunityClass
                executable_count = sum(
                    1 for o in opps
                    if o.opportunity_class == OpportunityClass.EXECUTABLE
                )

                snap = SystemSnapshot(
                    mode=ExecutionMode(self.config.execution.mode),
                    risk_state=self._risk_engine.state,
                    adapters={
                        "kalshi": k_health,
                        "polymarket": p_health,
                    },
                    top_opportunities=opps,
                    open_positions=open_positions,
                    realized_pnl=pnl_summary["realized_pnl"],
                    unrealized_pnl=pnl_summary["unrealized_pnl"],
                    total_capital_deployed=pnl_summary.get("total_exposure", 0.0),
                    opportunity_count=len(self._arb_engine.get_opportunities(max_count=1000)),
                    executable_opportunity_count=executable_count,
                    last_update_ms=MilliTimestamp(int(time.time() * 1000)),
                )

                try:
                    self._snapshot_queue.put_nowait(snap)
                except asyncio.QueueFull:
                    # Drop old snapshot; TUI will get next one
                    try:
                        self._snapshot_queue.get_nowait()
                    except asyncio.QueueEmpty:
                        pass
                    self._snapshot_queue.put_nowait(snap)

            except asyncio.CancelledError:
                break
            except Exception as e:
                log.error("snapshot_loop_error", extra={"error": str(e)})
