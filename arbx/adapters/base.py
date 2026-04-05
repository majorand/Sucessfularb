"""
Abstract base class for exchange adapters.

Every adapter must implement this interface. The rest of the system
communicates with adapters only through this abstraction — this is the
boundary at which venue-specific uncertainty is isolated.

DESIGN NOTES:
- Adapters emit CanonicalContract objects into a shared asyncio.Queue
- Adapters manage their own reconnect / health lifecycle
- The caller never needs to know if data came from REST or WebSocket
- Adapters are designed for minimal allocations in the hot path
"""

from __future__ import annotations

import asyncio
import logging
import time
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from typing import Optional

from arbx.core.models import (
    AdapterHealth,
    AdapterHealthSnapshot,
    CanonicalContract,
)
from arbx.core.types import MilliTimestamp, VenueContractId

log = logging.getLogger(__name__)


class BaseAdapter(ABC):
    """
    Abstract market data adapter.

    Lifecycle:
        adapter.start()    → begins ingestion, emitting to output_queue
        adapter.stop()     → graceful shutdown
        adapter.health()   → returns current health snapshot
    """

    def __init__(
        self,
        venue: str,
        output_queue: asyncio.Queue[CanonicalContract],
        max_queue_size: int = 10_000,
    ) -> None:
        self.venue = venue
        self.output_queue = output_queue
        self._running = False
        self._health = AdapterHealthSnapshot(venue=venue)
        self._contract_cache: dict[VenueContractId, CanonicalContract] = {}
        self._last_message_times: list[float] = []  # rolling window for rate calc
        self._error_times_1m: list[float] = []
        self._reconnect_count = 0
        self._latency_samples: list[float] = []  # ms

    # ── Abstract interface ────────────────────────────────────────────────────

    @abstractmethod
    async def start(self) -> None:
        """Begin data ingestion. Must be non-blocking (spawn tasks internally)."""
        ...

    @abstractmethod
    async def stop(self) -> None:
        """Gracefully stop all ingestion tasks."""
        ...

    @abstractmethod
    async def fetch_markets(self) -> list[CanonicalContract]:
        """
        One-shot fetch of all available markets.
        Used for initial population and periodic refresh.
        """
        ...

    @abstractmethod
    async def fetch_orderbook(
        self,
        contract_id: VenueContractId,
        depth: int = 10,
    ) -> Optional[CanonicalContract]:
        """Fetch current order book for a specific contract."""
        ...

    # ── Shared utilities ──────────────────────────────────────────────────────

    def health(self) -> AdapterHealthSnapshot:
        """Return current health snapshot with updated metrics."""
        self._update_health_metrics()
        return self._health

    def get_contract(self, contract_id: VenueContractId) -> Optional[CanonicalContract]:
        """Return cached contract if available."""
        return self._contract_cache.get(contract_id)

    def get_all_contracts(self) -> list[CanonicalContract]:
        return list(self._contract_cache.values())

    async def _emit(self, contract: CanonicalContract) -> None:
        """
        Emit a normalized contract update to the output queue.
        Uses non-blocking put_nowait with backpressure detection.
        """
        # Update cache atomically
        self._contract_cache[contract.venue_contract_id] = contract

        # Record message timing for rate calculation
        now = time.monotonic()
        self._last_message_times.append(now)
        # Keep only last 60 seconds for rate calculation
        cutoff = now - 60.0
        self._last_message_times = [t for t in self._last_message_times if t > cutoff]

        try:
            self.output_queue.put_nowait(contract)
        except asyncio.QueueFull:
            # Backpressure: drop and record
            self._record_error("queue_full_backpressure")
            log.warning(
                "adapter_queue_full",
                extra={"venue": self.venue, "contract_id": contract.venue_contract_id},
            )

    def _record_error(self, error_msg: str) -> None:
        now = time.monotonic()
        self._error_times_1m.append(now)
        cutoff = now - 60.0
        self._error_times_1m = [t for t in self._error_times_1m if t > cutoff]
        self._health.last_error = error_msg
        self._health.error_count_1m = len(self._error_times_1m)

    def _record_latency(self, latency_ms: float) -> None:
        self._latency_samples.append(latency_ms)
        if len(self._latency_samples) > 1000:
            self._latency_samples = self._latency_samples[-500:]

    def _update_health_metrics(self) -> None:
        now_mono = time.monotonic()
        now_ms = MilliTimestamp(int(time.time() * 1000))

        # Message rate
        cutoff = now_mono - 1.0
        recent = [t for t in self._last_message_times if t > cutoff]
        self._health.message_rate_per_sec = len(recent)
        self._health.active_contracts = len(self._contract_cache)
        self._health.reconnect_count = self._reconnect_count
        self._health.snapshot_at_ms = now_ms

        # Latency percentiles from samples
        if self._latency_samples:
            import numpy as np
            s = sorted(self._latency_samples)
            n = len(s)
            self._health.p50_latency_ms = float(s[int(n * 0.5)])
            self._health.p95_latency_ms = float(s[int(n * 0.95)])
            self._health.p99_latency_ms = float(s[min(int(n * 0.99), n - 1)])

        # Stale contract count
        stale_threshold_ms = 10_000  # 10 seconds
        stale = sum(
            1 for c in self._contract_cache.values()
            if (now_ms - c.ingested_at_ms) > stale_threshold_ms
        )
        self._health.stale_contract_count = stale

        # Overall health determination
        if not self._health.connected:
            self._health.health = AdapterHealth.DISCONNECTED
        elif self._health.error_count_1m > 5:
            self._health.health = AdapterHealth.ERROR
        elif stale > max(1, len(self._contract_cache) * 0.3):
            self._health.health = AdapterHealth.STALE
        elif self._health.p99_latency_ms > 1000 or self._health.error_count_1m > 2:
            self._health.health = AdapterHealth.DEGRADED
        else:
            self._health.health = AdapterHealth.OK
