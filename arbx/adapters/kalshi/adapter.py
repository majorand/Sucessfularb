"""
Kalshi adapter — manages WebSocket + REST ingestion lifecycle.

Architecture:
  - Primary data path: WebSocket subscription to market_data channel
  - Fallback: periodic REST polling at configured interval
  - Separate task for orderbook depth refresh (REST, lower frequency)
  - Health monitoring task

The adapter emits CanonicalContract objects into the shared output_queue.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, Optional

import aiohttp
import orjson
import websockets
from websockets.exceptions import ConnectionClosed, WebSocketException

from arbx.adapters.base import BaseAdapter
from arbx.adapters.kalshi.client import KalshiClient, KalshiAuthError
from arbx.adapters.kalshi.normalizer import KalshiNormalizer
from arbx.core.config import KalshiConfig
from arbx.core.models import AdapterHealth, CanonicalContract
from arbx.core.types import MilliTimestamp, VenueContractId
from arbx.matching.aliases import TeamAliasDB

log = logging.getLogger(__name__)


class KalshiAdapter(BaseAdapter):
    """
    Kalshi real-time market data adapter.

    Ingestion strategy:
      1. On start(): fetch all open markets via REST (initial snapshot)
      2. Subscribe to WebSocket for delta updates
      3. Periodically refresh depth for matched contracts
      4. On WS disconnect: fall back to REST polling, attempt reconnect
    """

    def __init__(
        self,
        config: KalshiConfig,
        output_queue: asyncio.Queue[CanonicalContract],
        alias_db: Optional[TeamAliasDB] = None,
    ) -> None:
        super().__init__("kalshi", output_queue)
        self.config = config
        self.client = KalshiClient(config)
        self.normalizer = KalshiNormalizer(alias_db)
        self._tasks: list[asyncio.Task] = []
        self._ws_connected = False
        self._use_websocket = True
        self._depth_refresh_interval_s = 10.0
        self._market_poll_interval_s = config.polling_interval_ms / 1000.0

    async def start(self) -> None:
        log.info("kalshi_adapter_starting")
        self._running = True
        await self.client._create_session()

        # Initial market snapshot
        await self._initial_snapshot()

        # Start ingestion tasks
        self._tasks = [
            asyncio.create_task(self._websocket_ingestion_loop(), name="kalshi_ws"),
            asyncio.create_task(self._rest_poll_loop(), name="kalshi_rest_poll"),
            asyncio.create_task(self._depth_refresh_loop(), name="kalshi_depth"),
            asyncio.create_task(self._health_monitor_loop(), name="kalshi_health"),
        ]
        log.info("kalshi_adapter_started", extra={"tasks": len(self._tasks)})

    async def stop(self) -> None:
        log.info("kalshi_adapter_stopping")
        self._running = False
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        await self.client.close()
        self._health.connected = False
        log.info("kalshi_adapter_stopped")

    async def fetch_markets(self) -> list[CanonicalContract]:
        """Fetch all available sports markets."""
        return await self._fetch_all_markets()

    async def fetch_orderbook(
        self,
        contract_id: VenueContractId,
        depth: int = 10,
    ) -> Optional[CanonicalContract]:
        """Fetch current orderbook for a specific contract."""
        try:
            book_data = await self.client.get_orderbook(str(contract_id), depth)
            market_data = await self.client.get_market(str(contract_id))
            contract = self.normalizer.normalize_market(market_data, book_data.get("orderbook"))
            if contract:
                await self._emit(contract)
            return contract
        except Exception as e:
            self._record_error(f"fetch_orderbook: {e}")
            log.warning("kalshi_orderbook_fetch_failed", extra={"id": contract_id, "error": str(e)})
            return None

    # ── Private ingestion loops ───────────────────────────────────────────────

    async def _initial_snapshot(self) -> None:
        """Fetch full market snapshot on startup."""
        try:
            contracts = await self._fetch_all_markets()
            log.info("kalshi_initial_snapshot", extra={"count": len(contracts)})
        except Exception as e:
            log.error("kalshi_initial_snapshot_failed", extra={"error": str(e)})

    async def _fetch_all_markets(self) -> list[CanonicalContract]:
        """Paginate through all Kalshi open markets and normalize."""
        contracts: list[CanonicalContract] = []
        cursor: Optional[str] = None

        while True:
            try:
                data = await self.client.get_markets(status="open", cursor=cursor, limit=200)
            except Exception as e:
                log.error("kalshi_fetch_markets_failed", extra={"error": str(e)})
                break

            markets = data.get("markets", [])
            for m in markets:
                contract = self.normalizer.normalize_market(m)
                if contract:
                    contracts.append(contract)
                    await self._emit(contract)

            cursor = data.get("cursor")
            if not cursor or not markets:
                break

        return contracts

    async def _websocket_ingestion_loop(self) -> None:
        """
        WebSocket ingestion loop with reconnect.

        Kalshi WS protocol (ASSUMPTION based on documented API):
          - Connect to wss://trading-api.kalshi.com/trade-api/ws/v2
          - Authenticate with token in initial message
          - Subscribe to: {"type": "subscribe", "id": 1, "params": {"channels": ["market_data"]}}
          - Receive updates: {"type": "market_data", "msg": {...}}

        UNCERTAINTY: WebSocket subscription granularity may require per-ticker
        subscriptions for real-time orderbook depth. We handle both cases.
        """
        backoff = 1.0
        max_backoff = 60.0

        while self._running:
            if not self.config.is_configured:
                log.warning("kalshi_ws_skipped_no_credentials")
                await asyncio.sleep(30)
                continue

            try:
                token = await self.client._get_token()
                ws_url = self.client.create_websocket_url()

                log.info("kalshi_ws_connecting", extra={"url": ws_url[:50]})
                async with websockets.connect(
                    ws_url,
                    extra_headers={"Authorization": f"Bearer {token}"},
                    ping_interval=30,
                    ping_timeout=10,
                    close_timeout=5,
                ) as ws:
                    self._ws_connected = True
                    self._health.connected = True
                    self._reconnect_count += 1
                    backoff = 1.0

                    # Subscribe to market data channel
                    await ws.send(orjson.dumps({
                        "id": 1,
                        "type": "subscribe",
                        "params": {"channels": ["market_data"]},
                    }).decode())

                    log.info("kalshi_ws_connected")

                    async for raw_message in ws:
                        if not self._running:
                            break

                        recv_ms = int(time.time() * 1000)
                        try:
                            msg = orjson.loads(raw_message)
                            await self._handle_ws_message(msg, recv_ms)
                        except Exception as e:
                            self._record_error(f"ws_parse: {e}")
                            log.debug("kalshi_ws_parse_error", extra={"error": str(e)})

            except (ConnectionClosed, WebSocketException) as e:
                log.warning("kalshi_ws_disconnected", extra={"error": str(e)})
            except KalshiAuthError as e:
                log.error("kalshi_ws_auth_error", extra={"error": str(e)})
                await asyncio.sleep(60)
                continue
            except asyncio.CancelledError:
                break
            except Exception as e:
                self._record_error(f"ws_loop: {e}")
                log.error("kalshi_ws_error", extra={"error": str(e)})
            finally:
                self._ws_connected = False
                self._health.connected = False

            if self._running:
                log.info("kalshi_ws_reconnecting", extra={"backoff_s": backoff})
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, max_backoff)

    async def _handle_ws_message(
        self,
        msg: dict[str, Any],
        recv_ms: int,
    ) -> None:
        """Process a WebSocket message from Kalshi."""
        msg_type = msg.get("type")

        if msg_type == "market_data":
            market = msg.get("msg", {})
            ticker = market.get("ticker", "")
            if not ticker:
                return

            recv_latency_ms = 0.0
            if "seq" in msg:
                # Can track sequence gaps for data integrity
                pass

            contract = self.normalizer.normalize_market(market)
            if contract:
                self._record_latency(recv_latency_ms)
                self._health.last_message_ms = MilliTimestamp(recv_ms)
                await self._emit(contract)

        elif msg_type == "subscribed":
            log.info("kalshi_ws_subscribed", extra={"msg": msg})
        elif msg_type == "error":
            log.error("kalshi_ws_server_error", extra={"msg": msg})
            self._record_error(f"ws_server: {msg.get('msg', 'unknown')}")

    async def _rest_poll_loop(self) -> None:
        """
        Fallback REST polling loop.
        Active when WebSocket is not connected or as supplement.
        Throttled to not spam the REST endpoint when WS is healthy.
        """
        while self._running:
            try:
                await asyncio.sleep(self._market_poll_interval_s)

                # Only poll via REST if WebSocket is disconnected
                if not self._ws_connected or not self.config.is_configured:
                    await self._fetch_all_markets()
            except asyncio.CancelledError:
                break
            except Exception as e:
                self._record_error(f"rest_poll: {e}")
                log.warning("kalshi_rest_poll_error", extra={"error": str(e)})

    async def _depth_refresh_loop(self) -> None:
        """
        Periodically refresh orderbook depth for cached contracts.
        REST-based, lower frequency than real-time updates.
        """
        while self._running:
            try:
                await asyncio.sleep(self._depth_refresh_interval_s)

                if not self.config.is_configured:
                    continue

                # Refresh depth for all cached contracts in batches
                contract_ids = list(self._contract_cache.keys())
                # Process in small batches to avoid hammering REST
                batch_size = 10
                for i in range(0, min(len(contract_ids), 50), batch_size):
                    batch = contract_ids[i : i + batch_size]
                    tasks = [self.fetch_orderbook(cid) for cid in batch]
                    await asyncio.gather(*tasks, return_exceptions=True)
                    await asyncio.sleep(0.5)  # Brief pause between batches

            except asyncio.CancelledError:
                break
            except Exception as e:
                self._record_error(f"depth_refresh: {e}")
                log.warning("kalshi_depth_refresh_error", extra={"error": str(e)})

    async def _health_monitor_loop(self) -> None:
        """Emit health updates and detect stale data conditions."""
        while self._running:
            try:
                await asyncio.sleep(5.0)
                self._update_health_metrics()

                if self._health.health in (
                    AdapterHealth.STALE,
                    AdapterHealth.ERROR,
                    AdapterHealth.DISCONNECTED,
                ):
                    log.warning(
                        "kalshi_health_degraded",
                        extra={
                            "health": self._health.health.value,
                            "stale_count": self._health.stale_contract_count,
                            "error_1m": self._health.error_count_1m,
                        },
                    )
            except asyncio.CancelledError:
                break
