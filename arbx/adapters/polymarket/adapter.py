"""
Polymarket adapter — manages REST + WebSocket ingestion lifecycle.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, Optional

import orjson
import websockets
from websockets.exceptions import ConnectionClosed, WebSocketException

from arbx.adapters.base import BaseAdapter
from arbx.adapters.polymarket.client import PolymarketClient
from arbx.adapters.polymarket.normalizer import PolymarketNormalizer
from arbx.core.config import PolymarketConfig
from arbx.core.models import AdapterHealth, CanonicalContract
from arbx.core.types import MilliTimestamp, VenueContractId
from arbx.matching.aliases import TeamAliasDB

log = logging.getLogger(__name__)

# Sports tags to monitor on Polymarket
SPORTS_TAGS = ["nba", "nfl", "mlb", "nhl", "ncaab", "ncaaf"]


class PolymarketAdapter(BaseAdapter):
    """
    Polymarket real-time market data adapter.

    Ingestion strategy:
      1. Fetch all active sports markets via REST with tag filters
      2. Subscribe to WebSocket for real-time price updates
      3. Periodically refresh full market list for new markets
      4. Fetch orderbook depth on demand and periodically

    WebSocket protocol (ASSUMPTION based on Polymarket docs):
      - Subscribe to token-level price updates
      - Channel: "price_change" or "book" per token_id
    """

    def __init__(
        self,
        config: PolymarketConfig,
        output_queue: asyncio.Queue[CanonicalContract],
        alias_db: Optional[TeamAliasDB] = None,
    ) -> None:
        super().__init__("polymarket", output_queue)
        self.config = config
        self.client = PolymarketClient(config)
        self.normalizer = PolymarketNormalizer(alias_db)
        self._tasks: list[asyncio.Task] = []
        self._ws_connected = False
        self._subscribed_tokens: set[str] = set()
        self._market_refresh_interval_s = 60.0
        self._depth_refresh_interval_s = 15.0
        self._poll_interval_s = config.polling_interval_ms / 1000.0

    async def start(self) -> None:
        log.info("polymarket_adapter_starting")
        self._running = True
        await self.client._create_session()

        await self._initial_snapshot()

        self._tasks = [
            asyncio.create_task(self._websocket_loop(), name="poly_ws"),
            asyncio.create_task(self._market_refresh_loop(), name="poly_refresh"),
            asyncio.create_task(self._depth_refresh_loop(), name="poly_depth"),
            asyncio.create_task(self._health_monitor_loop(), name="poly_health"),
        ]
        log.info("polymarket_adapter_started", extra={"tasks": len(self._tasks)})

    async def stop(self) -> None:
        log.info("polymarket_adapter_stopping")
        self._running = False
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        await self.client.close()
        self._health.connected = False
        log.info("polymarket_adapter_stopped")

    async def fetch_markets(self) -> list[CanonicalContract]:
        return await self._fetch_all_sports_markets()

    async def fetch_orderbook(
        self,
        contract_id: VenueContractId,
        depth: int = 10,
    ) -> Optional[CanonicalContract]:
        try:
            book_data = await self.client.get_orderbook(str(contract_id))
            cached = self._contract_cache.get(contract_id)
            if cached and cached.raw_source:
                contract = self.normalizer.normalize_market(
                    cached.raw_source,
                    "YES" if cached.side.value == "yes" else "NO",
                    book_data,
                )
                if contract:
                    await self._emit(contract)
                return contract
        except Exception as e:
            self._record_error(f"fetch_orderbook: {e}")
            log.warning("poly_orderbook_failed", extra={"id": contract_id, "error": str(e)})
        return None

    async def _initial_snapshot(self) -> None:
        try:
            contracts = await self._fetch_all_sports_markets()
            log.info("polymarket_initial_snapshot", extra={"count": len(contracts)})
        except Exception as e:
            log.error("polymarket_initial_snapshot_failed", extra={"error": str(e)})

    async def _fetch_all_sports_markets(self) -> list[CanonicalContract]:
        """Fetch sports markets across all relevant tag slugs."""
        all_contracts: list[CanonicalContract] = []

        for tag in SPORTS_TAGS:
            try:
                cursor = None
                while True:
                    data = await self.client.get_markets(
                        active=True,
                        tag_slug=tag,
                        next_cursor=cursor,
                        limit=100,
                    )
                    markets = data.get("data", []) or data.get("markets", [])
                    for market in markets:
                        # Normalize both YES and NO tokens
                        contracts = self.normalizer.normalize_both_tokens(market)
                        for c in contracts:
                            all_contracts.append(c)
                            await self._emit(c)

                    cursor = data.get("next_cursor")
                    if not cursor or not markets:
                        break

            except Exception as e:
                log.warning(
                    "polymarket_tag_fetch_failed",
                    extra={"tag": tag, "error": str(e)},
                )

        return all_contracts

    async def _websocket_loop(self) -> None:
        """
        Polymarket WebSocket for real-time orderbook updates.

        ASSUMPTION (from docs): Connect to ws://ws-subscriptions-clob.polymarket.com/ws
        Subscribe to token IDs with message:
          {"assets_ids": ["<token_id>", ...], "type": "market"}
        Receive: {"asset_id": "...", "bids": [...], "asks": [...]}
        """
        backoff = 1.0
        max_backoff = 60.0

        while self._running:
            try:
                ws_url = self.client.get_websocket_url()
                log.info("polymarket_ws_connecting", extra={"url": ws_url[:50]})

                async with websockets.connect(
                    ws_url,
                    ping_interval=30,
                    ping_timeout=10,
                    close_timeout=5,
                ) as ws:
                    self._ws_connected = True
                    self._health.connected = True
                    self._reconnect_count += 1
                    backoff = 1.0

                    # Subscribe to all cached token IDs
                    await self._subscribe_ws(ws)
                    log.info("polymarket_ws_connected")

                    async for raw_message in ws:
                        if not self._running:
                            break
                        recv_ms = int(time.time() * 1000)
                        try:
                            msg = orjson.loads(raw_message)
                            await self._handle_ws_message(msg, recv_ms)
                        except Exception as e:
                            self._record_error(f"ws_parse: {e}")

            except (ConnectionClosed, WebSocketException) as e:
                log.warning("polymarket_ws_disconnected", extra={"error": str(e)})
            except asyncio.CancelledError:
                break
            except Exception as e:
                self._record_error(f"ws_loop: {e}")
                log.error("polymarket_ws_error", extra={"error": str(e)})
            finally:
                self._ws_connected = False
                self._health.connected = False

            if self._running:
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, max_backoff)

    async def _subscribe_ws(self, ws: Any) -> None:
        """Subscribe to market updates for all cached token IDs."""
        token_ids = list(self._contract_cache.keys())
        if not token_ids:
            return

        # Polymarket WS subscription message (ASSUMPTION from docs)
        sub_msg = {
            "assets_ids": [str(t) for t in token_ids[:500]],  # batch limit
            "type": "market",
        }
        await ws.send(orjson.dumps(sub_msg).decode())
        self._subscribed_tokens.update(str(t) for t in token_ids[:500])

    async def _handle_ws_message(
        self,
        msg: dict[str, Any],
        recv_ms: int,
    ) -> None:
        """Process Polymarket WebSocket orderbook update."""
        # Polymarket WS can send different message shapes
        # Handle both single updates and arrays
        if isinstance(msg, list):
            for item in msg:
                await self._handle_ws_update(item, recv_ms)
        elif isinstance(msg, dict):
            await self._handle_ws_update(msg, recv_ms)

    async def _handle_ws_update(
        self,
        update: dict[str, Any],
        recv_ms: int,
    ) -> None:
        token_id = update.get("asset_id") or update.get("token_id")
        if not token_id:
            return

        cached = self._contract_cache.get(VenueContractId(str(token_id)))
        if not cached or not cached.raw_source:
            return

        # Update orderbook from WS data
        book_data = {
            "bids": update.get("bids", []),
            "asks": update.get("asks", []),
        }

        side = "YES" if cached.side.value == "yes" else "NO"
        updated = self.normalizer.normalize_market(cached.raw_source, side, book_data)
        if updated:
            self._health.last_message_ms = MilliTimestamp(recv_ms)
            await self._emit(updated)

    async def _market_refresh_loop(self) -> None:
        """Periodically re-fetch full market list to catch new markets."""
        while self._running:
            try:
                await asyncio.sleep(self._market_refresh_interval_s)
                await self._fetch_all_sports_markets()
            except asyncio.CancelledError:
                break
            except Exception as e:
                self._record_error(f"market_refresh: {e}")
                log.warning("polymarket_refresh_error", extra={"error": str(e)})

    async def _depth_refresh_loop(self) -> None:
        """Refresh orderbook depth for active contracts."""
        while self._running:
            try:
                await asyncio.sleep(self._depth_refresh_interval_s)
                contract_ids = list(self._contract_cache.keys())[:30]
                for i in range(0, len(contract_ids), 5):
                    batch = contract_ids[i : i + 5]
                    tasks = [self.fetch_orderbook(cid) for cid in batch]
                    await asyncio.gather(*tasks, return_exceptions=True)
                    await asyncio.sleep(0.3)
            except asyncio.CancelledError:
                break
            except Exception as e:
                self._record_error(f"depth_refresh: {e}")

    async def _health_monitor_loop(self) -> None:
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
                        "polymarket_health_degraded",
                        extra={"health": self._health.health.value},
                    )
            except asyncio.CancelledError:
                break
