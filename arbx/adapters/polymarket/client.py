"""
Polymarket CLOB REST + WebSocket client.

KNOWN VENUE UNCERTAINTIES:
  1. Polymarket CLOB API: Uses L2 order book on Polygon network.
     Authentication uses API key + secret + passphrase (similar to Coinbase Pro)
     for signed requests. Read-only market data may not require auth.
  2. WebSocket: Polymarket offers WebSocket subscriptions for orderbook deltas
     and trade events. Endpoint documented at docs.polymarket.com.
  3. Pricing: Polymarket prices are USDC probabilities [0, 1] not cents.
     This is different from Kalshi (cents). We handle both.
  4. Geographic restrictions: Polymarket blocks US IP addresses for trading.
     Data reading may still be available. We do not bypass restrictions.
     ASSUMPTION: This implementation is for data collection; trading requires
     compliant jurisdictional access.
  5. Order types: Polymarket CLOB supports limit and market orders.
     FOK/IOC behavior is configured via time-in-force parameters.
  6. Token IDs: Each outcome has a unique ERC-1155 token ID on Polygon.
     We track these as contract IDs.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, Optional

import aiohttp
import orjson
from tenacity import (
    AsyncRetrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential_jitter,
)

from arbx.core.config import PolymarketConfig

log = logging.getLogger(__name__)


class PolymarketAuthError(Exception):
    pass


class PolymarketClient:
    """
    Async HTTP + WebSocket client for Polymarket CLOB API.

    Authentication:
      ASSUMPTION: Uses HMAC-based API key auth similar to documented CLOB API.
      GET requests to public endpoints (orderbook, markets) may not require auth.
      POST requests (order placement) require full auth signature.
    """

    def __init__(self, config: PolymarketConfig) -> None:
        self.config = config
        self._session: Optional[aiohttp.ClientSession] = None
        self._rate_limiter = _RateLimiter(config.rest_rate_limit_per_min)

    async def __aenter__(self) -> "PolymarketClient":
        await self._create_session()
        return self

    async def __aexit__(self, *_: Any) -> None:
        await self.close()

    async def _create_session(self) -> None:
        timeout = aiohttp.ClientTimeout(
            connect=self.config.connect_timeout_s,
            total=self.config.read_timeout_s,
        )
        connector = aiohttp.TCPConnector(
            limit=20,
            limit_per_host=10,
            keepalive_timeout=30.0,
            enable_cleanup_closed=True,
        )
        self._session = aiohttp.ClientSession(
            connector=connector,
            timeout=timeout,
        )

    async def close(self) -> None:
        if self._session:
            await self._session.close()
            self._session = None

    def _auth_headers(
        self,
        method: str,
        path: str,
        body: str = "",
    ) -> dict[str, str]:
        """
        Generate HMAC-signed headers for authenticated requests.
        ASSUMPTION: Follows Polymarket documented API auth scheme.
        """
        if not self.config.api_key:
            return {}

        import base64
        import hashlib
        import hmac

        timestamp = str(int(time.time()))
        message = f"{timestamp}{method.upper()}{path}{body}"
        signature = base64.b64encode(
            hmac.new(
                self.config.api_secret.encode(),
                message.encode(),
                hashlib.sha256,
            ).digest()
        ).decode()

        return {
            "POLY-API-KEY": self.config.api_key,
            "POLY-PASSPHRASE": self.config.api_passphrase,
            "POLY-TIMESTAMP": timestamp,
            "POLY-SIGNATURE": signature,
        }

    async def _get(
        self,
        path: str,
        params: Optional[dict[str, Any]] = None,
        auth: bool = False,
    ) -> Any:
        await self._rate_limiter.acquire()
        assert self._session is not None

        url = f"{self.config.base_url}{path}"
        headers = self._auth_headers("GET", path) if auth else {}
        start_ns = time.perf_counter_ns()

        async for attempt in AsyncRetrying(
            retry=retry_if_exception_type((aiohttp.ClientConnectionError, asyncio.TimeoutError)),
            stop=stop_after_attempt(self.config.max_retries),
            wait=wait_exponential_jitter(
                initial=self.config.retry_base_delay_s,
                max=self.config.retry_max_delay_s,
                jitter=0.5,
            ),
        ):
            with attempt:
                async with self._session.get(url, params=params, headers=headers) as resp:
                    if resp.status == 429:
                        retry_after = int(resp.headers.get("Retry-After", "5"))
                        await asyncio.sleep(retry_after)
                        raise Exception("Rate limited")
                    resp.raise_for_status()
                    body = await resp.read()
                    elapsed_ms = (time.perf_counter_ns() - start_ns) / 1e6
                    log.debug(
                        "polymarket_get",
                        extra={"path": path, "latency_ms": round(elapsed_ms, 2)},
                    )
                    return orjson.loads(body)

    async def get_markets(
        self,
        active: bool = True,
        closed: bool = False,
        tag_slug: Optional[str] = None,
        next_cursor: Optional[str] = None,
        limit: int = 100,
    ) -> dict[str, Any]:
        """
        GET /markets — list available prediction markets.
        Sports markets can be filtered by tag_slug (e.g., "sports", "nba").
        """
        params: dict[str, Any] = {"active": str(active).lower(), "limit": limit}
        if tag_slug:
            params["tag_slug"] = tag_slug
        if next_cursor:
            params["next_cursor"] = next_cursor
        if closed:
            params["closed"] = "true"
        return await self._get("/markets", params=params)

    async def get_market(self, condition_id: str) -> dict[str, Any]:
        """GET /markets/{condition_id} — single market."""
        return await self._get(f"/markets/{condition_id}")

    async def get_orderbook(
        self,
        token_id: str,
    ) -> dict[str, Any]:
        """
        GET /book — order book for a specific token.
        token_id is the outcome token (ERC-1155 ID).
        """
        return await self._get("/book", params={"token_id": token_id})

    async def get_prices(self, token_ids: list[str]) -> dict[str, Any]:
        """
        GET /prices — batch price query for multiple tokens.
        """
        return await self._get("/prices", params={"token_id": ",".join(token_ids)})

    async def get_trades(
        self,
        market_id: str,
        limit: int = 100,
        after: Optional[int] = None,
    ) -> dict[str, Any]:
        """GET /data/trades — recent trades for a market."""
        params: dict[str, Any] = {"market": market_id, "limit": limit}
        if after:
            params["after"] = after
        return await self._get("/data/trades", params=params)

    async def place_order(self, order_payload: dict[str, Any]) -> dict[str, Any]:
        """
        POST /order — place an order.
        Requires authentication + signed payload.
        REQUIRES live mode; gated by caller.
        """
        await self._rate_limiter.acquire()
        assert self._session is not None

        body = orjson.dumps(order_payload).decode()
        headers = self._auth_headers("POST", "/order", body)
        headers["Content-Type"] = "application/json"

        async with self._session.post(
            f"{self.config.base_url}/order",
            data=body,
            headers=headers,
        ) as resp:
            if resp.status in (400, 422):
                data = await resp.json(loads=orjson.loads)
                raise ValueError(f"Order rejected: {data}")
            resp.raise_for_status()
            return await resp.json(loads=orjson.loads)

    async def cancel_order(self, order_id: str) -> dict[str, Any]:
        """DELETE /order — cancel an open order."""
        await self._rate_limiter.acquire()
        assert self._session is not None

        headers = self._auth_headers("DELETE", f"/order/{order_id}")
        async with self._session.delete(
            f"{self.config.base_url}/order/{order_id}",
            headers=headers,
        ) as resp:
            resp.raise_for_status()
            return await resp.json(loads=orjson.loads)

    def get_websocket_url(self) -> str:
        return self.config.ws_url


class _RateLimiter:
    def __init__(self, requests_per_minute: int) -> None:
        self._interval = 60.0 / max(requests_per_minute, 1)
        self._last_call = 0.0
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        async with self._lock:
            now = time.monotonic()
            wait = self._interval - (now - self._last_call)
            if wait > 0:
                await asyncio.sleep(wait)
            self._last_call = time.monotonic()
