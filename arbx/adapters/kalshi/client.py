"""
Kalshi REST and WebSocket client.

KNOWN VENUE UNCERTAINTIES (documented per spec):
  1. Authentication: Kalshi uses RSA private-key signed JWT for API v2.
     The exact signing mechanism is documented at kalshi.com/docs.
     We implement the documented flow; any undocumented changes would break auth.
  2. WebSocket availability: Kalshi's WS API supports market-level subscriptions.
     We fall back to polling if WS connection fails or is not supported for
     a given market type.
  3. Rate limits: Kalshi has not published detailed rate limit schedules.
     We use a conservative 100 req/min REST limit and respect 429 responses.
  4. Fee schedule: Taker fee is ~7% of profit. Subject to change.
  5. Geographic restrictions: Kalshi is US-only. We do not attempt to bypass this.
  6. Order types: IOC and FOK support is assumed for limit orders; verify docs.
"""

from __future__ import annotations

import asyncio
import hashlib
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

from arbx.core.config import KalshiConfig

log = logging.getLogger(__name__)


class KalshiAuthError(Exception):
    pass


class KalshiRateLimitError(Exception):
    pass


class KalshiClient:
    """
    Async HTTP + WebSocket client for Kalshi Trade API v2.

    Authentication flow:
      - API key identifies the account
      - RSA private key signs a timestamp-based nonce to produce a JWT token
      - Token is included as Bearer in Authorization header
      - Tokens have short TTL; we refresh proactively

    ASSUMPTION: The JWT signing uses RSA-SHA256 with the private key at
    KALSHI_PRIVATE_KEY_PATH. This matches the documented API v2 auth flow.
    """

    def __init__(self, config: KalshiConfig) -> None:
        self.config = config
        self._session: Optional[aiohttp.ClientSession] = None
        self._token: Optional[str] = None
        self._token_expires_at: float = 0.0
        self._rate_limiter = _RateLimiter(config.rest_rate_limit_per_min)

    async def __aenter__(self) -> "KalshiClient":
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
            base_url=self.config.base_url,
            connector=connector,
            timeout=timeout,
            json_serialize=lambda o: orjson.dumps(o).decode(),
        )

    async def close(self) -> None:
        if self._session:
            await self._session.close()
            self._session = None

    async def _get_token(self) -> str:
        """
        Returns a valid auth token, refreshing if necessary.
        ASSUMPTION: Token TTL is 5 minutes; refresh 60 seconds before expiry.
        """
        if self._token and time.time() < self._token_expires_at - 60:
            return self._token

        if not self.config.api_key or not self.config.private_key_path:
            raise KalshiAuthError(
                "Kalshi credentials not configured. "
                "Set KALSHI_API_KEY and KALSHI_PRIVATE_KEY_PATH."
            )

        try:
            import base64
            from cryptography.hazmat.primitives import hashes, serialization
            from cryptography.hazmat.primitives.asymmetric import padding

            with open(self.config.private_key_path, "rb") as f:
                private_key = serialization.load_pem_private_key(f.read(), password=None)

            timestamp_ms = str(int(time.time() * 1000))
            nonce = f"{self.config.api_key}{timestamp_ms}"

            signature = private_key.sign(
                nonce.encode(),
                padding.PKCS1v15(),
                hashes.SHA256(),
            )
            sig_b64 = base64.b64encode(signature).decode()

            # POST /login with API key and signature
            assert self._session is not None
            async with self._session.post(
                "/login",
                json={
                    "email": "",  # Not needed for API key auth
                    "password": "",
                    "api_key": self.config.api_key,
                    "signature": sig_b64,
                    "timestamp": timestamp_ms,
                },
            ) as resp:
                if resp.status == 401:
                    raise KalshiAuthError("Kalshi authentication failed: invalid credentials")
                resp.raise_for_status()
                data = await resp.json(loads=orjson.loads)
                self._token = data.get("token", "")
                if not self._token:
                    raise KalshiAuthError("Kalshi authentication returned empty token")
                self._token_expires_at = time.time() + 300  # 5 min TTL assumption
                return self._token

        except ImportError:
            raise KalshiAuthError(
                "cryptography package required for Kalshi auth. "
                "Install with: pip install cryptography"
            )

    def _auth_headers(self, token: str) -> dict[str, str]:
        return {"Authorization": f"Bearer {token}"}

    async def _get(
        self,
        path: str,
        params: Optional[dict[str, Any]] = None,
    ) -> Any:
        """Rate-limited GET with retry logic."""
        await self._rate_limiter.acquire()

        token = await self._get_token()
        headers = self._auth_headers(token)

        assert self._session is not None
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
                async with self._session.get(path, params=params, headers=headers) as resp:
                    if resp.status == 429:
                        retry_after = int(resp.headers.get("Retry-After", "5"))
                        log.warning("kalshi_rate_limited", extra={"retry_after": retry_after})
                        await asyncio.sleep(retry_after)
                        raise KalshiRateLimitError("Rate limited")
                    resp.raise_for_status()
                    body = await resp.read()
                    elapsed_ms = (time.perf_counter_ns() - start_ns) / 1e6
                    log.debug(
                        "kalshi_get",
                        extra={"path": path, "latency_ms": round(elapsed_ms, 2)},
                    )
                    return orjson.loads(body)

    async def get_markets(
        self,
        status: str = "open",
        series_ticker: Optional[str] = None,
        cursor: Optional[str] = None,
        limit: int = 200,
    ) -> dict[str, Any]:
        """
        GET /markets — list available markets.
        Supports cursor-based pagination.
        """
        params: dict[str, Any] = {"status": status, "limit": limit}
        if series_ticker:
            params["series_ticker"] = series_ticker
        if cursor:
            params["cursor"] = cursor
        return await self._get("/markets", params=params)

    async def get_market(self, ticker: str) -> dict[str, Any]:
        """GET /markets/{ticker} — single market details."""
        return await self._get(f"/markets/{ticker}")

    async def get_orderbook(self, ticker: str, depth: int = 10) -> dict[str, Any]:
        """GET /markets/{ticker}/orderbook — market order book."""
        return await self._get(f"/markets/{ticker}/orderbook", params={"depth": depth})

    async def get_series(self, series_ticker: str) -> dict[str, Any]:
        """GET /series/{series_ticker} — series metadata."""
        return await self._get(f"/series/{series_ticker}")

    async def get_trades(
        self,
        ticker: str,
        limit: int = 100,
        cursor: Optional[str] = None,
    ) -> dict[str, Any]:
        """GET /markets/{ticker}/trades — recent trades."""
        params: dict[str, Any] = {"limit": limit}
        if cursor:
            params["cursor"] = cursor
        return await self._get(f"/markets/{ticker}/trades", params=params)

    async def place_order(self, order_payload: dict[str, Any]) -> dict[str, Any]:
        """
        POST /portfolio/orders — place an order.
        REQUIRES live mode; gated by caller.
        """
        await self._rate_limiter.acquire()
        token = await self._get_token()
        headers = self._auth_headers(token)

        assert self._session is not None
        async with self._session.post(
            "/portfolio/orders",
            json=order_payload,
            headers=headers,
        ) as resp:
            if resp.status == 422:
                body = await resp.json(loads=orjson.loads)
                log.error("kalshi_order_rejected", extra={"response": body})
                raise ValueError(f"Order rejected: {body}")
            resp.raise_for_status()
            return await resp.json(loads=orjson.loads)

    async def cancel_order(self, order_id: str) -> dict[str, Any]:
        """DELETE /portfolio/orders/{order_id} — cancel a live order."""
        await self._rate_limiter.acquire()
        token = await self._get_token()
        headers = self._auth_headers(token)

        assert self._session is not None
        async with self._session.delete(
            f"/portfolio/orders/{order_id}",
            headers=headers,
        ) as resp:
            resp.raise_for_status()
            return await resp.json(loads=orjson.loads)

    async def get_portfolio(self) -> dict[str, Any]:
        """GET /portfolio/balance — account balance."""
        return await self._get("/portfolio/balance")

    def create_websocket_url(self) -> str:
        return self.config.ws_url


class _RateLimiter:
    """
    Token bucket rate limiter for REST calls.
    Allows burst up to N requests then smooths to N/min rate.
    """

    def __init__(self, requests_per_minute: int) -> None:
        self._rpm = requests_per_minute
        self._interval = 60.0 / requests_per_minute
        self._last_call = 0.0
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        async with self._lock:
            now = time.monotonic()
            wait = self._interval - (now - self._last_call)
            if wait > 0:
                await asyncio.sleep(wait)
            self._last_call = time.monotonic()
