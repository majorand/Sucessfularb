"""
Layered configuration system for ARBX.

Resolution order (highest priority first):
  1. CLI flags (injected at runtime)
  2. Environment variables (ARBX_* prefix)
  3. Profile config file (e.g., config/paper.toml)
  4. Default config file (config/default.toml)
  5. Hardcoded defaults below

Using pydantic-settings for automatic env-var binding and validation.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal, Optional

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from arbx.core.constants import (
    LIVE_ARMED_PHRASE,
    MODE_PAPER,
    RISK_GREEN,
)


class KalshiConfig(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="KALSHI_", extra="ignore")

    api_key: str = ""
    private_key_path: str = ""
    base_url: str = "https://trading-api.kalshi.com/trade-api/v2"
    ws_url: str = "wss://trading-api.kalshi.com/trade-api/ws/v2"

    # Connection parameters
    connect_timeout_s: float = 10.0
    read_timeout_s: float = 30.0
    max_retries: int = 5
    retry_base_delay_s: float = 0.5
    retry_max_delay_s: float = 30.0

    # Rate limiting (Kalshi rate limits are undocumented; conservative defaults)
    # ASSUMPTION: ~100 req/min for REST, WebSocket preferred for real-time data
    rest_rate_limit_per_min: int = 100
    polling_interval_ms: int = 1000   # fallback if WebSocket unavailable

    # Markets to monitor (empty = all sports markets)
    sports_filter: list[str] = Field(default_factory=list)

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key and self.private_key_path)


class PolymarketConfig(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="POLYMARKET_", extra="ignore")

    private_key: str = ""
    api_key: str = ""
    api_secret: str = ""
    api_passphrase: str = ""
    base_url: str = "https://clob.polymarket.com"
    ws_url: str = "wss://ws-subscriptions-clob.polymarket.com/ws"
    chain_id: int = 137  # Polygon mainnet

    # ASSUMPTION: Polymarket CLOB uses standard REST + WebSocket
    # The CLOB API supports orderbook subscriptions via WebSocket
    connect_timeout_s: float = 10.0
    read_timeout_s: float = 30.0
    max_retries: int = 5
    retry_base_delay_s: float = 0.5
    retry_max_delay_s: float = 30.0

    rest_rate_limit_per_min: int = 120
    polling_interval_ms: int = 1000

    sports_filter: list[str] = Field(default_factory=list)

    @property
    def is_configured(self) -> bool:
        return bool(self.private_key or self.api_key)


class RiskConfig(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="ARBX_", extra="ignore")

    max_capital_per_trade: float = Field(default=100.0, alias="ARBX_MAX_CAPITAL_PER_TRADE")
    max_daily_capital: float = Field(default=1000.0, alias="ARBX_MAX_DAILY_CAPITAL")
    max_exposure_per_event: float = Field(default=250.0, alias="ARBX_MAX_EXPOSURE_PER_EVENT")
    max_total_exposure: float = Field(default=2000.0, alias="ARBX_MAX_TOTAL_EXPOSURE")
    max_venue_exposure: float = 1000.0
    max_unmatched_leg_notional: float = 50.0
    max_estimated_hedge_loss: float = 20.0
    max_simultaneous_positions: int = 20
    max_live_orders: int = 10

    # Quality filters
    min_edge_bps: float = Field(default=25.0, alias="ARBX_MIN_EDGE_BPS")
    min_confidence: float = Field(default=0.85, alias="ARBX_MIN_CONFIDENCE")
    max_quote_age_ms: int = Field(default=5000, alias="ARBX_MAX_QUOTE_AGE_MS")
    min_liquidity_contracts: float = 10.0

    # Circuit breaker thresholds
    max_adapter_error_rate_1m: int = 10
    max_stale_quote_fraction: float = 0.5
    max_fill_mismatch_rate: float = 0.2
    max_daily_drawdown: float = 200.0
    max_consecutive_rejections: int = 5

    model_config = SettingsConfigDict(
        env_prefix="ARBX_",
        populate_by_name=True,
        extra="ignore",
    )


class ExecutionConfig(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="ARBX_", extra="ignore")

    mode: str = "paper"

    # Strategy enables
    enable_direct_binary: bool = True
    enable_synthetic_inversion: bool = True
    enable_cross_venue_directional: bool = True
    enable_stale_quote: bool = False    # Higher false-positive rate; disabled by default
    enable_line_discrepancy: bool = True
    enable_depth_sensitive: bool = True

    # Execution behavior
    aggressive_first_leg: bool = True   # Take liquidity on first leg
    passive_second_leg: bool = False    # Post on second leg (faster fill)
    max_slippage_tolerance_bps: float = 15.0
    order_timeout_ms: int = 5000
    hedge_window_ms: int = 2000         # Time to place hedge before declaring unhedged

    # Safety gate for live mode
    live_armed: str = ""

    @property
    def live_is_armed(self) -> bool:
        return self.live_armed == LIVE_ARMED_PHRASE


class PerformanceConfig(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="ARBX_", extra="ignore")

    polling_interval_ms: int = Field(default=500, alias="ARBX_POLLING_INTERVAL_MS")
    ui_refresh_ms: int = Field(default=250, alias="ARBX_UI_REFRESH_MS")
    opportunity_window_ms: int = Field(default=10000, alias="ARBX_OPPORTUNITY_WINDOW_MS")
    max_orderbook_depth: int = Field(default=10, alias="ARBX_MAX_ORDERBOOK_DEPTH")

    # Async queue sizes
    market_data_queue_size: int = 10_000
    norm_events_queue_size: int = 5_000
    opportunity_queue_size: int = 1_000

    model_config = SettingsConfigDict(
        env_prefix="ARBX_",
        populate_by_name=True,
        extra="ignore",
    )


class StorageConfig(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="ARBX_", extra="ignore")

    data_dir: str = Field(default="./data", alias="ARBX_DATA_DIR")
    db_path: str = Field(default="./data/arbx.db", alias="ARBX_DB_PATH")
    snapshot_dir: str = Field(default="./data/snapshots", alias="ARBX_SNAPSHOT_DIR")
    log_dir: str = Field(default="./data/logs", alias="ARBX_LOG_DIR")

    # Snapshot retention
    max_snapshot_age_hours: int = 48
    max_db_size_mb: int = 2048

    model_config = SettingsConfigDict(
        env_prefix="ARBX_",
        populate_by_name=True,
        extra="ignore",
    )

    def ensure_dirs(self) -> None:
        for p in [self.data_dir, self.snapshot_dir, self.log_dir]:
            Path(p).mkdir(parents=True, exist_ok=True)


class LoggingConfig(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="ARBX_", extra="ignore")

    log_level: str = Field(default="INFO", alias="ARBX_LOG_LEVEL")
    log_json: bool = Field(default=False, alias="ARBX_LOG_JSON")
    log_dir: str = "./data/logs"
    max_log_size_mb: int = 100
    log_backup_count: int = 10

    model_config = SettingsConfigDict(
        env_prefix="ARBX_",
        populate_by_name=True,
        extra="ignore",
    )


class ArbxConfig(BaseSettings):
    """
    Top-level merged configuration.
    Loads sub-configs which each bind their own env vars.
    """
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    kalshi: KalshiConfig = Field(default_factory=KalshiConfig)
    polymarket: PolymarketConfig = Field(default_factory=PolymarketConfig)
    risk: RiskConfig = Field(default_factory=RiskConfig)
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)
    performance: PerformanceConfig = Field(default_factory=PerformanceConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)

    profile: str = "paper"   # dev, paper, live_guarded, replay, research

    def validate_live_mode(self) -> None:
        """
        Raises if live mode is requested but not properly armed.
        This is a hard safety gate that must not be bypassed.
        """
        if self.execution.mode == "live_guarded":
            if not self.execution.live_is_armed:
                raise RuntimeError(
                    "LIVE MODE BLOCKED: ARBX_LIVE_ARMED must be set to "
                    f"'{LIVE_ARMED_PHRASE}' to enable live execution. "
                    "Set ARBX_LIVE_ARMED in your environment to arm the system."
                )
            if not self.kalshi.is_configured and not self.polymarket.is_configured:
                raise RuntimeError(
                    "LIVE MODE BLOCKED: Neither Kalshi nor Polymarket credentials are configured."
                )


# Singleton accessor — avoids re-parsing env on every import
_config: Optional[ArbxConfig] = None


def get_config() -> ArbxConfig:
    global _config
    if _config is None:
        _config = ArbxConfig()
        _config.storage.ensure_dirs()
    return _config


def reset_config() -> None:
    """Force re-read from environment. Useful in tests."""
    global _config
    _config = None
