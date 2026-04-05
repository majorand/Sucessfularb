"""
SQLite-based persistent storage for ARBX.

Design decisions:
  - SQLite chosen for simplicity, portability, and no external dependencies.
  - aiosqlite for async I/O (non-blocking writes on the critical path).
  - WAL mode for concurrent reads.
  - Separate tables for opportunities, positions, matches, and audit log.
  - Snapshots stored as JSONL files for replay/research.

Tradeoffs vs alternatives:
  - PostgreSQL: more robust, but requires a running service.
  - Redis: faster for hot state, but volatile without persistence layer.
  - SQLite: sufficient for this workload; can be swapped later.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Optional

import aiosqlite
import orjson

from arbx.core.config import StorageConfig
from arbx.core.models import ArbOpportunity, ArbPosition, MatchedPair

log = logging.getLogger(__name__)

SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;

CREATE TABLE IF NOT EXISTS opportunities (
    id TEXT PRIMARY KEY,
    pair_id TEXT NOT NULL,
    strategy TEXT NOT NULL,
    net_edge_bps REAL NOT NULL,
    expected_value REAL NOT NULL,
    fill_probability REAL NOT NULL,
    match_confidence REAL NOT NULL,
    opportunity_class TEXT NOT NULL,
    ranking_score REAL NOT NULL,
    event_description TEXT,
    market_description TEXT,
    detected_at_ms INTEGER NOT NULL,
    data_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS positions (
    id TEXT PRIMARY KEY,
    opportunity_id TEXT NOT NULL,
    pair_id TEXT NOT NULL,
    strategy TEXT NOT NULL,
    is_fully_hedged INTEGER NOT NULL,
    realized_pnl REAL,
    total_fees REAL,
    entry_edge_bps REAL,
    is_open INTEGER NOT NULL DEFAULT 1,
    opened_at_ms INTEGER NOT NULL,
    closed_at_ms INTEGER,
    event_description TEXT,
    data_json TEXT NOT NULL,
    FOREIGN KEY(opportunity_id) REFERENCES opportunities(id)
);

CREATE TABLE IF NOT EXISTS matched_pairs (
    id TEXT PRIMARY KEY,
    kalshi_contract_id TEXT NOT NULL,
    polymarket_contract_id TEXT NOT NULL,
    confidence_score REAL NOT NULL,
    yes_polarity_aligned INTEGER NOT NULL,
    canonical_event_key TEXT NOT NULL,
    canonical_market_key TEXT NOT NULL,
    created_at_ms INTEGER NOT NULL,
    data_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_type TEXT NOT NULL,
    entity_id TEXT,
    data_json TEXT,
    at_ms INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS risk_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    from_state TEXT NOT NULL,
    to_state TEXT NOT NULL,
    reason TEXT NOT NULL,
    at_ms INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_opps_detected ON opportunities(detected_at_ms);
CREATE INDEX IF NOT EXISTS idx_opps_pair ON opportunities(pair_id);
CREATE INDEX IF NOT EXISTS idx_positions_open ON positions(is_open);
CREATE INDEX IF NOT EXISTS idx_pairs_kalshi ON matched_pairs(kalshi_contract_id);
CREATE INDEX IF NOT EXISTS idx_pairs_poly ON matched_pairs(polymarket_contract_id);
CREATE INDEX IF NOT EXISTS idx_audit_type ON audit_log(event_type);
"""


class Database:
    """Async SQLite database for ARBX."""

    def __init__(self, config: StorageConfig) -> None:
        self.config = config
        self._db: Optional[aiosqlite.Connection] = None
        self._path = config.db_path

    async def connect(self) -> None:
        Path(self._path).parent.mkdir(parents=True, exist_ok=True)
        self._db = await aiosqlite.connect(self._path)
        self._db.row_factory = aiosqlite.Row
        await self._db.executescript(SCHEMA)
        await self._db.commit()
        log.info("database_connected", extra={"path": self._path})

    async def close(self) -> None:
        if self._db:
            await self._db.close()
            self._db = None

    async def save_opportunity(self, opp: ArbOpportunity) -> None:
        assert self._db
        await self._db.execute(
            """
            INSERT OR REPLACE INTO opportunities
            (id, pair_id, strategy, net_edge_bps, expected_value,
             fill_probability, match_confidence, opportunity_class,
             ranking_score, event_description, market_description,
             detected_at_ms, data_json)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                opp.opportunity_id,
                opp.pair_id,
                opp.strategy.value,
                opp.net_edge_bps,
                opp.expected_value,
                opp.fill_probability,
                opp.match_confidence,
                opp.opportunity_class.value,
                opp.ranking_score,
                opp.event_description,
                opp.market_description,
                opp.detected_at_ms,
                orjson.dumps(opp.model_dump()).decode(),
            ),
        )
        await self._db.commit()

    async def save_position(self, pos: ArbPosition) -> None:
        assert self._db
        await self._db.execute(
            """
            INSERT OR REPLACE INTO positions
            (id, opportunity_id, pair_id, strategy, is_fully_hedged,
             realized_pnl, total_fees, entry_edge_bps, is_open,
             opened_at_ms, closed_at_ms, event_description, data_json)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                pos.position_id,
                pos.opportunity_id,
                pos.pair_id,
                pos.strategy.value,
                int(pos.is_fully_hedged),
                float(pos.realized_pnl),
                float(pos.total_fees),
                float(pos.entry_edge_bps),
                int(pos.is_open),
                pos.opened_at_ms,
                pos.closed_at_ms,
                pos.event_description,
                orjson.dumps(pos.model_dump()).decode(),
            ),
        )
        await self._db.commit()

    async def save_pair(self, pair: MatchedPair) -> None:
        assert self._db
        await self._db.execute(
            """
            INSERT OR REPLACE INTO matched_pairs
            (id, kalshi_contract_id, polymarket_contract_id, confidence_score,
             yes_polarity_aligned, canonical_event_key, canonical_market_key,
             created_at_ms, data_json)
            VALUES (?,?,?,?,?,?,?,?,?)
            """,
            (
                pair.pair_id,
                pair.kalshi_contract_id,
                pair.polymarket_contract_id,
                pair.confidence.score,
                int(pair.yes_polarity_aligned),
                pair.canonical_event_key,
                pair.canonical_market_key,
                pair.created_at_ms,
                orjson.dumps(pair.model_dump()).decode(),
            ),
        )
        await self._db.commit()

    async def audit(
        self,
        event_type: str,
        entity_id: Optional[str] = None,
        data: Optional[dict] = None,
    ) -> None:
        assert self._db
        await self._db.execute(
            "INSERT INTO audit_log (event_type, entity_id, data_json, at_ms) VALUES (?,?,?,?)",
            (
                event_type,
                entity_id,
                orjson.dumps(data or {}).decode(),
                int(time.time() * 1000),
            ),
        )
        await self._db.commit()

    async def get_recent_opportunities(
        self,
        limit: int = 100,
        min_edge_bps: float = 0.0,
    ) -> list[dict]:
        assert self._db
        async with self._db.execute(
            """
            SELECT * FROM opportunities
            WHERE net_edge_bps >= ?
            ORDER BY detected_at_ms DESC
            LIMIT ?
            """,
            (min_edge_bps, limit),
        ) as cursor:
            rows = await cursor.fetchall()
            return [dict(r) for r in rows]

    async def get_open_positions(self) -> list[dict]:
        assert self._db
        async with self._db.execute(
            "SELECT * FROM positions WHERE is_open = 1 ORDER BY opened_at_ms DESC"
        ) as cursor:
            rows = await cursor.fetchall()
            return [dict(r) for r in rows]


class SnapshotWriter:
    """Writes market snapshots as JSONL for replay/research."""

    def __init__(self, config: StorageConfig) -> None:
        self.config = config
        self._file = None
        self._path: Optional[Path] = None

    def open(self, filename: Optional[str] = None) -> None:
        snap_dir = Path(self.config.snapshot_dir)
        snap_dir.mkdir(parents=True, exist_ok=True)

        if filename is None:
            ts = int(time.time())
            filename = f"snapshot_{ts}.jsonl"

        self._path = snap_dir / filename
        self._file = open(self._path, "a", encoding="utf-8")
        log.info("snapshot_writer_opened", extra={"path": str(self._path)})

    def write(self, record: dict) -> None:
        if self._file:
            self._file.write(orjson.dumps(record).decode() + "\n")

    def flush(self) -> None:
        if self._file:
            self._file.flush()

    def close(self) -> None:
        if self._file:
            self._file.close()
            self._file = None
            log.info("snapshot_writer_closed", extra={"path": str(self._path)})

    def __enter__(self) -> "SnapshotWriter":
        self.open()
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()
