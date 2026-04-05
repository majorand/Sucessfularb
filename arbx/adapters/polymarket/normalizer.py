"""
Polymarket → Canonical normalization layer.

Polymarket market structure:
  - Market: represents a question (e.g., "Will Lakers beat Celtics?")
    Has a condition_id, question, description, tags
  - Tokens: each market has YES and NO tokens (ERC-1155 on Polygon)
    Each token has a unique token_id
  - Prices: USDC probabilities in [0, 1]

NORMALIZATION DECISIONS (documented assumptions):
  1. Sport detection: Using tag slugs ("nba", "nfl", etc.) as primary signal,
     with title/description keyword fallback.
  2. Team extraction: Polymarket titles are natural language questions.
     We use regex + alias database to extract team names.
  3. Market type inference: Pattern matching on question text.
  4. YES outcome: The outcome described in the question title.
     E.g., "Will the Lakers win?" → YES = Lakers win
  5. Event date: Extracted from market.end_date_iso or metadata.
  6. Settlement basis: Usually "final" for Polymarket sports markets.
     Some markets specify regulation/OT; extracted via keyword parsing.
  7. Liquidity: Polymarket reports liquidity in USDC.
"""

from __future__ import annotations

import logging
import re
import time
from datetime import datetime
from typing import Any, Optional

from arbx.core.constants import (
    SPORT_NBA,
    SPORT_NFL,
    SPORT_MLB,
    SPORT_NHL,
    SPORT_NCAAB,
    SPORT_NCAAF,
    VENUE_POLYMARKET,
)
from arbx.core.models import (
    CanonicalContract,
    ContractStatus,
    MarketType,
    OrderBook,
    PriceLevel,
    Side,
    Sport,
)
from arbx.core.types import (
    CanonicalEventKey,
    CanonicalMarketKey,
    ContractPrice,
    MilliTimestamp,
    VenueContractId,
    VenueMarketId,
)
from arbx.matching.aliases import TeamAliasDB

log = logging.getLogger(__name__)


# Tag slug → sport mapping for Polymarket
TAG_SPORT_MAP: dict[str, str] = {
    "nba": SPORT_NBA,
    "nfl": SPORT_NFL,
    "mlb": SPORT_MLB,
    "nhl": SPORT_NHL,
    "ncaab": SPORT_NCAAB,
    "ncaaf": SPORT_NCAAF,
    "college-basketball": SPORT_NCAAB,
    "college-football": SPORT_NCAAF,
    "basketball": SPORT_NBA,
    "football": SPORT_NFL,
    "baseball": SPORT_MLB,
    "hockey": SPORT_NHL,
}

SPORT_LEAGUE_MAP: dict[str, str] = {
    SPORT_NBA: "NBA",
    SPORT_NFL: "NFL",
    SPORT_MLB: "MLB",
    SPORT_NHL: "NHL",
    SPORT_NCAAB: "NCAAB",
    SPORT_NCAAF: "NCAAF",
}

# Patterns for market type inference
_VS_PATTERN = re.compile(
    r"will\s+(?:the\s+)?(.+?)\s+(?:beat|defeat|vs\.?|win\s+against)\s+(?:the\s+)?(.+?)[\?]?",
    re.I,
)
_WIN_PATTERN = re.compile(r"will\s+(?:the\s+)?(.+?)\s+win\b", re.I)
_COVER_PATTERN = re.compile(r"cover|spread|ats|handicap", re.I)
_TOTAL_PATTERN = re.compile(r"(?:over|under|total)\s+(\d+\.?\d*)", re.I)
_SERIES_PATTERN = re.compile(r"series|advance|championship|title|finals|super\s*bowl", re.I)


class PolymarketNormalizer:
    """Converts raw Polymarket API responses into CanonicalContract objects."""

    def __init__(self, alias_db: Optional[TeamAliasDB] = None) -> None:
        self.alias_db = alias_db or TeamAliasDB()

    def normalize_market(
        self,
        market: dict[str, Any],
        token_side: str = "YES",  # Which token we are normalizing
        orderbook: Optional[dict[str, Any]] = None,
    ) -> Optional[CanonicalContract]:
        """
        Normalize one Polymarket market to a CanonicalContract.
        token_side: "YES" or "NO" determines which token we track.
        """
        try:
            return self._normalize(market, token_side, orderbook)
        except Exception as e:
            log.warning(
                "polymarket_normalize_failed",
                extra={
                    "market_id": market.get("condition_id", "?"),
                    "error": str(e),
                },
            )
            return None

    def normalize_both_tokens(
        self,
        market: dict[str, Any],
        orderbook: Optional[dict[str, Any]] = None,
    ) -> list[CanonicalContract]:
        """Return both YES and NO token contracts."""
        results = []
        for side in ("YES", "NO"):
            c = self.normalize_market(market, side, orderbook)
            if c:
                results.append(c)
        return results

    def _normalize(
        self,
        market: dict[str, Any],
        token_side: str,
        orderbook: Optional[dict[str, Any]],
    ) -> Optional[CanonicalContract]:
        question = market.get("question", "") or market.get("title", "")
        description = market.get("description", "") or ""
        condition_id = market.get("condition_id", "") or market.get("id", "")
        tags = market.get("tags", []) or []

        if not question or not condition_id:
            return None

        # Detect sport
        sport_str = self._detect_sport(tags, question, description)
        if not sport_str:
            return None  # Skip non-sports

        try:
            sport = Sport(sport_str)
        except ValueError:
            sport = Sport.OTHER

        league = SPORT_LEAGUE_MAP.get(sport_str, sport_str.upper())

        # Market type and teams
        market_type = self._infer_market_type(question, description)
        home_team, away_team = self._extract_teams(question, sport_str)

        # Line value
        line_value = self._extract_line(question, description, market_type)

        # Event date
        event_date = self._parse_event_date(market)

        # Token/price info
        tokens = market.get("tokens", []) or market.get("outcomes", [])
        token_id, best_bid, best_ask, volume = self._get_token_info(
            tokens, token_side, market, orderbook
        )

        if not token_id:
            # Fallback: use condition_id + side suffix
            token_id = f"{condition_id}_{token_side}"

        # Market status
        active = market.get("active", True)
        closed = market.get("closed", False)
        if closed:
            status = ContractStatus.SETTLED
        elif not active:
            status = ContractStatus.CLOSED
        else:
            status = ContractStatus.ACTIVE

        # Settlement basis
        resolution_basis = self._infer_resolution_basis(question, description)

        # Settlement timestamp
        settle_ts = self._parse_settle_time(market.get("end_date_iso"))

        # Liquidity
        liquidity = float(market.get("liquidity", 0) or 0)

        # Build order book
        side_enum = Side.YES if token_side == "YES" else Side.NO
        book = self._build_orderbook(token_id, best_bid, best_ask, orderbook, token_side)

        # Volume
        volume_24h = float(market.get("volume_24hr", 0) or 0)

        # Canonical keys
        event_key = self._build_event_key(sport, league, event_date, home_team, away_team)
        market_key = self._build_market_key(event_key, market_type, line_value, side_enum)

        return CanonicalContract(
            venue=VENUE_POLYMARKET,
            venue_market_id=VenueMarketId(condition_id),
            venue_contract_id=VenueContractId(token_id),
            sport=sport,
            league=league,
            event_date=event_date,
            home_team=home_team,
            away_team=away_team,
            market_type=market_type,
            line_value=line_value,
            side=side_enum,
            outcome_description=question,
            resolution_basis=resolution_basis,
            settlement_timestamp_ms=settle_ts,
            status=status,
            book=book,
            volume_24h=volume_24h,
            open_interest=liquidity,
            canonical_event_key=event_key,
            canonical_market_key=market_key,
            ingested_at_ms=MilliTimestamp(int(time.time() * 1000)),
        )

    def _detect_sport(
        self,
        tags: list[Any],
        question: str,
        description: str,
    ) -> Optional[str]:
        # Check tags first (most reliable)
        for tag in tags:
            tag_slug = (
                tag.get("slug", "")
                if isinstance(tag, dict)
                else str(tag)
            ).lower()
            if tag_slug in TAG_SPORT_MAP:
                return TAG_SPORT_MAP[tag_slug]

        # Keyword fallback
        combined = f"{question} {description}".lower()
        for keyword, sport in [
            ("nba", SPORT_NBA), ("nfl", SPORT_NFL), ("mlb", SPORT_MLB),
            ("nhl", SPORT_NHL), ("ncaab", SPORT_NCAAB), ("ncaaf", SPORT_NCAAF),
            ("basketball", SPORT_NBA), ("football", SPORT_NFL),
            ("baseball", SPORT_MLB), ("hockey", SPORT_NHL),
        ]:
            if keyword in combined:
                return sport
        return None

    def _infer_market_type(self, question: str, description: str) -> MarketType:
        combined = f"{question} {description}".lower()
        if re.search(_COVER_PATTERN.pattern, combined):
            return MarketType.SPREAD
        if re.search(_TOTAL_PATTERN.pattern, combined):
            return MarketType.TOTAL
        if re.search(_SERIES_PATTERN.pattern, combined):
            return MarketType.SERIES
        if re.search(r"prop|player|score\s+\d+|first\s+to", combined):
            return MarketType.PLAYER_PROP
        return MarketType.MONEYLINE

    def _extract_teams(
        self,
        question: str,
        sport: str,
    ) -> tuple[str, str]:
        # Pattern: "Will Team A beat Team B?"
        m = _VS_PATTERN.match(question)
        if m:
            team_a = self.alias_db.resolve(m.group(1).strip(), sport)
            team_b = self.alias_db.resolve(m.group(2).strip(), sport)
            return team_b, team_a  # (home, away) by convention

        # Pattern: "Will the Lakers win?"  (only one team)
        m = _WIN_PATTERN.match(question)
        if m:
            team = self.alias_db.resolve(m.group(1).strip(), sport)
            return team, "OPPONENT"

        # Generic "Team A vs Team B" in title
        vs_m = re.search(r"(.+?)\s+vs\.?\s+(.+?)(?:\s*\?|$)", question, re.I)
        if vs_m:
            team_a = self.alias_db.resolve(vs_m.group(1).strip(), sport)
            team_b = self.alias_db.resolve(vs_m.group(2).strip(), sport)
            return team_b, team_a

        return "UNKNOWN", "UNKNOWN"

    def _extract_line(
        self,
        question: str,
        description: str,
        market_type: MarketType,
    ) -> Optional[float]:
        if market_type not in (MarketType.SPREAD, MarketType.TOTAL):
            return None
        combined = f"{question} {description}"
        m = re.search(r"([+-]?\d+\.?\d*)", combined)
        if m:
            try:
                return float(m.group(1))
            except ValueError:
                pass
        return None

    def _get_token_info(
        self,
        tokens: list[Any],
        token_side: str,
        market: dict[str, Any],
        orderbook: Optional[dict[str, Any]],
    ) -> tuple[str, Optional[float], Optional[float], float]:
        """Extract token_id, best_bid, best_ask, volume for the given side."""
        token_id = ""
        best_bid = None
        best_ask = None
        volume = 0.0

        for tok in tokens:
            if not isinstance(tok, dict):
                continue
            outcome = (tok.get("outcome") or tok.get("name") or "").upper()
            if outcome == token_side:
                token_id = str(tok.get("token_id", "") or tok.get("id", ""))
                best_bid = tok.get("price")  # Polymarket mid price
                volume = float(tok.get("volume", 0) or 0)

                # Try to get bid/ask from prices if available
                price_data = tok.get("price_data") or {}
                if price_data:
                    best_bid = float(price_data.get("bid", best_bid or 0))
                    best_ask = float(price_data.get("ask", best_bid or 0))
                break

        # If we got a single mid price, use it for both (symmetric spread estimate)
        if best_bid is not None and best_ask is None:
            best_ask = best_bid

        return token_id, best_bid, best_ask, volume

    def _build_orderbook(
        self,
        token_id: str,
        best_bid: Optional[float],
        best_ask: Optional[float],
        raw_book: Optional[dict[str, Any]],
        token_side: str,
    ) -> OrderBook:
        bids: list[PriceLevel] = []
        asks: list[PriceLevel] = []

        if raw_book:
            # Polymarket orderbook format:
            # {"bids": [{"price": "0.52", "size": "150"}, ...],
            #  "asks": [{"price": "0.54", "size": "100"}, ...]}
            for level in sorted(
                raw_book.get("bids", []),
                key=lambda x: -float(x.get("price", 0)),
            ):
                p = float(level.get("price", 0))
                s = float(level.get("size", 0))
                if 0 < p < 1 and s > 0:
                    bids.append(PriceLevel(price=ContractPrice(p), size=s))

            for level in sorted(
                raw_book.get("asks", []),
                key=lambda x: float(x.get("price", 0)),
            ):
                p = float(level.get("price", 0))
                s = float(level.get("size", 0))
                if 0 < p < 1 and s > 0:
                    asks.append(PriceLevel(price=ContractPrice(p), size=s))
        else:
            if best_bid and 0 < best_bid < 1:
                bids.append(PriceLevel(price=ContractPrice(best_bid), size=1.0))
            if best_ask and 0 < best_ask < 1:
                asks.append(PriceLevel(price=ContractPrice(best_ask), size=1.0))

        return OrderBook(
            venue=VENUE_POLYMARKET,
            contract_id=VenueContractId(token_id),
            bids=bids,
            asks=asks,
            last_update_ms=MilliTimestamp(int(time.time() * 1000)),
        )

    def _parse_event_date(self, market: dict[str, Any]) -> str:
        """Extract YYYY-MM-DD event date from market metadata."""
        # Try several fields
        for field in ("end_date_iso", "game_start_time", "start_date_iso"):
            raw = market.get(field)
            if raw:
                try:
                    dt = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
                    return dt.strftime("%Y-%m-%d")
                except Exception:
                    pass

        # Try to extract from description
        desc = market.get("description", "") or ""
        m = re.search(r"(\d{4}-\d{2}-\d{2})", desc)
        if m:
            return m.group(1)

        return "1970-01-01"

    def _parse_settle_time(self, ts_str: Optional[str]) -> Optional[MilliTimestamp]:
        if not ts_str:
            return None
        try:
            dt = datetime.fromisoformat(str(ts_str).replace("Z", "+00:00"))
            return MilliTimestamp(int(dt.timestamp() * 1000))
        except Exception:
            return None

    def _infer_resolution_basis(self, question: str, description: str) -> str:
        combined = f"{question} {description}".lower()
        if "regulation" in combined:
            return "regulation"
        if "overtime" in combined or "including ot" in combined:
            return "includes_ot"
        return "final"

    def _build_event_key(
        self,
        sport: Sport,
        league: str,
        event_date: str,
        home_team: str,
        away_team: str,
    ) -> CanonicalEventKey:
        h = re.sub(r"[^a-z0-9]", "_", (home_team or "").lower())
        a = re.sub(r"[^a-z0-9]", "_", (away_team or "").lower())
        return CanonicalEventKey(f"{league.lower()}:{event_date}:{a}_vs_{h}")

    def _build_market_key(
        self,
        event_key: CanonicalEventKey,
        market_type: MarketType,
        line_value: Optional[float],
        side: Side,
    ) -> CanonicalMarketKey:
        line_str = f"_{line_value:+.1f}" if line_value is not None else ""
        return CanonicalMarketKey(f"{event_key}:{market_type.value}{line_str}:{side.value}")
