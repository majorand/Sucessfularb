"""
Kalshi → Canonical normalization layer.

Kalshi market structure:
  - Series: a category (e.g., "KXNBA" = NBA moneyline markets)
  - Market: a specific event market (e.g., "KXNBA-23DEC25-LAL")
  - Contract: a single yes/no binary within a market
    Kalshi is unique in that a single market may have only one contract
    (binary yes/no) or multiple contracts (e.g., "which team wins by X points")

NORMALIZATION DECISIONS (documented assumptions):
  1. Team name extraction: Kalshi tickers use abbreviations (e.g., LAL, BOS).
     We map these to canonical full names via the alias database.
  2. Date parsing: Kalshi uses DDMMMYY format in tickers (e.g., 23DEC25).
     We parse this to ISO YYYY-MM-DD in UTC.
  3. Market type inference: Derived from series category and title keywords.
  4. YES outcome: Always maps to the affirmative outcome described in the title.
     For moneyline: YES = team wins.
  5. Line values: Spread and total lines extracted from title via regex.
  6. Settlement basis: Assumed "final" unless "regulation" keyword present.
"""

from __future__ import annotations

import logging
import re
import time
from datetime import datetime, timezone
from typing import Any, Optional

from arbx.core.constants import (
    MARKET_MONEYLINE,
    MARKET_SPREAD,
    MARKET_TOTAL,
    SIDE_YES,
    SIDE_NO,
    SPORT_NBA,
    SPORT_NFL,
    SPORT_MLB,
    SPORT_NHL,
    SPORT_NCAAB,
    SPORT_NCAAF,
    VENUE_KALSHI,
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

# Kalshi series ticker → sport mapping
# ASSUMPTION: These are the known sports series tickers as of 2024.
# New series may require updates.
SERIES_SPORT_MAP: dict[str, str] = {
    "KXNBA": SPORT_NBA,
    "KXNFL": SPORT_NFL,
    "KXMLB": SPORT_MLB,
    "KXNHL": SPORT_NHL,
    "KXNCAAB": SPORT_NCAAB,
    "KXNCAAF": SPORT_NCAAF,
}

SPORT_LEAGUE_MAP: dict[str, str] = {
    SPORT_NBA: "NBA",
    SPORT_NFL: "NFL",
    SPORT_MLB: "MLB",
    SPORT_NHL: "NHL",
    SPORT_NCAAB: "NCAAB",
    SPORT_NCAAF: "NCAAF",
}

# DDMMMYY → datetime parser
_TICKER_DATE_RE = re.compile(r"(\d{2})([A-Z]{3})(\d{2})$")
_MONTH_MAP = {
    "JAN": 1, "FEB": 2, "MAR": 3, "APR": 4, "MAY": 5, "JUN": 6,
    "JUL": 7, "AUG": 8, "SEP": 9, "OCT": 10, "NOV": 11, "DEC": 12,
}

# Market type keyword patterns
_SPREAD_RE = re.compile(r"[+-]?\d+\.?\d*\s*(?:point|pt|pts|spread|-?\d+\.5)", re.I)
_TOTAL_RE = re.compile(r"(?:over|under|o/u|total)\s*\d+", re.I)
_SERIES_WINNER_RE = re.compile(r"series|advance|finals|championship|win\s+series", re.I)


class KalshiNormalizer:
    """Converts raw Kalshi API responses into CanonicalContract objects."""

    def __init__(self, alias_db: Optional[TeamAliasDB] = None) -> None:
        self.alias_db = alias_db or TeamAliasDB()

    def normalize_market(
        self,
        market: dict[str, Any],
        orderbook: Optional[dict[str, Any]] = None,
    ) -> Optional[CanonicalContract]:
        """
        Convert a Kalshi market dict to a CanonicalContract.
        Returns None if the market cannot be normalized (e.g., non-sports).
        """
        try:
            return self._normalize(market, orderbook)
        except Exception as e:
            log.warning(
                "kalshi_normalize_failed",
                extra={"ticker": market.get("ticker", "?"), "error": str(e)},
            )
            return None

    def _normalize(
        self,
        market: dict[str, Any],
        orderbook: Optional[dict[str, Any]],
    ) -> Optional[CanonicalContract]:
        ticker = market.get("ticker", "")
        series_ticker = market.get("series_ticker", "")

        # Determine sport from series ticker
        sport_str = self._infer_sport(series_ticker, ticker)
        if not sport_str:
            return None  # Non-sports market

        try:
            sport = Sport(sport_str)
        except ValueError:
            sport = Sport.OTHER

        league = SPORT_LEAGUE_MAP.get(sport_str, sport_str.upper())

        # Parse event date from ticker
        event_date = self._parse_date(ticker)

        # Extract teams
        title = market.get("title", "")
        subtitle = market.get("subtitle", "")
        home_team, away_team = self._extract_teams(ticker, title, sport_str)

        # Determine market type
        market_type = self._infer_market_type(title, subtitle, market)

        # Line value (spread/total)
        line_value = self._extract_line(title, subtitle, market_type)

        # Contract status
        status_str = market.get("status", "open").lower()
        status_map = {
            "open": ContractStatus.ACTIVE,
            "closed": ContractStatus.CLOSED,
            "settled": ContractStatus.SETTLED,
            "halted": ContractStatus.HALTED,
        }
        status = status_map.get(status_str, ContractStatus.UNKNOWN)

        # Prices from market data
        # Kalshi: yes_bid, yes_ask are in cents (0-99)
        yes_bid_cents = market.get("yes_bid", 0) or 0
        yes_ask_cents = market.get("yes_ask", 100) or 100
        last_price_cents = market.get("last_price", None)
        volume = float(market.get("volume", 0) or 0)
        open_interest = float(market.get("open_interest", 0) or 0)

        # Build order book
        book = self._build_orderbook(ticker, yes_bid_cents, yes_ask_cents, orderbook)

        # Settlement timing
        settle_ts = self._parse_settle_time(market.get("close_time") or market.get("expiration_time"))

        # Resolution basis
        resolution_basis = self._infer_resolution_basis(title, subtitle)

        # Canonical keys
        event_key = self._build_event_key(sport, league, event_date, home_team, away_team)
        market_key = self._build_market_key(event_key, market_type, line_value, Side.YES)

        contract = CanonicalContract(
            venue=VENUE_KALSHI,
            venue_market_id=VenueMarketId(ticker),
            venue_contract_id=VenueContractId(ticker),  # For Kalshi, market == contract for binary
            sport=sport,
            league=league,
            event_date=event_date,
            home_team=home_team,
            away_team=away_team,
            market_type=market_type,
            line_value=line_value,
            side=Side.YES,
            outcome_description=title,
            resolution_basis=resolution_basis,
            settlement_timestamp_ms=settle_ts,
            status=status,
            book=book,
            last_trade_price=(
                ContractPrice(last_price_cents / 100.0)
                if last_price_cents is not None else None
            ),
            volume_24h=volume,
            open_interest=open_interest,
            canonical_event_key=event_key,
            canonical_market_key=market_key,
            ingested_at_ms=MilliTimestamp(int(time.time() * 1000)),
        )
        return contract

    def _infer_sport(self, series_ticker: str, ticker: str) -> Optional[str]:
        for prefix, sport in SERIES_SPORT_MAP.items():
            if series_ticker.startswith(prefix) or ticker.startswith(prefix):
                return sport
        return None

    def _parse_date(self, ticker: str) -> str:
        """Extract YYYY-MM-DD from Kalshi ticker (e.g., KXNBA-23DEC25-LAL → 2025-12-23)."""
        # Try to find date pattern in ticker parts
        parts = ticker.split("-")
        for part in parts:
            m = _TICKER_DATE_RE.match(part)
            if m:
                day, mon, yr = m.groups()
                month_num = _MONTH_MAP.get(mon.upper(), 1)
                year = 2000 + int(yr)
                return f"{year:04d}-{month_num:02d}-{int(day):02d}"
        return "1970-01-01"  # Unknown date fallback

    def _extract_teams(
        self,
        ticker: str,
        title: str,
        sport: str,
    ) -> tuple[str, str]:
        """
        Extract home and away teams from ticker/title.
        Uses alias database to canonicalize abbreviations.
        """
        # Team abbrevs often appear after the date in Kalshi tickers
        # e.g., KXNBA-23DEC25-LALVSBOS → LAL vs BOS
        parts = ticker.split("-")
        for part in parts:
            if "VS" in part.upper():
                teams = part.upper().split("VS")
                if len(teams) == 2:
                    away = self.alias_db.resolve(teams[0].strip(), sport)
                    home = self.alias_db.resolve(teams[1].strip(), sport)
                    return home, away

        # Fall back to title parsing: "Lakers vs Celtics"
        vs_match = re.search(
            r"^(.+?)\s+(?:vs\.?|at|@)\s+(.+?)(?:\s+[-–]|$)",
            title,
            re.I,
        )
        if vs_match:
            team_a = self.alias_db.resolve(vs_match.group(1).strip(), sport)
            team_b = self.alias_db.resolve(vs_match.group(2).strip(), sport)
            return team_b, team_a  # convention: (home, away)

        return "UNKNOWN", "UNKNOWN"

    def _infer_market_type(
        self,
        title: str,
        subtitle: str,
        market: dict[str, Any],
    ) -> MarketType:
        combined = f"{title} {subtitle}".lower()

        if re.search(r"spread|against\s+the\s+spread|ats|\+\d|\-\d", combined):
            return MarketType.SPREAD
        if re.search(r"over|under|total\s+points|o/u", combined):
            return MarketType.TOTAL
        if re.search(_SERIES_WINNER_RE.pattern, combined):
            return MarketType.SERIES
        if re.search(r"win|defeat|beat|moneyline", combined):
            return MarketType.MONEYLINE
        if re.search(r"player|score|points|rebounds|assists", combined):
            return MarketType.PLAYER_PROP

        # Default for game-winner markets
        return MarketType.MONEYLINE

    def _extract_line(
        self,
        title: str,
        subtitle: str,
        market_type: MarketType,
    ) -> Optional[float]:
        if market_type not in (MarketType.SPREAD, MarketType.TOTAL):
            return None

        combined = f"{title} {subtitle}"
        # Look for number patterns like +7.5, -3, 221.5, o221.5
        match = re.search(r"([+-]?\d+\.?\d*)", combined)
        if match:
            try:
                return float(match.group(1))
            except ValueError:
                pass
        return None

    def _build_orderbook(
        self,
        ticker: str,
        yes_bid_cents: int,
        yes_ask_cents: int,
        raw_book: Optional[dict[str, Any]],
    ) -> OrderBook:
        """
        Build OrderBook from Kalshi data.
        Kalshi prices are in cents (0-100).
        Best bid/ask from market; full depth from orderbook endpoint.
        """
        bids: list[PriceLevel] = []
        asks: list[PriceLevel] = []

        if raw_book:
            # Kalshi orderbook format: {"yes": [[price_cents, size], ...], "no": [...]}
            yes_levels = raw_book.get("yes", [])
            no_levels = raw_book.get("no", [])

            # YES bids = yes buy orders
            for price_cents, size in sorted(yes_levels, key=lambda x: -x[0]):
                p = price_cents / 100.0
                if 0 < p < 1:
                    bids.append(PriceLevel(price=ContractPrice(p), size=float(size)))

            # YES asks = 1 - NO bid price
            # NO bids represent YES asks (complementary contract)
            for price_cents, size in sorted(no_levels, key=lambda x: x[0]):
                implied_ask = (100 - price_cents) / 100.0
                if 0 < implied_ask < 1:
                    asks.append(PriceLevel(price=ContractPrice(implied_ask), size=float(size)))
        else:
            # Use best bid/ask only
            if 0 < yes_bid_cents < 100:
                bids.append(PriceLevel(
                    price=ContractPrice(yes_bid_cents / 100.0),
                    size=1.0,  # Unknown depth
                ))
            if 0 < yes_ask_cents < 100:
                asks.append(PriceLevel(
                    price=ContractPrice(yes_ask_cents / 100.0),
                    size=1.0,
                ))

        return OrderBook(
            venue=VENUE_KALSHI,
            contract_id=VenueContractId(ticker),
            bids=bids,
            asks=asks,
            last_update_ms=MilliTimestamp(int(time.time() * 1000)),
        )

    def _parse_settle_time(self, ts_str: Optional[str]) -> Optional[MilliTimestamp]:
        if not ts_str:
            return None
        try:
            dt = datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
            return MilliTimestamp(int(dt.timestamp() * 1000))
        except Exception:
            return None

    def _infer_resolution_basis(self, title: str, subtitle: str) -> str:
        combined = f"{title} {subtitle}".lower()
        if "regulation" in combined:
            return "regulation"
        if "overtime" in combined or "including ot" in combined:
            return "includes_ot"
        return "final"  # Default assumption

    def _build_event_key(
        self,
        sport: Sport,
        league: str,
        event_date: str,
        home_team: str,
        away_team: str,
    ) -> CanonicalEventKey:
        # Normalize team names to ASCII lower for key building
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
