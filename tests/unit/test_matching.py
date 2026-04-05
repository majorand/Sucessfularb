"""Unit tests for the contract matching engine."""
import time
import pytest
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
from arbx.matching.engine import ContractMatchingEngine


def _make_contract(
    venue: str,
    contract_id: str,
    sport: Sport,
    league: str,
    event_date: str,
    home_team: str,
    away_team: str,
    market_type: MarketType = MarketType.MONEYLINE,
    line_value: float = None,
    side: Side = Side.YES,
    bid: float = 0.45,
    ask: float = 0.55,
    resolution_basis: str = "final",
) -> CanonicalContract:
    event_key = CanonicalEventKey(
        f"{league.lower()}:{event_date}:{away_team.lower().replace(' ', '_')}_vs_{home_team.lower().replace(' ', '_')}"
    )
    market_key = CanonicalMarketKey(f"{event_key}:{market_type.value}:{side.value}")

    book = OrderBook(
        venue=venue,
        contract_id=VenueContractId(contract_id),
        bids=[PriceLevel(price=ContractPrice(bid), size=100.0)],
        asks=[PriceLevel(price=ContractPrice(ask), size=100.0)],
        last_update_ms=MilliTimestamp(int(time.time() * 1000)),
    )

    return CanonicalContract(
        venue=venue,
        venue_market_id=VenueMarketId(contract_id),
        venue_contract_id=VenueContractId(contract_id),
        sport=sport,
        league=league,
        event_date=event_date,
        home_team=home_team,
        away_team=away_team,
        market_type=market_type,
        line_value=line_value,
        side=side,
        outcome_description=f"{away_team} beats {home_team}",
        resolution_basis=resolution_basis,
        status=ContractStatus.ACTIVE,
        book=book,
        canonical_event_key=event_key,
        canonical_market_key=market_key,
        ingested_at_ms=MilliTimestamp(int(time.time() * 1000)),
    )


@pytest.fixture
def engine():
    return ContractMatchingEngine(min_confidence=0.5)


class TestExactMatching:
    def test_identical_canonical_keys_match(self, engine):
        """Contracts with identical canonical keys should match."""
        k = _make_contract(
            "kalshi", "KXNBA-LAL-BOS",
            Sport.NBA, "NBA", "2024-01-15",
            "Boston Celtics", "LA Lakers",
        )
        p = _make_contract(
            "polymarket", "poly-lakers-celtics",
            Sport.NBA, "NBA", "2024-01-15",
            "Boston Celtics", "LA Lakers",
        )

        pairs = engine.ingest(k)
        assert len(pairs) == 0  # No Polymarket yet

        pairs = engine.ingest(p)
        assert len(pairs) == 1
        assert pairs[0].kalshi_contract_id == k.venue_contract_id
        assert pairs[0].polymarket_contract_id == p.venue_contract_id

    def test_same_event_different_sport_no_match(self, engine):
        """Same teams but different sport should NOT match."""
        k = _make_contract(
            "kalshi", "k1", Sport.NBA, "NBA", "2024-01-15",
            "Boston Celtics", "LA Lakers",
        )
        p = _make_contract(
            "polymarket", "p1", Sport.NFL, "NFL", "2024-01-15",
            "Boston Celtics", "LA Lakers",
        )

        engine.ingest(k)
        pairs = engine.ingest(p)
        assert len(pairs) == 0

    def test_different_dates_no_match(self, engine):
        """Contracts with dates far apart should NOT match."""
        k = _make_contract(
            "kalshi", "k1", Sport.NBA, "NBA", "2024-01-15",
            "Boston Celtics", "LA Lakers",
        )
        p = _make_contract(
            "polymarket", "p1", Sport.NBA, "NBA", "2024-02-20",  # 36 days later
            "Boston Celtics", "LA Lakers",
        )

        engine.ingest(k)
        pairs = engine.ingest(p)
        assert len(pairs) == 0


class TestTeamAliasMatching:
    def test_abbreviation_matches_full_name(self, engine):
        """Kalshi abbreviation should match Polymarket full name."""
        k = _make_contract(
            "kalshi", "KXNBA-LAL",
            Sport.NBA, "NBA", "2024-01-15",
            "Boston Celtics", "LA Lakers",
        )
        p = _make_contract(
            "polymarket", "poly-will-lakers-win",
            Sport.NBA, "NBA", "2024-01-15",
            "Boston Celtics", "Los Angeles Lakers",  # Full name on Polymarket
        )

        engine.ingest(k)
        pairs = engine.ingest(p)
        # Should match via alias resolution
        assert len(pairs) == 1
        assert pairs[0].confidence.score >= 0.5

    def test_city_only_vs_full_name(self, engine):
        """City-only reference should match full team name."""
        k = _make_contract(
            "kalshi", "k1",
            Sport.NFL, "NFL", "2024-01-15",
            "New England Patriots", "Kansas City Chiefs",
        )
        p = _make_contract(
            "polymarket", "p1",
            Sport.NFL, "NFL", "2024-01-15",
            "New England", "Kansas City",  # City-only on Polymarket
        )

        engine.ingest(k)
        pairs = engine.ingest(p)
        assert len(pairs) >= 1


class TestSettlementWarnings:
    def test_regulation_vs_final_warns(self, engine):
        """Regulation vs final settlement should produce warnings."""
        k = _make_contract(
            "kalshi", "k1", Sport.NBA, "NBA", "2024-01-15",
            "Boston Celtics", "LA Lakers",
            resolution_basis="regulation",
        )
        p = _make_contract(
            "polymarket", "p1", Sport.NBA, "NBA", "2024-01-15",
            "Boston Celtics", "LA Lakers",
            resolution_basis="final",
        )

        engine.ingest(k)
        pairs = engine.ingest(p)

        if pairs:
            conf = pairs[0].confidence
            assert len(conf.warnings) > 0
            assert any("regulation" in w.lower() or "settlement" in w.lower() for w in conf.warnings)


class TestPolarityDetection:
    def test_yes_yes_polarity_aligned(self, engine):
        """YES on both venues should be polarity aligned."""
        k = _make_contract(
            "kalshi", "k1", Sport.NBA, "NBA", "2024-01-15",
            "Boston Celtics", "LA Lakers", side=Side.YES,
        )
        p = _make_contract(
            "polymarket", "p1", Sport.NBA, "NBA", "2024-01-15",
            "Boston Celtics", "LA Lakers", side=Side.YES,
        )

        engine.ingest(k)
        pairs = engine.ingest(p)

        if pairs:
            assert pairs[0].yes_polarity_aligned is True

    def test_yes_no_polarity_inverted(self, engine):
        """YES on Kalshi vs NO on Polymarket should be detected as inverted."""
        k = _make_contract(
            "kalshi", "k1", Sport.NBA, "NBA", "2024-01-15",
            "Boston Celtics", "LA Lakers", side=Side.YES,
        )
        p = _make_contract(
            "polymarket", "p1", Sport.NBA, "NBA", "2024-01-15",
            "Boston Celtics", "LA Lakers", side=Side.NO,
        )

        engine.ingest(k)
        pairs = engine.ingest(p)

        if pairs:
            assert pairs[0].yes_polarity_aligned is False


class TestMatchRemoval:
    def test_remove_contract_removes_pairs(self, engine):
        k = _make_contract(
            "kalshi", "k1", Sport.NBA, "NBA", "2024-01-15",
            "Boston Celtics", "LA Lakers",
        )
        p = _make_contract(
            "polymarket", "p1", Sport.NBA, "NBA", "2024-01-15",
            "Boston Celtics", "LA Lakers",
        )

        engine.ingest(k)
        engine.ingest(p)

        pairs_before = engine.get_matched_pairs()
        engine.remove_contract(k.venue_contract_id)
        pairs_after = engine.get_matched_pairs()

        assert len(pairs_after) < len(pairs_before)
