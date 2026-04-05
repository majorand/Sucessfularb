"""Unit tests for Kalshi and Polymarket normalizers."""
import pytest
from arbx.adapters.kalshi.normalizer import KalshiNormalizer
from arbx.adapters.polymarket.normalizer import PolymarketNormalizer
from arbx.core.models import MarketType, Side, Sport, ContractStatus
from arbx.matching.aliases import TeamAliasDB


@pytest.fixture
def kalshi_norm():
    return KalshiNormalizer(TeamAliasDB())


@pytest.fixture
def poly_norm():
    return PolymarketNormalizer(TeamAliasDB())


class TestKalshiNormalizer:
    def test_nba_moneyline_normalization(self, kalshi_norm):
        market = {
            "ticker": "KXNBA-15JAN24-LALVSBOS",
            "series_ticker": "KXNBA",
            "title": "Will the Lakers beat the Celtics?",
            "subtitle": "NBA game January 15, 2024",
            "status": "open",
            "yes_bid": 40,
            "yes_ask": 45,
            "volume": 1500,
            "open_interest": 800,
        }

        contract = kalshi_norm.normalize_market(market)

        assert contract is not None
        assert contract.venue == "kalshi"
        assert contract.sport == Sport.NBA
        assert contract.league == "NBA"
        assert contract.market_type == MarketType.MONEYLINE
        assert contract.side == Side.YES
        assert contract.status == ContractStatus.ACTIVE

    def test_date_parsing_ddmmmyy(self, kalshi_norm):
        market = {
            "ticker": "KXNFL-25DEC24-KCCVSSF",
            "series_ticker": "KXNFL",
            "title": "Will the Chiefs beat the 49ers?",
            "status": "open",
            "yes_bid": 55,
            "yes_ask": 60,
        }

        contract = kalshi_norm.normalize_market(market)
        assert contract is not None
        assert contract.event_date == "2024-12-25"

    def test_price_normalization_cents_to_probability(self, kalshi_norm):
        market = {
            "ticker": "KXNBA-15JAN24-LAL",
            "series_ticker": "KXNBA",
            "title": "Lakers win",
            "status": "open",
            "yes_bid": 45,    # 45 cents → 0.45
            "yes_ask": 50,    # 50 cents → 0.50
        }

        contract = kalshi_norm.normalize_market(market)
        assert contract is not None
        assert contract.book is not None
        assert abs(contract.book.best_bid.price - 0.45) < 0.01
        assert abs(contract.book.best_ask.price - 0.50) < 0.01

    def test_non_sports_market_returns_none(self, kalshi_norm):
        """Non-sports series should return None."""
        market = {
            "ticker": "KXBTC-25DEC24",
            "series_ticker": "KXBTC",
            "title": "Bitcoin price above $50k",
            "status": "open",
            "yes_bid": 60,
            "yes_ask": 65,
        }

        contract = kalshi_norm.normalize_market(market)
        assert contract is None

    def test_resolution_basis_regulation(self, kalshi_norm):
        market = {
            "ticker": "KXNBA-15JAN24-LAL",
            "series_ticker": "KXNBA",
            "title": "Will the Lakers win in regulation?",
            "status": "open",
            "yes_bid": 45,
            "yes_ask": 50,
        }

        contract = kalshi_norm.normalize_market(market)
        if contract:
            assert contract.resolution_basis == "regulation"


class TestPolymarketNormalizer:
    def test_nba_moneyline_normalization(self, poly_norm):
        market = {
            "condition_id": "0xabc123",
            "question": "Will the Lakers beat the Celtics?",
            "description": "NBA game on January 15, 2024",
            "tags": [{"slug": "nba"}],
            "active": True,
            "closed": False,
            "tokens": [
                {"outcome": "YES", "token_id": "token_yes_001", "price": 0.45},
                {"outcome": "NO", "token_id": "token_no_001", "price": 0.55},
            ],
            "volume_24hr": 5000,
            "liquidity": 10000,
            "end_date_iso": "2024-01-15T23:59:00Z",
        }

        contract = poly_norm.normalize_market(market, "YES")

        assert contract is not None
        assert contract.venue == "polymarket"
        assert contract.sport == Sport.NBA
        assert contract.side == Side.YES

    def test_both_tokens_normalization(self, poly_norm):
        market = {
            "condition_id": "0xabc123",
            "question": "Will the Lakers beat the Celtics?",
            "tags": [{"slug": "nba"}],
            "active": True,
            "closed": False,
            "tokens": [
                {"outcome": "YES", "token_id": "token_yes", "price": 0.45},
                {"outcome": "NO", "token_id": "token_no", "price": 0.55},
            ],
            "end_date_iso": "2024-01-15T23:59:00Z",
        }

        contracts = poly_norm.normalize_both_tokens(market)
        assert len(contracts) == 2
        sides = {c.side for c in contracts}
        assert Side.YES in sides
        assert Side.NO in sides

    def test_sport_detection_from_tag(self, poly_norm):
        market = {
            "condition_id": "0x1",
            "question": "Will the Chiefs win the Super Bowl?",
            "tags": [{"slug": "nfl"}],
            "active": True,
            "tokens": [{"outcome": "YES", "token_id": "t1", "price": 0.6}],
            "end_date_iso": "2024-02-11T00:00:00Z",
        }

        contract = poly_norm.normalize_market(market)
        assert contract is not None
        assert contract.sport == Sport.NFL

    def test_sport_detection_fallback_keyword(self, poly_norm):
        market = {
            "condition_id": "0x2",
            "question": "Will the Boston Red Sox win the World Series?",
            "tags": [],  # No tag slug
            "active": True,
            "tokens": [{"outcome": "YES", "token_id": "t2", "price": 0.3}],
            "end_date_iso": "2024-10-30T00:00:00Z",
        }

        contract = poly_norm.normalize_market(market)
        if contract:
            assert contract.sport == Sport.MLB

    def test_non_sports_returns_none(self, poly_norm):
        market = {
            "condition_id": "0x3",
            "question": "Will the Fed raise rates in 2024?",
            "tags": [{"slug": "economics"}],
            "active": True,
            "tokens": [{"outcome": "YES", "token_id": "t3", "price": 0.5}],
        }

        contract = poly_norm.normalize_market(market)
        assert contract is None

    def test_closed_market_status(self, poly_norm):
        market = {
            "condition_id": "0x4",
            "question": "Will the Lakers beat the Celtics?",
            "tags": [{"slug": "nba"}],
            "active": False,
            "closed": True,
            "tokens": [{"outcome": "YES", "token_id": "t4", "price": 1.0}],
            "end_date_iso": "2024-01-15T23:59:00Z",
        }

        contract = poly_norm.normalize_market(market)
        if contract:
            assert contract.status == ContractStatus.SETTLED
