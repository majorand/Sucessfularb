"""Unit tests for arbitrage strategy math and opportunity detection."""
import time
import pytest
from arbx.core.models import (
    CanonicalContract, ContractStatus, MatchConfidence, MatchedPair,
    MarketType, OrderBook, PriceLevel, Side, Sport, StrategyType,
)
from arbx.core.types import (
    CanonicalEventKey, CanonicalMarketKey, ContractPrice, MatchPairId,
    MilliTimestamp, VenueContractId, VenueMarketId,
)
from arbx.arbitrage.strategies.direct_binary import DirectBinaryStrategy
from arbx.arbitrage.strategies.synthetic_inversion import SyntheticInversionStrategy
from arbx.arbitrage.strategies.cross_venue_directional import CrossVenueDirectionalStrategy
from arbx.arbitrage.microstructure import MicrostructureModel


def _make_book(venue, cid, bid, ask, size=100.0):
    return OrderBook(
        venue=venue,
        contract_id=VenueContractId(cid),
        bids=[PriceLevel(price=ContractPrice(bid), size=size)],
        asks=[PriceLevel(price=ContractPrice(ask), size=size)],
        last_update_ms=MilliTimestamp(int(time.time() * 1000)),
    )


def _make_contract(venue, cid, bid, ask, side=Side.YES, line=None) -> CanonicalContract:
    book = _make_book(venue, cid, bid, ask)
    event_key = CanonicalEventKey("nba:2024-01-15:lakers_vs_celtics")
    market_key = CanonicalMarketKey(f"{event_key}:moneyline:{side.value}")
    return CanonicalContract(
        venue=venue,
        venue_market_id=VenueMarketId(cid),
        venue_contract_id=VenueContractId(cid),
        sport=Sport.NBA,
        league="NBA",
        event_date="2024-01-15",
        home_team="Boston Celtics",
        away_team="LA Lakers",
        market_type=MarketType.MONEYLINE,
        line_value=line,
        side=side,
        outcome_description="LA Lakers win",
        resolution_basis="final",
        status=ContractStatus.ACTIVE,
        book=book,
        canonical_event_key=event_key,
        canonical_market_key=market_key,
        ingested_at_ms=MilliTimestamp(int(time.time() * 1000)),
    )


def _make_pair(polarity_aligned=True, confidence=0.95) -> MatchedPair:
    return MatchedPair(
        pair_id=MatchPairId("test_pair_001"),
        kalshi_contract_id=VenueContractId("k1"),
        polymarket_contract_id=VenueContractId("p1"),
        confidence=MatchConfidence(
            score=confidence,
            event_match_score=0.95,
            market_type_match_score=1.0,
            line_match_score=1.0,
            settlement_match_score=1.0,
            side_equivalence_score=1.0,
            reasons=["test"],
            warnings=[],
            rejection_reasons=[],
        ),
        canonical_event_key=CanonicalEventKey("nba:2024-01-15:lakers_vs_celtics"),
        canonical_market_key=CanonicalMarketKey("nba:2024-01-15:lakers_vs_celtics:moneyline:yes"),
        yes_polarity_aligned=polarity_aligned,
        created_at_ms=MilliTimestamp(int(time.time() * 1000)),
        last_validated_ms=MilliTimestamp(int(time.time() * 1000)),
    )


class TestDirectBinaryStrategy:
    @pytest.fixture
    def strategy(self):
        return DirectBinaryStrategy()

    @pytest.fixture
    def pair(self):
        return _make_pair(polarity_aligned=True)

    def test_detects_arb_when_combined_cost_below_1(self, strategy, pair):
        """Core test: combined YES+NO cost < 1.0 = arbitrage."""
        # Kalshi YES ask = 0.40, Polymarket YES ask = 0.50
        # Combined implied NO = 1-0.40 = 0.60
        # Buy YES@0.40 Kalshi + NO@0.50 Polymarket (since P_yes_ask=0.50 → P_no_bid=0.50)
        kalshi = _make_contract("kalshi", "k1", bid=0.38, ask=0.40)  # YES cheap
        polymarket = _make_contract("polymarket", "p1", bid=0.48, ask=0.52)  # YES expensive

        opp = strategy.evaluate(pair, kalshi, polymarket)

        # YES@0.40 + NO_implied = 1 - 0.48 = 0.52 → total = 0.92
        # gross_edge = 1.0 - 0.92 = 0.08 = 800bps
        assert opp is not None
        assert opp.gross_edge_bps > 0
        assert opp.net_edge_bps > 0

    def test_no_arb_when_combined_cost_at_or_above_1(self, strategy, pair):
        """No opportunity when prices are fair."""
        kalshi = _make_contract("kalshi", "k1", bid=0.50, ask=0.52)
        polymarket = _make_contract("polymarket", "p1", bid=0.50, ask=0.52)

        # Implied NO = 1 - 0.50 = 0.50
        # Combined = 0.52 + 0.50 = 1.02 > 1.0 → no arb
        opp = strategy.evaluate(pair, kalshi, polymarket)
        assert opp is None

    def test_skips_inverted_polarity(self, strategy):
        """DirectBinary should skip pairs where polarity is inverted."""
        inverted_pair = _make_pair(polarity_aligned=False)
        kalshi = _make_contract("kalshi", "k1", bid=0.38, ask=0.40)
        polymarket = _make_contract("polymarket", "p1", bid=0.48, ask=0.52)

        opp = strategy.evaluate(inverted_pair, kalshi, polymarket)
        assert opp is None

    def test_edge_math_precision(self, strategy, pair):
        """Verify edge calculation precision."""
        # Exact scenario: buy YES@0.30 Kalshi, NO implied = 1 - 0.65 = 0.35
        # Combined = 0.30 + 0.35 = 0.65
        # Gross edge = 1.0 - 0.65 = 0.35 = 3500 bps
        kalshi = _make_contract("kalshi", "k1", bid=0.28, ask=0.30)
        polymarket = _make_contract("polymarket", "p1", bid=0.65, ask=0.70)

        opp = strategy.evaluate(pair, kalshi, polymarket)

        assert opp is not None
        # gross_edge = 1.0 - (0.30 + (1 - 0.65)) = 1.0 - (0.30 + 0.35) = 0.35
        assert abs(opp.gross_edge_bps - 3500) < 100  # Allow fee adjustments

    def test_low_confidence_produces_ambiguous_class(self, strategy):
        """Low match confidence → AMBIGUOUS opportunity class."""
        low_conf_pair = _make_pair(confidence=0.65)
        kalshi = _make_contract("kalshi", "k1", bid=0.38, ask=0.40)
        polymarket = _make_contract("polymarket", "p1", bid=0.65, ask=0.70)

        opp = strategy.evaluate(low_conf_pair, kalshi, polymarket)
        if opp:
            from arbx.core.models import OpportunityClass
            assert opp.opportunity_class == OpportunityClass.AMBIGUOUS

    def test_fee_adjustment_reduces_edge(self, strategy, pair):
        """Fee adjustment must always reduce edge."""
        kalshi = _make_contract("kalshi", "k1", bid=0.38, ask=0.40)
        polymarket = _make_contract("polymarket", "p1", bid=0.65, ask=0.70)

        opp = strategy.evaluate(pair, kalshi, polymarket)
        if opp:
            assert opp.fee_adjusted_edge_bps <= opp.gross_edge_bps
            assert opp.net_edge_bps <= opp.fee_adjusted_edge_bps


class TestSyntheticInversionStrategy:
    @pytest.fixture
    def strategy(self):
        return SyntheticInversionStrategy()

    @pytest.fixture
    def inverted_pair(self):
        return _make_pair(polarity_aligned=False)

    def test_detects_synthetic_arb(self, strategy, inverted_pair):
        """When polarity inverted, buying both YES contracts = arb."""
        # Kalshi YES = 0.40, Polymarket YES = 0.45 (different team)
        # Combined = 0.85 < 1.0 → arb
        kalshi = _make_contract("kalshi", "k1", bid=0.38, ask=0.40)
        polymarket = _make_contract("polymarket", "p1", bid=0.43, ask=0.45)

        opp = strategy.evaluate(inverted_pair, kalshi, polymarket)

        # gross_edge = 1.0 - (0.40 + 0.45) = 0.15 = 1500bps
        assert opp is not None
        assert opp.gross_edge_bps > 0

    def test_skips_polarity_aligned_pairs(self, strategy):
        """SyntheticInversion should skip aligned pairs."""
        aligned_pair = _make_pair(polarity_aligned=True)
        kalshi = _make_contract("kalshi", "k1", bid=0.38, ask=0.40)
        polymarket = _make_contract("polymarket", "p1", bid=0.43, ask=0.45)

        opp = strategy.evaluate(aligned_pair, kalshi, polymarket)
        assert opp is None


class TestCrossVenueDirectionalStrategy:
    @pytest.fixture
    def strategy(self):
        return CrossVenueDirectionalStrategy(min_dislocation=0.02)

    @pytest.fixture
    def pair(self):
        return _make_pair()

    def test_detects_price_dislocation(self, strategy, pair):
        """Large mid-price spread should generate directional signal."""
        kalshi = _make_contract("kalshi", "k1", bid=0.45, ask=0.47)   # mid=0.46
        polymarket = _make_contract("polymarket", "p1", bid=0.55, ask=0.57)  # mid=0.56

        opp = strategy.evaluate(pair, kalshi, polymarket)
        assert opp is not None

    def test_small_dislocation_below_threshold(self, strategy, pair):
        """Sub-threshold dislocation should produce no opportunity."""
        kalshi = _make_contract("kalshi", "k1", bid=0.49, ask=0.51)   # mid=0.50
        polymarket = _make_contract("polymarket", "p1", bid=0.505, ask=0.515)  # mid=0.51

        opp = strategy.evaluate(pair, kalshi, polymarket)
        assert opp is None  # 0.01 < 0.02 threshold

    def test_directional_never_executable_class(self, strategy, pair):
        """Directional strategy should never be EXECUTABLE class."""
        kalshi = _make_contract("kalshi", "k1", bid=0.35, ask=0.37)
        polymarket = _make_contract("polymarket", "p1", bid=0.62, ask=0.65)

        opp = strategy.evaluate(pair, kalshi, polymarket)
        if opp:
            from arbx.core.models import OpportunityClass
            assert opp.opportunity_class != OpportunityClass.EXECUTABLE


class TestMicrostructureModel:
    @pytest.fixture
    def model(self):
        return MicrostructureModel()

    def test_fill_prob_aggressive_full_depth(self, model):
        """Large available depth → high fill probability."""
        book = _make_book("kalshi", "k1", 0.45, 0.55, size=1000.0)
        est = model.estimate(book, "buy", 10.0, "kalshi")
        assert est.fill_prob_aggressive > 0.95

    def test_fill_prob_aggressive_insufficient_depth(self, model):
        """Order larger than book depth → lower fill probability."""
        book = _make_book("kalshi", "k1", 0.45, 0.55, size=5.0)
        est = model.estimate(book, "buy", 50.0, "kalshi")  # Want 50, only 5 available
        assert est.fill_prob_aggressive < 0.6

    def test_empty_book_returns_illiquid_estimate(self, model):
        book = OrderBook(
            venue="kalshi",
            contract_id=VenueContractId("k1"),
            bids=[],
            asks=[],
            last_update_ms=MilliTimestamp(int(time.time() * 1000)),
        )
        est = model.estimate(book, "buy", 10.0, "kalshi")
        assert est.immediate_liquidity == 0.0
        assert est.fill_prob_aggressive < 0.2

    def test_edge_decay_zero_age(self, model):
        """Zero age should not decay edge."""
        assert model.estimate_edge_decay(100.0, 0.0, 5000.0) == 100.0

    def test_edge_decay_half_life(self, model):
        """At exactly half-life, edge should be halved."""
        result = model.estimate_edge_decay(100.0, 5000.0, 5000.0)
        assert abs(result - 50.0) < 1.0  # Allow small float error

    def test_edge_decay_monotonic(self, model):
        """Edge should decrease monotonically with age."""
        edges = [model.estimate_edge_decay(100.0, age, 5000.0) for age in [0, 100, 500, 1000, 5000]]
        assert all(edges[i] >= edges[i+1] for i in range(len(edges)-1))
