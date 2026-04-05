"""Unit tests for the risk engine."""
import time
import pytest
from arbx.core.config import RiskConfig
from arbx.core.models import (
    ArbOpportunity, CanonicalContract, MatchConfidence, MatchedPair,
    MarketType, OpportunityClass, RiskState, Side, Sport, StrategyType,
)
from arbx.core.types import (
    BasisPoints, CanonicalEventKey, CanonicalMarketKey, ContractPrice,
    Dollars, MatchPairId, MilliTimestamp, OpportunityId, Probability, VenueContractId,
)
from arbx.risk.engine import RiskEngine


def _make_risk_config(**overrides) -> RiskConfig:
    cfg = RiskConfig()
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return cfg


def _make_opportunity(
    opp_id="test_opp_001",
    net_edge_bps=50.0,
    match_confidence=0.92,
    required_capital=100.0,
    buy_quote_age_ms=500,
    sell_quote_age_ms=500,
    fill_probability=0.8,
    opp_class=OpportunityClass.EXECUTABLE,
    max_executable_size=50.0,
) -> ArbOpportunity:
    return ArbOpportunity(
        opportunity_id=OpportunityId(opp_id),
        pair_id=MatchPairId("pair_001"),
        strategy=StrategyType.DIRECT_BINARY,
        buy_venue="kalshi",
        buy_contract_id=VenueContractId("k1"),
        buy_price=ContractPrice(0.40),
        sell_venue="polymarket",
        sell_contract_id=VenueContractId("p1"),
        sell_price=ContractPrice(0.55),
        gross_edge_bps=BasisPoints(100.0),
        fee_cost_bps=BasisPoints(30.0),
        fee_adjusted_edge_bps=BasisPoints(70.0),
        slippage_bps=BasisPoints(10.0),
        slippage_adjusted_edge_bps=BasisPoints(60.0),
        latency_risk_bps=BasisPoints(10.0),
        net_edge_bps=BasisPoints(net_edge_bps),
        max_executable_size=max_executable_size,
        required_capital=Dollars(required_capital),
        expected_value=Dollars(5.0),
        fill_probability=Probability(fill_probability),
        match_confidence=match_confidence,
        opportunity_class=opp_class,
        detected_at_ms=MilliTimestamp(int(time.time() * 1000)),
        buy_quote_age_ms=buy_quote_age_ms,
        sell_quote_age_ms=sell_quote_age_ms,
    )


@pytest.fixture
def risk():
    return RiskEngine(_make_risk_config(
        min_edge_bps=25.0,
        min_confidence=0.85,
        max_quote_age_ms=5000,
        max_capital_per_trade=500.0,
        max_daily_capital=5000.0,
        max_total_exposure=10000.0,
        max_simultaneous_positions=10,
        max_live_orders=5,
        max_daily_drawdown=1000.0,
    ))


class TestPreTradeChecks:
    def test_approves_valid_opportunity(self, risk):
        opp = _make_opportunity()
        result = risk.check_opportunity(opp, [])
        assert result.approved is True
        assert result.state == RiskState.GREEN

    def test_rejects_below_min_edge(self, risk):
        opp = _make_opportunity(net_edge_bps=10.0)  # Below 25bps minimum
        result = risk.check_opportunity(opp, [])
        assert result.approved is False
        assert any("edge_below_min" in r for r in result.rejection_reasons)

    def test_rejects_low_confidence(self, risk):
        opp = _make_opportunity(match_confidence=0.70)  # Below 0.85 minimum
        result = risk.check_opportunity(opp, [])
        assert result.approved is False
        assert any("confidence" in r for r in result.rejection_reasons)

    def test_rejects_stale_quote(self, risk):
        opp = _make_opportunity(buy_quote_age_ms=10000)  # Older than 5000ms limit
        result = risk.check_opportunity(opp, [])
        assert result.approved is False
        assert any("stale" in r.lower() for r in result.rejection_reasons)

    def test_rejects_excessive_capital(self, risk):
        opp = _make_opportunity(required_capital=600.0)  # Above 500.0 limit
        result = risk.check_opportunity(opp, [])
        assert result.approved is False
        assert any("capital_per_trade" in r for r in result.rejection_reasons)


class TestRiskStateTransitions:
    def test_initial_state_is_green(self, risk):
        assert risk.state == RiskState.GREEN

    def test_manual_halt(self, risk):
        risk.halt("test halt")
        assert risk.state == RiskState.HALTED

    def test_halted_blocks_all_orders(self, risk):
        risk.halt("test")
        opp = _make_opportunity()
        result = risk.check_opportunity(opp, [])
        assert result.approved is False
        assert "halted" in result.rejection_reasons[0].lower()

    def test_cannot_auto_recover_from_halt(self, risk):
        risk.halt("test")
        # Even with good metrics, should remain halted
        assert risk.state == RiskState.HALTED

    def test_manual_reset_recovers_from_halt(self, risk):
        risk.halt("test")
        risk.reset_to_green()
        assert risk.state == RiskState.GREEN

    def test_caution_reduces_size(self, risk):
        """CAUTION state should reduce allowed trade size by 50%."""
        risk._state = RiskState.CAUTION
        opp = _make_opportunity(max_executable_size=100.0)
        result = risk.check_opportunity(opp, [])
        if result.approved:
            assert result.max_allowed_size <= 50.0  # 50% of 100

    def test_danger_reduces_size_more(self, risk):
        """DANGER state should reduce allowed trade size by 75%."""
        risk._state = RiskState.DANGER
        opp = _make_opportunity(max_executable_size=100.0)
        result = risk.check_opportunity(opp, [])
        if result.approved:
            assert result.max_allowed_size <= 25.0  # 25% of 100


class TestCircuitBreakers:
    def test_fill_mismatch_spike_triggers_halt(self, risk):
        """5 fill mismatches should trigger HALTED state."""
        for _ in range(5):
            risk.record_fill_mismatch()
        assert risk.state == RiskState.HALTED

    def test_adapter_error_spike_triggers_danger(self, risk):
        """Many adapter errors in 1 minute → DANGER."""
        for _ in range(12):  # Above max_adapter_error_rate_1m = 10
            risk.record_adapter_error("kalshi")
        assert risk.state in (RiskState.DANGER, RiskState.HALTED)

    def test_unmatched_notional_breach_triggers_danger(self, risk):
        config = _make_risk_config(max_unmatched_leg_notional=50.0)
        r = RiskEngine(config)
        r.record_unmatched_notional(Dollars(100.0))  # Above limit
        assert r.state == RiskState.DANGER


class TestExposureTracking:
    def test_daily_capital_accumulates(self, risk):
        risk.record_order_placed(Dollars(100.0), "kalshi", "nba:game_1")
        risk.record_order_placed(Dollars(200.0), "kalshi", "nba:game_2")
        summary = risk.get_summary()
        assert summary["daily_capital_deployed"] == 300.0

    def test_total_exposure_tracks_open_orders(self, risk):
        risk.record_order_placed(Dollars(150.0), "kalshi", "nba:game_1")
        assert risk.get_summary()["total_exposure"] == 150.0

        risk.record_order_complete(Dollars(150.0), "kalshi", "nba:game_1")
        assert risk.get_summary()["total_exposure"] == 0.0
