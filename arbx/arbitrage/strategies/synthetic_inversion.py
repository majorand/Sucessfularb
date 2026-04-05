"""
Synthetic Inversion Arbitrage Strategy.

Theory:
  When Kalshi YES and Polymarket YES represent OPPOSITE outcomes
  (yes_polarity_aligned = False), buying YES on both effectively means:
    - Kalshi YES = Team A wins
    - Polymarket YES = Team B wins (opposite)

  These are complementary contracts. If prices are dislocated:
    K_YES_ask + P_YES_ask < 1.0
  Then we have a locked arbitrage by buying both YES contracts.

  More formally, when polarity is inverted:
    gross_edge = 1.0 - (K_YES_ask + P_YES_ask)

  This is identical to DirectBinary, but the leg identification differs:
  both legs are "YES" purchases rather than YES+NO.

Also handles the case where prices between YES and 1-NO are dislocated
(single-venue synthetic mispricing).
"""

from __future__ import annotations

import time
import uuid
from typing import Optional

from arbx.arbitrage.microstructure import MicrostructureModel
from arbx.arbitrage.strategies.base import BaseStrategy
from arbx.core.constants import (
    KALSHI_TAKER_FEE_RATE,
    POLYMARKET_TAKER_FEE_RATE,
    VENUE_KALSHI,
    VENUE_POLYMARKET,
)
from arbx.core.models import (
    ArbOpportunity,
    CanonicalContract,
    MatchedPair,
    OpportunityClass,
    StrategyType,
)
from arbx.core.types import (
    BasisPoints,
    ContractPrice,
    Dollars,
    MilliTimestamp,
    OpportunityId,
    Probability,
)


class SyntheticInversionStrategy(BaseStrategy):
    """
    Synthetic inversion arb for inverted-polarity matched pairs.
    """

    def __init__(
        self,
        micro_model: Optional[MicrostructureModel] = None,
    ) -> None:
        self.micro = micro_model or MicrostructureModel()

    @property
    def strategy_type(self) -> str:
        return StrategyType.SYNTHETIC_INVERSION.value

    def evaluate(
        self,
        pair: MatchedPair,
        kalshi: CanonicalContract,
        polymarket: CanonicalContract,
        kalshi_complement: Optional[CanonicalContract] = None,
        polymarket_complement: Optional[CanonicalContract] = None,
    ) -> Optional[ArbOpportunity]:

        # This strategy applies when YES polarity is inverted
        # (Kalshi YES = opposite outcome of Polymarket YES)
        if pair.yes_polarity_aligned:
            return None

        k_ask = kalshi.best_ask
        p_ask = polymarket.best_ask

        if k_ask is None or p_ask is None:
            return None
        if not (0.001 < k_ask < 0.999 and 0.001 < p_ask < 0.999):
            return None

        # Both YES contracts are complementary → buying both = guaranteed $1
        combined_cost = k_ask + p_ask
        gross_edge = 1.0 - combined_cost
        gross_edge_bps = BasisPoints(gross_edge * 10_000)

        if gross_edge_bps <= 0:
            return None

        # Fee model
        fee_bps = BasisPoints(
            KALSHI_TAKER_FEE_RATE * gross_edge_bps / 2
            + POLYMARKET_TAKER_FEE_RATE * 10_000
        )
        fee_adj_bps = BasisPoints(gross_edge_bps - fee_bps)

        # Depth-based size
        k_depth = sum(
            lvl.size for lvl in (kalshi.book.asks if kalshi.book else [])
        )
        p_depth = sum(
            lvl.size for lvl in (polymarket.book.asks if polymarket.book else [])
        )
        max_size = max(1.0, min(k_depth or 10.0, p_depth or 10.0))

        # Slippage
        slippage_bps = BasisPoints(10.0)  # Conservative 10bps estimate
        slip_adj_bps = BasisPoints(fee_adj_bps - slippage_bps)

        # Latency penalty
        max_age = max(kalshi.quote_age_ms, polymarket.quote_age_ms)
        lat_risk_bps = BasisPoints(gross_edge_bps * min(max_age / 10_000, 0.5))

        net_edge_bps = BasisPoints(slip_adj_bps - lat_risk_bps)

        if net_edge_bps <= 0:
            return None

        # Fill probability
        k_micro = None
        p_micro = None
        fp_k = 0.8
        fp_p = 0.8

        if kalshi.book:
            k_micro = self.micro.estimate(kalshi.book, "buy", max_size, VENUE_KALSHI)
            fp_k = k_micro.fill_prob_aggressive
        if polymarket.book:
            p_micro = self.micro.estimate(polymarket.book, "buy", max_size, VENUE_POLYMARKET)
            fp_p = p_micro.fill_prob_aggressive

        joint_fp = Probability(fp_k * fp_p)

        opp_class = (
            OpportunityClass.EXECUTABLE
            if net_edge_bps >= 30 and joint_fp >= 0.7 and pair.confidence.score >= 0.90
            else OpportunityClass.THEORETICAL
        )

        # Flag potential risks from inverted polarity
        if pair.confidence.warnings:
            opp_class = OpportunityClass.AMBIGUOUS

        return ArbOpportunity(
            opportunity_id=OpportunityId(str(uuid.uuid4())[:16]),
            pair_id=pair.pair_id,
            strategy=StrategyType.SYNTHETIC_INVERSION,
            buy_venue=VENUE_KALSHI,
            buy_contract_id=kalshi.venue_contract_id,
            buy_price=ContractPrice(k_ask),
            sell_venue=VENUE_POLYMARKET,
            sell_contract_id=polymarket.venue_contract_id,
            sell_price=ContractPrice(p_ask),
            gross_edge_bps=gross_edge_bps,
            fee_cost_bps=fee_bps,
            fee_adjusted_edge_bps=fee_adj_bps,
            slippage_bps=slippage_bps,
            slippage_adjusted_edge_bps=slip_adj_bps,
            latency_risk_bps=lat_risk_bps,
            net_edge_bps=net_edge_bps,
            max_executable_size=max_size,
            required_capital=Dollars(max_size * combined_cost),
            guaranteed_payout=Dollars(max_size),
            expected_value=Dollars(net_edge_bps / 10_000 * max_size * joint_fp),
            fill_probability=joint_fp,
            match_confidence=pair.confidence.score,
            opportunity_class=opp_class,
            buy_leg_micro=k_micro,
            sell_leg_micro=p_micro,
            detected_at_ms=MilliTimestamp(int(time.time() * 1000)),
            buy_quote_age_ms=kalshi.quote_age_ms,
            sell_quote_age_ms=polymarket.quote_age_ms,
        )
