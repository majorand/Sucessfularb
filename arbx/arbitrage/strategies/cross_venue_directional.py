"""
Cross-Venue Directional Dislocation Strategy.

Theory:
  When the same outcome is priced at significantly different probabilities
  across venues, there may be a directional opportunity — not a locked arb,
  but a high-confidence misprice.

  Example:
    Kalshi YES: bid=0.52, ask=0.54  → fair value ~0.53
    Polymarket YES: bid=0.61, ask=0.63  → fair value ~0.62

  The venues disagree by 9 cents. This is likely to mean revert.
  Strategy: buy cheap venue's YES, hedge by selling expensive venue's YES
            (or via the NO complement).

  This is NOT a locked arbitrage — one side is a directional bet.
  Edge = |P_fair_k - P_fair_p| adjusted for fees, spread, confidence.

  Risk: Both prices may be "correct" for different reasons (different
  market structures, different participant bases, different resolution info).
  We penalize confidence accordingly.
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

# Minimum price dislocation to signal (in probability points)
MIN_DISLOCATION = 0.04  # 4 cents / 400 bps


class CrossVenueDirectionalStrategy(BaseStrategy):
    """
    Identifies significant price dislocations between venues.
    Not a locked arb — a probabilistic edge opportunity.
    """

    def __init__(
        self,
        micro_model: Optional[MicrostructureModel] = None,
        min_dislocation: float = MIN_DISLOCATION,
    ) -> None:
        self.micro = micro_model or MicrostructureModel()
        self.min_dislocation = min_dislocation

    @property
    def strategy_type(self) -> str:
        return StrategyType.CROSS_VENUE_DIRECTIONAL.value

    def evaluate(
        self,
        pair: MatchedPair,
        kalshi: CanonicalContract,
        polymarket: CanonicalContract,
        kalshi_complement: Optional[CanonicalContract] = None,
        polymarket_complement: Optional[CanonicalContract] = None,
    ) -> Optional[ArbOpportunity]:

        k_mid = kalshi.mid_price
        p_mid = polymarket.mid_price

        if k_mid is None or p_mid is None:
            return None

        dislocation = abs(k_mid - p_mid)
        if dislocation < self.min_dislocation:
            return None

        # Determine trade direction: buy at cheap venue
        if k_mid < p_mid:
            buy_venue = VENUE_KALSHI
            buy_contract_id = kalshi.venue_contract_id
            buy_price = kalshi.best_ask or k_mid
            sell_venue = VENUE_POLYMARKET
            sell_contract_id = polymarket.venue_contract_id
            sell_price = polymarket.best_bid or p_mid
        else:
            buy_venue = VENUE_POLYMARKET
            buy_contract_id = polymarket.venue_contract_id
            buy_price = polymarket.best_ask or p_mid
            sell_venue = VENUE_KALSHI
            sell_contract_id = kalshi.venue_contract_id
            sell_price = kalshi.best_bid or k_mid

        # Gross edge = dislocation after crossing both spreads
        # = (sell_price - buy_price) if sell > buy
        raw_edge = sell_price - buy_price
        if raw_edge <= 0:
            return None

        gross_edge_bps = BasisPoints(raw_edge * 10_000)

        # Fee adjustment (both legs are taker)
        fee_bps = BasisPoints(
            KALSHI_TAKER_FEE_RATE * gross_edge_bps / 2
            + POLYMARKET_TAKER_FEE_RATE * 10_000
        )
        fee_adj_bps = BasisPoints(gross_edge_bps - fee_bps)

        if fee_adj_bps <= 0:
            return None

        # This is a probabilistic edge — multiply by confidence to account for
        # the chance that both prices are "correct" and will not converge
        confidence_penalty = pair.confidence.score * 0.8  # Additional penalty for directionality
        effective_edge_bps = BasisPoints(fee_adj_bps * confidence_penalty)

        slippage_bps = BasisPoints(15.0)  # Conservative
        slip_adj_bps = BasisPoints(effective_edge_bps - slippage_bps)
        lat_risk_bps = BasisPoints(
            gross_edge_bps * max(kalshi.quote_age_ms, polymarket.quote_age_ms) / 20_000
        )
        net_edge_bps = BasisPoints(slip_adj_bps - lat_risk_bps)

        if net_edge_bps <= 0:
            return None

        # Size
        buy_book = kalshi.book if buy_venue == VENUE_KALSHI else polymarket.book
        sell_book = polymarket.book if sell_venue == VENUE_POLYMARKET else kalshi.book

        buy_depth = sum(lvl.size for lvl in (buy_book.asks if buy_book else []))
        sell_depth = sum(lvl.size for lvl in (sell_book.bids if sell_book else []))
        max_size = max(1.0, min(buy_depth or 5.0, sell_depth or 5.0))

        fill_prob_buy = 0.75
        fill_prob_sell = 0.75

        buy_micro = None
        sell_micro = None

        if buy_book:
            buy_micro = self.micro.estimate(buy_book, "buy", max_size, buy_venue)
            fill_prob_buy = buy_micro.fill_prob_aggressive
        if sell_book:
            sell_micro = self.micro.estimate(sell_book, "sell", max_size, sell_venue)
            fill_prob_sell = sell_micro.fill_prob_aggressive

        joint_fp = Probability(fill_prob_buy * fill_prob_sell)

        # Directional trades are inherently riskier — classify conservatively
        opp_class = (
            OpportunityClass.THEORETICAL  # Never classify as EXECUTABLE for directional
        )
        if pair.confidence.score < 0.85:
            opp_class = OpportunityClass.AMBIGUOUS

        return ArbOpportunity(
            opportunity_id=OpportunityId(str(uuid.uuid4())[:16]),
            pair_id=pair.pair_id,
            strategy=StrategyType.CROSS_VENUE_DIRECTIONAL,
            buy_venue=buy_venue,
            buy_contract_id=buy_contract_id,
            buy_price=ContractPrice(buy_price),
            sell_venue=sell_venue,
            sell_contract_id=sell_contract_id,
            sell_price=ContractPrice(sell_price),
            gross_edge_bps=gross_edge_bps,
            fee_cost_bps=fee_bps,
            fee_adjusted_edge_bps=fee_adj_bps,
            slippage_bps=slippage_bps,
            slippage_adjusted_edge_bps=slip_adj_bps,
            latency_risk_bps=lat_risk_bps,
            net_edge_bps=net_edge_bps,
            max_executable_size=max_size,
            required_capital=Dollars(max_size * buy_price),
            expected_value=Dollars(net_edge_bps / 10_000 * max_size * joint_fp),
            fill_probability=joint_fp,
            match_confidence=pair.confidence.score,
            opportunity_class=opp_class,
            buy_leg_micro=buy_micro,
            sell_leg_micro=sell_micro,
            detected_at_ms=MilliTimestamp(int(time.time() * 1000)),
            buy_quote_age_ms=kalshi.quote_age_ms,
            sell_quote_age_ms=polymarket.quote_age_ms,
        )
