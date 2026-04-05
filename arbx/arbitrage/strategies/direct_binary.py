"""
Direct Binary Arbitrage Strategy.

Theory:
  If two binary contracts represent the same outcome, and we can buy YES on
  one venue and YES on the other simultaneously, but the combined cost < $1.00,
  then we are guaranteed a risk-free profit of ($1.00 - combined_cost) per pair.

  gross_edge = 1.0 - (ask_price_A + ask_price_B)

  For this to be an arbitrage:
    gross_edge > total_fees + total_slippage

Wait — that's ONLY valid if YES on A and YES on B represent COMPLEMENTARY outcomes
(A wins and NOT-A wins cannot both pay out). Actually:

  For DIRECT binary arb, we need two EQUIVALENT yes contracts to have different prices.
  Actually it's simpler:
  - If both venues have the SAME event and same YES outcome
  - Kalshi: YES@ask_k, NO is implicit at (1 - ask_k)
  - Polymarket: YES@ask_p
  - If ask_k + ask_p < 1.0 → this is not a valid arb (both can't pay out)

CORRECTION: The correct structure is:
  Buy YES at cheaper venue, Buy NO (complement) at more expensive venue.
  If YES_cheap + NO_expensive < 1.0:
    guaranteed_profit = 1.0 - YES_cheap - NO_expensive

  Where NO_expensive_price = 1 - YES_expensive_ask  (approximately)
  Or equivalently: buy YES@p1 and YES@(1-p2) = NO@p2

  So: gross_edge = YES_ask_cheap + (1 - YES_ask_expensive) < 1
                 = 1 - (YES_ask_expensive - YES_ask_cheap)
  Wait: this means:
    buy_price_total = YES_cheap + NO_cheap_venue  (actually NO on the expensive venue)

Let me be precise:
  - K: Kalshi YES ask = K_ask
  - P: Polymarket YES ask = P_ask
  - We want to buy YES + NO = guaranteed $1 payout
  - Strategy A: buy YES@K_ask from Kalshi, buy NO@P_no from Polymarket
    - P_no = 1 - P_bid (since NO is implicit complement)
    - Actually in Polymarket each outcome has a separate token, so P_no = ask price of NO token
  - Cost = K_ask + P_no
  - Profit if YES wins: K_payout($1) + P_no_payout($0) - cost = 1 - cost
  - Profit if NO wins:  K_payout($0) + P_no_payout($1) - cost = 1 - cost
  - This is GUARANTEED if cost < 1.0

  gross_edge_bps = (1.0 - cost) * 10000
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
    MicrostructureEstimate,
    OpportunityClass,
    StrategyType,
)
from arbx.core.types import (
    BasisPoints,
    ContractPrice,
    Dollars,
    MatchPairId,
    MilliTimestamp,
    OpportunityId,
    Probability,
    VenueContractId,
)


class DirectBinaryStrategy(BaseStrategy):
    """
    Direct binary arbitrage: buy YES+NO across venues for guaranteed payout.

    This is the simplest and most reliable arb structure.
    Requires: yes_polarity_aligned = True (same outcome on both sides).

    Steps:
      1. Identify the cheaper YES side (buy YES there)
      2. Identify the more expensive NO side = cheaper NO = 1 - cheaper YES
         Actually: buy NO at the venue where YES is MORE EXPENSIVE
         (because NO = 1 - YES, so where YES is expensive, NO is cheap)
      3. Combined cost = YES_cheap + NO_expensive_venue
      4. Gross edge = 1.0 - combined_cost (in probability space = basis points * 100)
    """

    def __init__(
        self,
        micro_model: Optional[MicrostructureModel] = None,
    ) -> None:
        self.micro = micro_model or MicrostructureModel()

    @property
    def strategy_type(self) -> str:
        return StrategyType.DIRECT_BINARY.value

    def evaluate(
        self,
        pair: MatchedPair,
        kalshi: CanonicalContract,
        polymarket: CanonicalContract,
        kalshi_complement: Optional[CanonicalContract] = None,
        polymarket_complement: Optional[CanonicalContract] = None,
    ) -> Optional[ArbOpportunity]:

        if not pair.yes_polarity_aligned:
            return None  # Not applicable — use SyntheticInversionStrategy

        # Get best ask prices
        k_ask = kalshi.best_ask
        p_ask = polymarket.best_ask

        if k_ask is None or p_ask is None:
            return None

        # Valid price range check
        if not (0.001 < k_ask < 0.999 and 0.001 < p_ask < 0.999):
            return None

        # Determine which venue is cheaper for YES
        # We buy YES at cheaper venue, NO (= 1 - YES) at the other
        # This gives guaranteed payout regardless of outcome
        if k_ask < p_ask:
            buy_yes_venue = VENUE_KALSHI
            buy_yes_contract = kalshi.venue_contract_id
            buy_yes_price = k_ask

            buy_no_venue = VENUE_POLYMARKET
            buy_no_contract = polymarket.venue_contract_id
            # Polymarket has explicit NO tokens; best NO ask = 1 - best NO bid
            # If we have the NO complement contract, use its ask
            # Otherwise, approximate as 1 - polymarket_bid
            if polymarket_complement and polymarket_complement.best_ask:
                buy_no_price = polymarket_complement.best_ask
            else:
                p_bid = polymarket.best_bid
                if p_bid and p_bid > 0:
                    buy_no_price = 1.0 - p_bid  # Implied NO ask
                else:
                    buy_no_price = 1.0 - p_ask + 0.01  # Conservative estimate
        else:
            buy_yes_venue = VENUE_POLYMARKET
            buy_yes_contract = polymarket.venue_contract_id
            buy_yes_price = p_ask

            buy_no_venue = VENUE_KALSHI
            buy_no_contract = kalshi.venue_contract_id
            if kalshi_complement and kalshi_complement.best_ask:
                buy_no_price = kalshi_complement.best_ask
            else:
                k_bid = kalshi.best_bid
                if k_bid and k_bid > 0:
                    buy_no_price = 1.0 - k_bid
                else:
                    buy_no_price = 1.0 - k_ask + 0.01

        # Gross edge calculation
        combined_cost = buy_yes_price + buy_no_price
        gross_edge = 1.0 - combined_cost
        gross_edge_bps = BasisPoints(gross_edge * 10_000)

        if gross_edge_bps <= 0:
            return None  # No arbitrage

        # Fee calculation
        # Kalshi: 7% of profit (applied to gross profit, not notional)
        # Polymarket: 2% of notional paid
        # ASSUMPTION: Both legs are taker orders (most conservative)
        kalshi_fee_bps = BasisPoints(KALSHI_TAKER_FEE_RATE * gross_edge_bps / 2)
        poly_fee_bps = BasisPoints(POLYMARKET_TAKER_FEE_RATE * 10_000)  # 2% of notional
        total_fee_bps = BasisPoints(kalshi_fee_bps + poly_fee_bps)

        fee_adj_edge_bps = BasisPoints(gross_edge_bps - total_fee_bps)

        # Slippage estimation
        k_book = kalshi.book
        p_book = polymarket.book

        # Get orderbook for the buy leg
        if buy_yes_venue == VENUE_KALSHI and k_book:
            yes_leg_book = k_book
            no_leg_book = p_book
        else:
            yes_leg_book = p_book
            no_leg_book = k_book

        # Estimate max executable size (limited by depth on both sides)
        yes_depth = 0.0
        no_depth = 0.0

        if yes_leg_book and yes_leg_book.asks:
            yes_depth = sum(
                lvl.size for lvl in yes_leg_book.asks
                if lvl.price <= buy_yes_price * 1.01  # within 1% of target price
            )

        if no_leg_book:
            if buy_no_venue == VENUE_POLYMARKET and polymarket_complement:
                c_book = polymarket_complement.book
                if c_book and c_book.asks:
                    no_depth = sum(
                        lvl.size for lvl in c_book.asks
                        if lvl.price <= buy_no_price * 1.01
                    )
            elif no_leg_book.bids:
                # Using complement of bid side
                no_depth = sum(
                    lvl.size for lvl in no_leg_book.bids
                    if lvl.price >= (1.0 - buy_no_price) * 0.99
                )

        max_size = min(yes_depth or 10.0, no_depth or 10.0)
        max_size = max(1.0, max_size)  # Minimum 1 contract

        # Slippage model
        slippage_bps = BasisPoints(self._estimate_slippage_bps(
            yes_leg_book, no_leg_book, max_size
        ))
        slip_adj_edge_bps = BasisPoints(fee_adj_edge_bps - slippage_bps)

        # Latency risk penalty
        # Account for hedge leg delay: if first leg fills but second doesn't,
        # we carry unhedged risk during the delay window
        k_age_ms = kalshi.quote_age_ms
        p_age_ms = polymarket.quote_age_ms

        # Staleness penalty: edge decays with quote age
        latency_risk_bps = self._latency_risk_bps(k_age_ms, p_age_ms, gross_edge_bps)
        net_edge_bps = BasisPoints(slip_adj_edge_bps - latency_risk_bps)

        if net_edge_bps <= 0:
            return None

        # Required capital
        required_capital = Dollars(max_size * combined_cost)
        guaranteed_payout = Dollars(max_size * 1.0)  # Each pair pays $1

        # Fill probability (both legs must fill)
        yes_micro = None
        no_micro = None
        fill_prob_yes = 0.8
        fill_prob_no = 0.8

        if yes_leg_book:
            yes_micro = self.micro.estimate(yes_leg_book, "buy", max_size, buy_yes_venue)
            fill_prob_yes = yes_micro.fill_prob_aggressive

        if no_leg_book:
            no_micro = self.micro.estimate(no_leg_book, "buy", max_size, buy_no_venue)
            fill_prob_no = no_micro.fill_prob_aggressive

        # Both legs must fill for the arb to work
        joint_fill_prob = Probability(fill_prob_yes * fill_prob_no)

        # Expected value = net_edge * size * fill_prob
        expected_value = Dollars(
            net_edge_bps / 10_000 * max_size * joint_fill_prob
        )

        # Worst case: first leg fills, second doesn't
        # Worst loss = cost of first leg if second leg fails entirely
        worst_case_loss = Dollars(buy_yes_price * max_size * (1.0 - fill_prob_no))

        # Opportunity class determination
        opp_class = self._classify(
            net_edge_bps=net_edge_bps,
            joint_fill_prob=joint_fill_prob,
            match_confidence=pair.confidence.score,
            k_age_ms=k_age_ms,
            p_age_ms=p_age_ms,
        )

        return ArbOpportunity(
            opportunity_id=OpportunityId(str(uuid.uuid4())[:16]),
            pair_id=pair.pair_id,
            strategy=StrategyType.DIRECT_BINARY,
            buy_venue=buy_yes_venue,
            buy_contract_id=buy_yes_contract,
            buy_price=ContractPrice(buy_yes_price),
            sell_venue=buy_no_venue,
            sell_contract_id=buy_no_contract,
            sell_price=ContractPrice(buy_no_price),
            gross_edge_bps=gross_edge_bps,
            fee_cost_bps=total_fee_bps,
            fee_adjusted_edge_bps=fee_adj_edge_bps,
            slippage_bps=slippage_bps,
            slippage_adjusted_edge_bps=slip_adj_edge_bps,
            latency_risk_bps=latency_risk_bps,
            net_edge_bps=net_edge_bps,
            max_executable_size=max_size,
            required_capital=required_capital,
            guaranteed_payout=guaranteed_payout,
            expected_value=expected_value,
            fill_probability=joint_fill_prob,
            match_confidence=pair.confidence.score,
            opportunity_class=opp_class,
            buy_leg_micro=yes_micro,
            sell_leg_micro=no_micro,
            detected_at_ms=MilliTimestamp(int(time.time() * 1000)),
            buy_quote_age_ms=k_age_ms if buy_yes_venue == VENUE_KALSHI else p_age_ms,
            sell_quote_age_ms=p_age_ms if buy_no_venue == VENUE_POLYMARKET else k_age_ms,
            worst_case_loss=worst_case_loss,
        )

    def _estimate_slippage_bps(
        self,
        book_a: Optional[object],
        book_b: Optional[object],
        size: float,
    ) -> float:
        """Estimate combined slippage in basis points."""
        if not book_a and not book_b:
            return 20.0  # Conservative 20bps default if no book data

        total_slippage = 0.0
        for book in (book_a, book_b):
            if book and hasattr(book, "asks") and book.asks:
                spread = book.spread or 0.02
                depth = sum(lvl.size for lvl in book.asks)
                if depth > 0:
                    impact = 0.5 * (size / depth) ** 0.5 * spread
                    total_slippage += impact * 10_000  # Convert to bps

        return total_slippage

    def _latency_risk_bps(
        self,
        k_age_ms: int,
        p_age_ms: int,
        gross_edge_bps: float,
    ) -> float:
        """
        Latency and staleness risk penalty.

        Model:
          - Older quotes are more likely to have moved
          - Quote age > 1s: apply exponential decay to edge confidence
          - Residual risk = decayed_edge * (1 - decay_factor)
        """
        max_age = max(k_age_ms, p_age_ms)

        if max_age <= 500:
            return 0.0
        elif max_age <= 1000:
            return gross_edge_bps * 0.05  # 5% of edge as risk
        elif max_age <= 2000:
            return gross_edge_bps * 0.15
        elif max_age <= 5000:
            return gross_edge_bps * 0.30
        else:
            return gross_edge_bps * 0.60  # Very stale

    def _classify(
        self,
        net_edge_bps: float,
        joint_fill_prob: float,
        match_confidence: float,
        k_age_ms: int,
        p_age_ms: int,
    ) -> OpportunityClass:
        max_age = max(k_age_ms, p_age_ms)

        if match_confidence < 0.75:
            return OpportunityClass.AMBIGUOUS
        if net_edge_bps < 5:
            return OpportunityClass.TOO_RISKY
        if max_age > 10_000:
            return OpportunityClass.PAPER_ONLY
        if net_edge_bps >= 30 and joint_fill_prob >= 0.7 and match_confidence >= 0.90:
            return OpportunityClass.EXECUTABLE
        if net_edge_bps >= 15 and joint_fill_prob >= 0.5:
            return OpportunityClass.THEORETICAL
        return OpportunityClass.PAPER_ONLY
