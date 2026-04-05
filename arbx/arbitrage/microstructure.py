"""
Microstructure modeling for prediction market arbitrage.

This module provides quantitative estimates of execution quality metrics:
  - Fill probability at various aggressiveness levels
  - Expected slippage for a given order size
  - Immediate liquidity depth
  - Order-to-acknowledgment latency estimates
  - Edge decay model (how fast an opportunity value erodes over time)

All models are parameterized and configurable. Where real data is unavailable,
we use documented assumptions with conservative bias.

Key formulas documented inline.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from arbx.core.models import MicrostructureEstimate, OrderBook, PriceLevel
from arbx.core.types import ContractPrice, Dollars, Probability


@dataclass
class MicrostructureConfig:
    """Tunable microstructure model parameters."""

    # Fill probability model
    # P(fill | aggressive) ≈ 1 - exp(-lambda * available_size / order_size)
    fill_lambda_aggressive: float = 3.0
    # P(fill | passive) ≈ base * exp(-queue_position_factor)
    fill_base_passive: float = 0.7
    fill_queue_decay: float = 0.15

    # Slippage model
    # Expected slippage = order_size / (available_depth * sqrt(spread))
    slippage_impact_coeff: float = 0.5

    # Latency estimates per venue (milliseconds)
    kalshi_base_latency_ms: float = 80.0
    polymarket_base_latency_ms: float = 120.0

    # Edge decay model
    # Edge decays exponentially: E(t) = E(0) * exp(-t / half_life_ms)
    default_edge_half_life_ms: float = 5000.0  # 5 seconds
    min_edge_half_life_ms: float = 500.0


class MicrostructureModel:
    """
    Quantitative microstructure estimator.

    All public methods accept order book data and desired order sizes,
    and return structured estimates with documented assumptions.
    """

    def __init__(self, config: Optional[MicrostructureConfig] = None) -> None:
        self.config = config or MicrostructureConfig()

    def estimate(
        self,
        book: OrderBook,
        side: str,  # "buy" or "sell"
        desired_size: float,
        venue: str,
    ) -> MicrostructureEstimate:
        """
        Compute all microstructure metrics for one side of a trade.

        Args:
            book: Current order book snapshot
            side: "buy" (lift ask) or "sell" (hit bid)
            desired_size: Number of contracts we want to trade
            venue: Venue identifier for latency lookup

        Returns:
            MicrostructureEstimate with all computed metrics
        """
        # Available liquidity on the relevant side
        levels = book.asks if side == "buy" else book.bids
        if not levels:
            return self._illiquid_estimate(venue)

        best_price = levels[0].price
        available_size = sum(lvl.size for lvl in levels)
        immediate_liquidity = levels[0].size  # size at best price

        # Fill probability estimates
        fill_prob_agg = self._fill_prob_aggressive(available_size, desired_size)
        fill_prob_pass = self._fill_prob_passive(book, side, desired_size)

        # Expected slippage
        expected_slippage = self._expected_slippage(levels, desired_size, book.spread or 0.02)

        # Latency estimate
        expected_latency_ms = self._latency_estimate(venue)

        # Edge half-life
        edge_half_life = self._edge_half_life(book)

        return MicrostructureEstimate(
            fill_prob_aggressive=Probability(fill_prob_agg),
            fill_prob_passive=Probability(fill_prob_pass),
            expected_slippage=expected_slippage,
            immediate_liquidity=immediate_liquidity,
            expected_latency_ms=expected_latency_ms,
            edge_half_life_ms=edge_half_life,
        )

    def _fill_prob_aggressive(
        self,
        available_size: float,
        desired_size: float,
    ) -> float:
        """
        Fill probability when aggressively crossing the spread.

        Model: P(fill) = 1 - exp(-λ * available_size / desired_size)

        Assumptions:
          - Taking liquidity at market price has near-immediate fill if size available
          - Probability degrades as desired_size approaches available_size
          - λ = config.fill_lambda_aggressive (default 3.0)
        """
        if desired_size <= 0:
            return 0.0
        if available_size <= 0:
            return 0.05  # Very low but non-zero (market orders can still execute)

        ratio = available_size / max(desired_size, 1e-9)
        p = 1.0 - math.exp(-self.config.fill_lambda_aggressive * ratio)
        return max(0.0, min(1.0, p))

    def _fill_prob_passive(
        self,
        book: OrderBook,
        side: str,
        desired_size: float,
    ) -> float:
        """
        Fill probability when posting passively at mid price.

        Model: P(fill) = base * exp(-queue_decay * queue_position_estimate)

        Assumptions:
          - We are posting at mid or inside the spread
          - Queue position is estimated from existing order count
          - Higher queue position → lower fill probability
          - base = config.fill_base_passive (default 0.7 per 5-minute horizon)
        """
        mid = book.mid_price
        if mid is None:
            return 0.1  # No valid book, low probability

        # Estimate queue position from depth at mid
        # We assume we are behind all existing orders at our posted price
        levels = book.bids if side == "sell" else book.asks
        queue_ahead = 0.0
        if levels:
            # Estimate queue ahead = all size at prices better than mid
            for lvl in levels:
                if side == "buy" and lvl.price <= mid:
                    queue_ahead += lvl.size
                elif side == "sell" and lvl.price >= mid:
                    queue_ahead += lvl.size

        # Queue position factor
        queue_position_factor = queue_ahead / max(desired_size, 1.0)
        p = self.config.fill_base_passive * math.exp(
            -self.config.fill_queue_decay * queue_position_factor
        )
        return max(0.01, min(0.95, p))

    def _expected_slippage(
        self,
        levels: list[PriceLevel],
        desired_size: float,
        spread: float,
    ) -> float:
        """
        Expected price slippage for a given order size.

        Method: Walk the order book and compute volume-weighted average price
        vs. best price. Return the difference as slippage.

        For sizes beyond available depth, use a square-root impact model:
          additional_impact = coeff * (excess_size / total_depth)^0.5 * spread
        """
        if not levels or desired_size <= 0:
            return 0.0

        best_price = levels[0].price
        filled = 0.0
        cost = 0.0

        for lvl in levels:
            fill_here = min(lvl.size, desired_size - filled)
            if fill_here <= 0:
                break
            cost += fill_here * lvl.price
            filled += fill_here

        # Size beyond available depth — apply impact model
        excess = desired_size - filled
        total_depth = sum(lvl.size for lvl in levels)

        if excess > 0 and total_depth > 0:
            # Square-root market impact (standard microstructure model)
            # Almgren-Chriss: impact ≈ σ * (size/ADV)^0.5
            # Approximated here as: impact = coeff * sqrt(excess / total_depth) * spread
            impact = (
                self.config.slippage_impact_coeff
                * math.sqrt(excess / max(total_depth, 1.0))
                * spread
            )
            cost += excess * (levels[-1].price + impact)
            filled += excess

        if filled <= 0:
            return 0.0

        vwap = cost / filled
        return max(0.0, vwap - best_price)

    def _latency_estimate(self, venue: str) -> float:
        """
        Order-to-acknowledgment latency estimate.

        ASSUMPTION: Based on typical prediction market REST API latencies.
        Real HFT systems would measure this empirically via timestamp analysis.
        These are conservative upper-bound estimates for risk adjustment.
        """
        from arbx.core.constants import VENUE_KALSHI, VENUE_POLYMARKET
        if venue == VENUE_KALSHI:
            return self.config.kalshi_base_latency_ms
        elif venue == VENUE_POLYMARKET:
            return self.config.polymarket_base_latency_ms
        return 150.0  # Unknown venue default

    def _edge_half_life(self, book: OrderBook) -> float:
        """
        Estimate edge half-life based on order book characteristics.

        Intuition:
          - Tight spread + high volume = fast market → short half-life
          - Wide spread + low volume = slow market → long half-life

        Model:
          half_life = base_half_life * spread_factor / volume_factor
          spread_factor = spread / reference_spread  (higher spread = slower decay)
          volume_factor = sqrt(total_depth / reference_depth)  (more depth = slower decay)
        """
        spread = book.spread
        if spread is None or spread <= 0:
            return self.config.default_edge_half_life_ms

        total_depth = (
            sum(lvl.size for lvl in book.bids)
            + sum(lvl.size for lvl in book.asks)
        )

        # Reference parameters (calibrated for prediction markets)
        reference_spread = 0.05  # 5 cent spread
        reference_depth = 500.0  # 500 contracts

        spread_factor = spread / reference_spread  # >1 means wider spread → slower decay
        volume_factor = math.sqrt(max(total_depth, 1.0) / reference_depth)

        half_life = (
            self.config.default_edge_half_life_ms
            * spread_factor
            / max(volume_factor, 0.1)
        )

        return max(
            self.config.min_edge_half_life_ms,
            min(half_life, 60_000.0),  # Cap at 60 seconds
        )

    def _illiquid_estimate(self, venue: str) -> MicrostructureEstimate:
        """Return conservative estimates for an illiquid/empty book."""
        return MicrostructureEstimate(
            fill_prob_aggressive=Probability(0.1),
            fill_prob_passive=Probability(0.05),
            expected_slippage=0.05,
            immediate_liquidity=0.0,
            expected_latency_ms=self._latency_estimate(venue),
            edge_half_life_ms=self.config.default_edge_half_life_ms,
        )

    def estimate_edge_decay(
        self,
        initial_edge_bps: float,
        age_ms: float,
        half_life_ms: float,
    ) -> float:
        """
        Decay an edge estimate by age using exponential model.

        E(t) = E(0) * exp(-t * ln(2) / half_life)
             = E(0) * 2^(-t / half_life)
        """
        if half_life_ms <= 0 or age_ms <= 0:
            return initial_edge_bps
        decay = math.exp(-age_ms * math.log(2) / half_life_ms)
        return initial_edge_bps * decay

    def optimal_order_size(
        self,
        available_size: float,
        capital_limit: Dollars,
        entry_price: ContractPrice,
        fill_prob_target: float = 0.8,
    ) -> float:
        """
        Compute optimal order size balancing fill probability against capital use.

        Maximize: fill_prob(size) * size  subject to:
          size * entry_price <= capital_limit
          fill_prob(size) >= fill_prob_target

        Uses binary search for efficiency.
        """
        if available_size <= 0 or capital_limit <= 0 or entry_price <= 0:
            return 0.0

        # Capital constraint
        max_by_capital = capital_limit / entry_price

        # Fill probability constraint
        # Invert fill_prob_aggressive formula to find max size at target prob
        # P = 1 - exp(-λ * available / size) => size = -λ * available / ln(1-P)
        if fill_prob_target >= 1.0:
            max_by_fillprob = 1.0
        else:
            log_term = math.log(1.0 - fill_prob_target)
            if log_term >= 0:
                max_by_fillprob = available_size * 10  # Unconstrained
            else:
                max_by_fillprob = (
                    -self.config.fill_lambda_aggressive * available_size / log_term
                )

        return min(available_size, max_by_capital, max_by_fillprob)
