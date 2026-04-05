"""
Arbitrage Detection Engine.

Critical path:
  market_data_update
    → contract_cache_update
    → incremental_recomputation (only pairs involving updated contract)
    → ranking
    → opportunity_queue_emit

Design for speed:
  - Only recompute opportunities for pairs that involve the updated contract
  - Cache last opportunity per pair, compare scores before emitting
  - Use asyncio to avoid blocking I/O
  - Keep all computation in pure Python/NumPy (no blocking calls)
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections import defaultdict
from typing import Optional

from arbx.arbitrage.ranking import rank_opportunities
from arbx.arbitrage.strategies.cross_venue_directional import CrossVenueDirectionalStrategy
from arbx.arbitrage.strategies.direct_binary import DirectBinaryStrategy
from arbx.arbitrage.strategies.synthetic_inversion import SyntheticInversionStrategy
from arbx.core.config import ArbxConfig
from arbx.core.models import (
    ArbOpportunity,
    CanonicalContract,
    MatchedPair,
    OpportunityClass,
)
from arbx.core.types import MatchPairId, MilliTimestamp, VenueContractId

log = logging.getLogger(__name__)


class ArbEngine:
    """
    Central arbitrage detection and scoring engine.

    Receives:
      - contract updates from adapters (via ingest_contract)
      - match updates from matching engine (via ingest_pair)

    Emits:
      - ArbOpportunity objects to opportunity_queue
    """

    def __init__(
        self,
        config: ArbxConfig,
        opportunity_queue: asyncio.Queue[ArbOpportunity],
    ) -> None:
        self.config = config
        self.opportunity_queue = opportunity_queue

        # Strategy registry
        self._strategies = [
            DirectBinaryStrategy(),
            SyntheticInversionStrategy(),
            CrossVenueDirectionalStrategy(),
        ]

        # Contract store (both venues)
        self._contracts: dict[VenueContractId, CanonicalContract] = {}

        # Matched pair store
        self._pairs: dict[MatchPairId, MatchedPair] = {}

        # Index: contract_id → set of pair_ids that involve this contract
        self._contract_to_pairs: dict[VenueContractId, set[MatchPairId]] = defaultdict(set)

        # Current opportunity store (one per pair, best strategy wins)
        self._opportunities: dict[MatchPairId, ArbOpportunity] = {}

        # Statistics
        self._eval_count = 0
        self._opportunity_count = 0
        self._last_eval_ns: int = 0

    def ingest_contract(self, contract: CanonicalContract) -> None:
        """
        Process a contract update.
        Triggers incremental recomputation for all pairs involving this contract.

        This is the hot path — must be as fast as possible.
        """
        self._contracts[contract.venue_contract_id] = contract

        # Find all pairs that involve this contract
        affected_pairs = self._contract_to_pairs.get(contract.venue_contract_id, set())

        if not affected_pairs:
            return

        # Recompute each affected pair
        start_ns = time.perf_counter_ns()
        for pair_id in affected_pairs:
            pair = self._pairs.get(pair_id)
            if pair:
                self._evaluate_pair(pair)
        self._last_eval_ns = time.perf_counter_ns() - start_ns

    def ingest_pair(self, pair: MatchedPair) -> None:
        """Register a new matched pair and trigger initial evaluation."""
        self._pairs[pair.pair_id] = pair
        self._contract_to_pairs[pair.kalshi_contract_id].add(pair.pair_id)
        self._contract_to_pairs[pair.polymarket_contract_id].add(pair.pair_id)

        # Immediate evaluation with current contract data
        self._evaluate_pair(pair)

    def get_opportunities(
        self,
        min_edge_bps: Optional[float] = None,
        min_confidence: Optional[float] = None,
        classes: Optional[list[OpportunityClass]] = None,
        max_count: int = 50,
    ) -> list[ArbOpportunity]:
        """Return current ranked opportunities with optional filters."""
        opps = list(self._opportunities.values())

        if min_edge_bps is not None:
            opps = [o for o in opps if o.net_edge_bps >= min_edge_bps]
        if min_confidence is not None:
            opps = [o for o in opps if o.match_confidence >= min_confidence]
        if classes:
            opps = [o for o in opps if o.opportunity_class in classes]

        return rank_opportunities(opps, max_count=max_count)

    def get_opportunity(self, pair_id: MatchPairId) -> Optional[ArbOpportunity]:
        return self._opportunities.get(pair_id)

    def remove_pair(self, pair_id: MatchPairId) -> None:
        """Remove a pair (e.g., after settlement)."""
        pair = self._pairs.pop(pair_id, None)
        if pair:
            self._contract_to_pairs[pair.kalshi_contract_id].discard(pair_id)
            self._contract_to_pairs[pair.polymarket_contract_id].discard(pair_id)
        self._opportunities.pop(pair_id, None)

    @property
    def stats(self) -> dict:
        return {
            "eval_count": self._eval_count,
            "opportunity_count": len(self._opportunities),
            "pair_count": len(self._pairs),
            "contract_count": len(self._contracts),
            "last_eval_us": self._last_eval_ns / 1000,
        }

    # ── Internal evaluation ───────────────────────────────────────────────────

    def _evaluate_pair(self, pair: MatchedPair) -> None:
        """
        Evaluate a matched pair against all strategies.
        Keep the best (highest net_edge) opportunity found.
        """
        kalshi = self._contracts.get(pair.kalshi_contract_id)
        polymarket = self._contracts.get(pair.polymarket_contract_id)

        if not kalshi or not polymarket:
            return

        self._eval_count += 1

        # Apply minimum quality gates before running strategies
        exec_cfg = self.config.execution
        risk_cfg = self.config.risk
        perf_cfg = self.config.performance

        k_age = kalshi.quote_age_ms
        p_age = polymarket.quote_age_ms

        if max(k_age, p_age) > risk_cfg.max_quote_age_ms:
            # Stale quotes — remove opportunity if it exists
            self._opportunities.pop(pair.pair_id, None)
            return

        if pair.confidence.score < risk_cfg.min_confidence:
            return

        # Run all enabled strategies, collect all valid opportunities
        candidate_opps: list[ArbOpportunity] = []

        for strategy in self._strategies:
            # Check if strategy is enabled
            strategy_enabled = getattr(
                exec_cfg,
                f"enable_{strategy.strategy_type.replace('-', '_')}",
                True,
            )
            if not strategy_enabled:
                continue

            try:
                opp = strategy.evaluate(pair, kalshi, polymarket)
            except Exception as e:
                log.warning(
                    "strategy_eval_error",
                    extra={"strategy": strategy.strategy_type, "error": str(e)},
                )
                continue

            if opp is None:
                continue

            # Apply minimum edge filter
            if opp.net_edge_bps < risk_cfg.min_edge_bps:
                continue

            candidate_opps.append(opp)

        # Select best opportunity using a two-key sort:
        #   Primary:   opportunity class rank (EXECUTABLE > THEORETICAL > PAPER_ONLY > ...)
        #   Secondary: net_edge_bps (higher is better)
        # This prevents a looser-model THEORETICAL from overriding a correctly locked EXECUTABLE.
        _class_rank = {
            OpportunityClass.EXECUTABLE: 4,
            OpportunityClass.THEORETICAL: 3,
            OpportunityClass.PAPER_ONLY: 2,
            OpportunityClass.AMBIGUOUS: 1,
            OpportunityClass.TOO_RISKY: 0,
        }
        best_opp: Optional[ArbOpportunity] = None
        if candidate_opps:
            best_opp = max(
                candidate_opps,
                key=lambda o: (_class_rank.get(o.opportunity_class, 0), o.net_edge_bps),
            )

        if best_opp:
            # Add event context
            best_opp.event_description = (
                f"{kalshi.away_team or '?'} @ {kalshi.home_team or '?'} "
                f"({kalshi.event_date})"
            )
            best_opp.market_description = (
                f"{kalshi.market_type.value}"
                + (f" {kalshi.line_value:+.1f}" if kalshi.line_value else "")
            )

            self._opportunities[pair.pair_id] = best_opp
            self._opportunity_count += 1

            # Emit to queue (non-blocking)
            try:
                self.opportunity_queue.put_nowait(best_opp)
            except asyncio.QueueFull:
                pass  # Consumer too slow; skip emit
        else:
            # No opportunity found — remove stale opportunity if present
            old = self._opportunities.get(pair.pair_id)
            if old:
                del self._opportunities[pair.pair_id]
