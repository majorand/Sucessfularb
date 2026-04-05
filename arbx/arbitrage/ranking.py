"""
Opportunity ranking model.

Produces a [0, 100] composite score for each opportunity, incorporating:
  - Net edge
  - Fill probability
  - Match confidence
  - Liquidity
  - Quote freshness
  - Venue health factor
  - Execution risk

Score weights are tunable and documented.
"""

from __future__ import annotations

import math
from typing import Optional

from arbx.core.models import ArbOpportunity, OpportunityClass


class OpportunityRanker:
    """
    Ranks arbitrage opportunities by composite expected quality.

    The composite score is designed to surface opportunities that:
      1. Have real, executable edge (not just theoretical)
      2. Have high fill probability on both legs
      3. Are based on confident match decisions
      4. Are based on fresh quotes
      5. Have manageable execution risk
    """

    def score(self, opp: ArbOpportunity) -> float:
        """
        Compute composite [0, 100] ranking score.

        Decomposition:
          edge_component     (40%): net edge quality
          fill_component     (25%): fill probability
          confidence_comp    (20%): match confidence
          freshness_comp     (10%): quote age penalty
          liquidity_comp      (5%): depth available
        """
        edge_score = self._edge_score(opp)
        fill_score = self._fill_score(opp)
        confidence_score = self._confidence_score(opp)
        freshness_score = self._freshness_score(opp)
        liquidity_score = self._liquidity_score(opp)

        composite = (
            edge_score * 0.40
            + fill_score * 0.25
            + confidence_score * 0.20
            + freshness_score * 0.10
            + liquidity_score * 0.05
        )

        # Class multipliers
        class_multipliers = {
            OpportunityClass.EXECUTABLE: 1.0,
            OpportunityClass.THEORETICAL: 0.7,
            OpportunityClass.PAPER_ONLY: 0.5,
            OpportunityClass.AMBIGUOUS: 0.3,
            OpportunityClass.TOO_RISKY: 0.1,
        }
        multiplier = class_multipliers.get(opp.opportunity_class, 0.5)

        return min(100.0, composite * multiplier)

    def _edge_score(self, opp: ArbOpportunity) -> float:
        """
        Map net edge in basis points to [0, 100].
        Reference scale: 100 bps = 100 score.
        Uses log scaling to compress large edges.
        """
        bps = opp.net_edge_bps
        if bps <= 0:
            return 0.0
        # Log scale: score = 25 * ln(1 + bps/10)
        # At 10bps: ~17, 50bps: ~40, 100bps: ~55, 500bps: ~85
        return min(100.0, 25.0 * math.log1p(bps / 10.0))

    def _fill_score(self, opp: ArbOpportunity) -> float:
        """Map fill probability [0, 1] to [0, 100]."""
        fp = opp.fill_probability
        if fp <= 0:
            return 0.0
        # Penalize low fill probability non-linearly
        # score = 100 * fp^1.5
        return min(100.0, 100.0 * (fp ** 1.5))

    def _confidence_score(self, opp: ArbOpportunity) -> float:
        """Map match confidence [0, 1] to [0, 100], with steep penalty below 0.85."""
        conf = opp.match_confidence
        if conf < 0.7:
            return conf * 30.0  # Very low score for uncertain matches
        elif conf < 0.85:
            return 30.0 + (conf - 0.7) / 0.15 * 30.0  # Linear ramp to 60
        else:
            return 60.0 + (conf - 0.85) / 0.15 * 40.0  # Linear ramp to 100

    def _freshness_score(self, opp: ArbOpportunity) -> float:
        """Score quote freshness. Older quotes → lower score."""
        max_age_ms = max(opp.buy_quote_age_ms, opp.sell_quote_age_ms)

        if max_age_ms <= 500:
            return 100.0
        elif max_age_ms <= 1000:
            return 85.0
        elif max_age_ms <= 2000:
            return 70.0
        elif max_age_ms <= 5000:
            return 40.0
        elif max_age_ms <= 10_000:
            return 15.0
        else:
            return 0.0

    def _liquidity_score(self, opp: ArbOpportunity) -> float:
        """Score based on available executable size."""
        size = opp.max_executable_size
        if size <= 0:
            return 0.0
        elif size < 10:
            return size * 5.0  # Linear up to 50 at 10 contracts
        elif size < 100:
            return 50.0 + (size - 10) / 90 * 30.0  # 50-80 range
        else:
            return 80.0 + min(20.0, math.log10(size / 100) * 20.0)


def rank_opportunities(
    opportunities: list[ArbOpportunity],
    max_count: int = 50,
) -> list[ArbOpportunity]:
    """
    Rank and filter a list of opportunities.
    Updates the ranking_score field in-place.
    Returns sorted list (highest score first), limited to max_count.
    """
    ranker = OpportunityRanker()

    for opp in opportunities:
        opp.ranking_score = ranker.score(opp)

    # Sort by score descending
    ranked = sorted(opportunities, key=lambda o: o.ranking_score, reverse=True)
    return ranked[:max_count]
