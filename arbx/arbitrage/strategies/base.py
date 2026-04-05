"""Base strategy interface."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

from arbx.core.models import ArbOpportunity, CanonicalContract, MatchedPair


class BaseStrategy(ABC):
    """
    Abstract arbitrage strategy.

    A strategy receives a matched pair + current contract snapshots
    and decides whether an exploitable opportunity exists.
    """

    @property
    @abstractmethod
    def strategy_type(self) -> str:
        ...

    @abstractmethod
    def evaluate(
        self,
        pair: MatchedPair,
        kalshi: CanonicalContract,
        polymarket: CanonicalContract,
        kalshi_complement: Optional[CanonicalContract] = None,
        polymarket_complement: Optional[CanonicalContract] = None,
    ) -> Optional[ArbOpportunity]:
        """
        Evaluate the matched pair for an arbitrage opportunity.
        Returns ArbOpportunity if one exists, None otherwise.
        """
        ...
