"""
Portfolio and P&L Tracker.

Maintains real-time state of all positions, computes P&L, and provides
portfolio-level summaries for the dashboard.
"""

from __future__ import annotations

import time
from collections import defaultdict
from typing import Optional

from arbx.core.models import ArbPosition, CanonicalContract, StrategyType
from arbx.core.types import Dollars, MilliTimestamp, PositionId, VenueContractId


class PortfolioTracker:
    """Tracks open/closed positions and computes P&L attribution."""

    def __init__(self) -> None:
        self._positions: dict[PositionId, ArbPosition] = {}
        self._closed_positions: list[ArbPosition] = []
        self._contract_prices: dict[VenueContractId, float] = {}

        # Aggregated stats
        self._total_realized_pnl = Dollars(0.0)
        self._total_fees = Dollars(0.0)
        self._total_slippage_cost = Dollars(0.0)
        self._wins = 0
        self._losses = 0

    def record_position(self, position: ArbPosition) -> None:
        """Record a new or updated position."""
        self._positions[position.position_id] = position

    def update_price(
        self,
        contract_id: VenueContractId,
        price: float,
    ) -> None:
        """Update mark price for unrealized P&L computation."""
        self._contract_prices[contract_id] = price
        self._recompute_unrealized()

    def close_position(
        self,
        position_id: PositionId,
        buy_exit_price: float,
        sell_exit_price: float,
    ) -> Dollars:
        """
        Mark a position as closed and compute realized P&L.

        For a direct binary arb:
          If both contracts resolve, one pays $1 and other pays $0.
          Realized P&L = $1 - entry_cost = gross_edge - fees.
        """
        pos = self._positions.get(position_id)
        if not pos:
            return Dollars(0.0)

        # Compute P&L based on exit prices
        buy_exit = buy_exit_price
        sell_exit = sell_exit_price
        buy_entry = float(pos.buy_leg.entry_price)
        buy_size = pos.buy_leg.size

        # For binary arb: P&L = (exit_combined - entry_combined) * size
        # exit_combined = buy_exit + sell_exit (should approach 1.0 on resolution)
        entry_cost = buy_entry + (float(pos.sell_leg.entry_price) if pos.sell_leg else 0.0)
        exit_value = buy_exit + sell_exit

        realized = Dollars((exit_value - entry_cost) * buy_size)
        fees = Dollars(pos.buy_leg.fees_paid + (pos.sell_leg.fees_paid if pos.sell_leg else 0.0))
        net_pnl = Dollars(realized - fees)

        pos.realized_pnl = net_pnl
        pos.total_fees = fees
        pos.is_open = False
        pos.closed_at_ms = MilliTimestamp(int(time.time() * 1000))

        # Update totals
        self._total_realized_pnl = Dollars(self._total_realized_pnl + net_pnl)
        self._total_fees = Dollars(self._total_fees + fees)

        if net_pnl > 0:
            self._wins += 1
        else:
            self._losses += 1

        # Move to closed
        self._closed_positions.append(pos)
        del self._positions[position_id]

        return net_pnl

    def get_open_positions(self) -> list[ArbPosition]:
        return [p for p in self._positions.values() if p.is_open]

    def get_closed_positions(self, limit: int = 100) -> list[ArbPosition]:
        return self._closed_positions[-limit:]

    def total_unrealized_pnl(self) -> Dollars:
        return Dollars(sum(p.unrealized_pnl for p in self._positions.values()))

    def total_realized_pnl(self) -> Dollars:
        return self._total_realized_pnl

    def summary(self) -> dict:
        open_positions = self.get_open_positions()
        total_exposure = sum(
            p.buy_leg.size * float(p.buy_leg.entry_price)
            for p in open_positions
        )
        return {
            "open_positions": len(open_positions),
            "closed_positions": len(self._closed_positions),
            "total_exposure": total_exposure,
            "realized_pnl": self._total_realized_pnl,
            "unrealized_pnl": self.total_unrealized_pnl(),
            "total_fees": self._total_fees,
            "wins": self._wins,
            "losses": self._losses,
            "win_rate": (
                self._wins / max(1, self._wins + self._losses)
            ),
        }

    def strategy_attribution(self) -> dict[str, dict]:
        """Break down P&L by strategy type."""
        by_strategy: dict[str, dict] = defaultdict(lambda: {
            "count": 0, "pnl": 0.0, "fees": 0.0,
        })

        for pos in self._closed_positions:
            key = pos.strategy.value
            by_strategy[key]["count"] += 1
            by_strategy[key]["pnl"] += float(pos.realized_pnl)
            by_strategy[key]["fees"] += float(pos.total_fees)

        return dict(by_strategy)

    def _recompute_unrealized(self) -> None:
        """Recompute unrealized P&L for all open positions."""
        for pos in self._positions.values():
            buy_cid = pos.buy_leg.contract_id
            sell_cid = pos.sell_leg.contract_id if pos.sell_leg else None

            buy_mark = self._contract_prices.get(buy_cid)
            sell_mark = self._contract_prices.get(sell_cid) if sell_cid else None

            if buy_mark is not None:
                buy_entry = float(pos.buy_leg.entry_price)
                buy_size = pos.buy_leg.size
                buy_unrealized = (buy_mark - buy_entry) * buy_size

                sell_unrealized = 0.0
                if sell_mark is not None and pos.sell_leg:
                    sell_entry = float(pos.sell_leg.entry_price)
                    sell_size = pos.sell_leg.size
                    sell_unrealized = (sell_mark - sell_entry) * sell_size

                pos.unrealized_pnl = Dollars(buy_unrealized + sell_unrealized - float(pos.total_fees))
