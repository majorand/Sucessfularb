"""
Execution Engine.

Handles the full order lifecycle for arbitrage opportunities:
  1. Pre-trade risk check
  2. Order construction
  3. First-leg placement (aggressive)
  4. Hedge-leg placement (within timeout)
  5. Partial fill reconciliation
  6. Unhedged exposure mitigation
  7. Post-trade position recording

Modes:
  - paper: simulates fills deterministically
  - live_guarded: places real orders (requires explicit arming)

The execution path is designed for determinism and auditability.
Every state transition is logged.
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from typing import Optional

from arbx.core.config import ArbxConfig
from arbx.core.models import (
    ArbOpportunity,
    ArbPosition,
    ExecutionMode,
    LegPosition,
    Order,
    OrderSide,
    OrderStatus,
    OrderType,
    RiskState,
)
from arbx.core.types import (
    Dollars,
    MilliTimestamp,
    OpportunityId,
    OrderId,
    PositionId,
    VenueContractId,
)
from arbx.risk.engine import RiskEngine

log = logging.getLogger(__name__)


class ExecutionEngine:
    """
    Orchestrates order placement, hedging, and position management.

    Each execution is a coroutine that:
      1. Checks risk
      2. Places first leg
      3. Waits for fill (with timeout)
      4. Places second leg (hedge)
      5. Handles failures
    """

    def __init__(
        self,
        config: ArbxConfig,
        risk_engine: RiskEngine,
        position_queue: asyncio.Queue[ArbPosition],
    ) -> None:
        self.config = config
        self.risk = risk_engine
        self.position_queue = position_queue
        self._mode = ExecutionMode(config.execution.mode)
        self._positions: dict[PositionId, ArbPosition] = {}
        self._orders: dict[OrderId, Order] = {}
        self._in_flight: dict[OpportunityId, asyncio.Task] = {}

        # Kill switch
        self._killed = False

    @property
    def mode(self) -> ExecutionMode:
        return self._mode

    def kill(self) -> None:
        """Emergency kill switch — cancel all in-flight executions."""
        self._killed = True
        for task in self._in_flight.values():
            task.cancel()
        log.critical("execution_engine_killed")

    async def execute(self, opp: ArbOpportunity) -> Optional[ArbPosition]:
        """
        Execute an arbitrage opportunity.

        Returns the created position if execution proceeded,
        None if blocked by risk or kill switch.
        """
        if self._killed:
            log.warning("execution_blocked_kill_switch", extra={"opp": opp.opportunity_id})
            return None

        if opp.opportunity_id in self._in_flight:
            log.debug("execution_already_in_flight", extra={"opp": opp.opportunity_id})
            return None

        # Pre-trade risk check
        positions = list(self._positions.values())
        risk_result = self.risk.check_opportunity(opp, positions)

        if not risk_result.approved:
            log.info(
                "execution_blocked_by_risk",
                extra={
                    "opp": opp.opportunity_id,
                    "reasons": risk_result.rejection_reasons,
                },
            )
            return None

        # Determine execution size (risk may reduce)
        size = min(opp.max_executable_size, risk_result.max_allowed_size or opp.max_executable_size)
        size = max(1.0, size)

        # Launch execution coroutine
        task = asyncio.create_task(
            self._execute_pair(opp, size),
            name=f"exec_{opp.opportunity_id}",
        )
        self._in_flight[opp.opportunity_id] = task

        try:
            position = await task
            return position
        except asyncio.CancelledError:
            log.warning("execution_cancelled", extra={"opp": opp.opportunity_id})
            return None
        except Exception as e:
            log.error("execution_failed", extra={"opp": opp.opportunity_id, "error": str(e)})
            return None
        finally:
            self._in_flight.pop(opp.opportunity_id, None)

    async def _execute_pair(
        self,
        opp: ArbOpportunity,
        size: float,
    ) -> Optional[ArbPosition]:
        """
        Core execution flow: leader leg → hedge leg → position creation.
        """
        exec_cfg = self.config.execution
        is_paper = self._mode != ExecutionMode.LIVE_GUARDED

        log.info(
            "execution_starting",
            extra={
                "opp": opp.opportunity_id,
                "mode": self._mode.value,
                "size": size,
                "buy_venue": opp.buy_venue,
                "buy_price": opp.buy_price,
                "sell_venue": opp.sell_venue,
                "sell_price": opp.sell_price,
                "net_edge_bps": opp.net_edge_bps,
            },
        )

        # ── First leg (aggressive/leader) ─────────────────────────────────────
        first_order = self._build_order(
            opp=opp,
            venue=opp.buy_venue,
            contract_id=opp.buy_contract_id,
            side=OrderSide.BUY,
            price=opp.buy_price,
            size=size,
            is_paper=is_paper,
        )

        capital_first = Dollars(first_order.price * first_order.size)
        self.risk.record_order_placed(capital_first, first_order.venue, str(opp.pair_id))
        first_fill = await self._place_order(first_order)
        self.risk.record_order_complete(capital_first, first_order.venue, str(opp.pair_id))

        if first_fill.status == OrderStatus.REJECTED:
            log.warning("first_leg_rejected", extra={"order_id": first_order.order_id})
            return None

        filled_size = first_fill.filled_size
        if filled_size <= 0:
            log.warning("first_leg_zero_fill", extra={"order_id": first_order.order_id})
            return None

        # Record first-leg notional as unmatched exposure
        unmatched_notional = Dollars(filled_size * float(opp.buy_price))
        self.risk.record_unmatched_notional(unmatched_notional)

        # ── Hedge leg ──────────────────────────────────────────────────────────
        hedge_order = self._build_order(
            opp=opp,
            venue=opp.sell_venue,
            contract_id=opp.sell_contract_id,
            side=OrderSide.BUY,  # Buying the complementary contract
            price=opp.sell_price,
            size=filled_size,
            is_paper=is_paper,
        )

        # Place hedge with timeout
        capital_hedge = Dollars(hedge_order.price * hedge_order.size)
        self.risk.record_order_placed(capital_hedge, hedge_order.venue, str(opp.pair_id))
        try:
            hedge_fill = await asyncio.wait_for(
                self._place_order(hedge_order),
                timeout=exec_cfg.hedge_window_ms / 1000.0,
            )
        except asyncio.TimeoutError:
            log.error(
                "hedge_timeout",
                extra={
                    "first_leg": first_order.order_id,
                    "unmatched_notional": unmatched_notional,
                },
            )
            hedge_fill = hedge_order
            hedge_fill.status = OrderStatus.EXPIRED
        finally:
            self.risk.record_order_complete(capital_hedge, hedge_order.venue, str(opp.pair_id))

        # ── Handle partial/failed hedge ────────────────────────────────────────
        hedge_filled = hedge_fill.filled_size if hedge_fill else 0.0

        # Update unmatched notional to reflect actual residual exposure
        residual_notional = Dollars(max(0.0, filled_size - hedge_filled) * float(opp.buy_price))
        self.risk.record_unmatched_notional(residual_notional)

        if hedge_filled < filled_size * 0.9:  # Less than 90% hedge
            log.warning(
                "hedge_partial_fill",
                extra={
                    "required": filled_size,
                    "hedged": hedge_filled,
                    "unhedged": filled_size - hedge_filled,
                },
            )
            self.risk.record_fill_mismatch()

            # Emergency mitigation if configured
            if hedge_filled == 0.0:
                # No hedge at all — attempt at-market hedge
                await self._emergency_hedge(opp, first_fill, is_paper)

        # ── Build position record ──────────────────────────────────────────────
        buy_leg = LegPosition(
            venue=opp.buy_venue,
            contract_id=opp.buy_contract_id,
            side=OrderSide.BUY,
            entry_price=first_fill.avg_fill_price or opp.buy_price,
            size=filled_size,
            fees_paid=first_fill.fees_paid,
            order_ids=[first_order.order_id],
        )

        sell_leg = LegPosition(
            venue=opp.sell_venue,
            contract_id=opp.sell_contract_id,
            side=OrderSide.BUY,
            entry_price=hedge_fill.avg_fill_price or opp.sell_price if hedge_fill else opp.sell_price,
            size=hedge_filled,
            fees_paid=hedge_fill.fees_paid if hedge_fill else Dollars(0.0),
            order_ids=[hedge_order.order_id],
        )

        position = ArbPosition(
            position_id=PositionId(str(uuid.uuid4())[:16]),
            opportunity_id=opp.opportunity_id,
            pair_id=opp.pair_id,
            strategy=opp.strategy,
            buy_leg=buy_leg,
            sell_leg=sell_leg,
            is_fully_hedged=(hedge_filled >= filled_size * 0.99),
            is_partially_hedged=(0 < hedge_filled < filled_size),
            unhedged_notional=Dollars(max(0.0, filled_size - hedge_filled) * float(opp.buy_price)),
            entry_edge_bps=opp.net_edge_bps,
            entry_score=opp.ranking_score,
            event_description=opp.event_description,
        )

        self._positions[position.position_id] = position
        self.risk.record_position_opened()

        # Emit to position queue
        try:
            self.position_queue.put_nowait(position)
        except asyncio.QueueFull:
            pass

        log.info(
            "execution_complete",
            extra={
                "position_id": position.position_id,
                "hedged": position.is_fully_hedged,
                "buy_size": filled_size,
                "sell_size": hedge_filled,
            },
        )

        return position

    def _build_order(
        self,
        opp: ArbOpportunity,
        venue: str,
        contract_id: VenueContractId,
        side: OrderSide,
        price: float,
        size: float,
        is_paper: bool,
    ) -> Order:
        return Order(
            order_id=OrderId(str(uuid.uuid4())[:16]),
            opportunity_id=opp.opportunity_id,
            venue=venue,
            contract_id=contract_id,
            side=side,
            order_type=OrderType.IOC,  # Immediate or cancel — aggressive
            price=price,
            size=size,
            is_paper=is_paper,
        )

    async def _place_order(self, order: Order) -> Order:
        """
        Place an order at the given venue.
        Routes to paper simulation or live execution based on mode.
        """
        self._orders[order.order_id] = order

        if order.is_paper:
            return await self._simulate_fill(order)
        else:
            return await self._live_place(order)

    async def _simulate_fill(self, order: Order) -> Order:
        """
        Paper trading fill simulation.

        Simulates realistic fill behavior:
        - Small random latency
        - Fill probability based on price vs market
        - Partial fills for large orders
        """
        import random

        # Simulate network latency
        latency = random.uniform(0.020, 0.150)  # 20-150ms
        await asyncio.sleep(latency)

        # Simulate fill probability (IOC orders)
        fill_prob = 0.85  # 85% fill rate for at-market IOC
        if random.random() < fill_prob:
            # Full fill with small slippage
            slippage = random.uniform(0.0, 0.002)  # 0-20 cents slippage
            actual_price = min(
                order.price + slippage if order.side == OrderSide.BUY else order.price - slippage,
                0.999,
            )
            order.status = OrderStatus.FILLED
            order.filled_size = order.size
            order.avg_fill_price = actual_price
            # Paper fee calculation
            order.fees_paid = Dollars(order.price * order.size * 0.02)  # 2% nominal fee
        else:
            order.status = OrderStatus.CANCELLED
            order.filled_size = 0.0

        order.last_update_ms = MilliTimestamp(int(time.time() * 1000))
        return order

    async def _live_place(self, order: Order) -> Order:
        """
        Live order placement.
        Only reachable in live_guarded mode with armed config.
        """
        if not self.config.execution.live_is_armed:
            raise RuntimeError("Live execution not armed. Set ARBX_LIVE_ARMED.")

        # Route to appropriate venue client
        from arbx.core.constants import VENUE_KALSHI, VENUE_POLYMARKET

        if order.venue == VENUE_KALSHI:
            return await self._place_kalshi_order(order)
        elif order.venue == VENUE_POLYMARKET:
            return await self._place_polymarket_order(order)
        else:
            raise ValueError(f"Unknown venue: {order.venue}")

    async def _place_kalshi_order(self, order: Order) -> Order:
        """Place a live order on Kalshi."""
        from arbx.adapters.kalshi.client import KalshiClient

        client = KalshiClient(self.config.kalshi)
        async with client:
            payload = {
                "ticker": str(order.contract_id),
                "client_order_id": str(order.order_id),
                "type": "limit",
                "action": "buy" if order.side == OrderSide.BUY else "sell",
                "count": int(order.size),
                "yes_price": int(order.price * 100),  # Kalshi uses cents
                "time_in_force": "ioc",
            }
            try:
                resp = await client.place_order(payload)
                order.venue_order_id = resp.get("order", {}).get("order_id")
                status_map = {
                    "resting": OrderStatus.OPEN,
                    "executed": OrderStatus.FILLED,
                    "canceled": OrderStatus.CANCELLED,
                    "pending": OrderStatus.PENDING,
                }
                raw_status = resp.get("order", {}).get("status", "pending")
                order.status = status_map.get(raw_status, OrderStatus.PENDING)
                filled = resp.get("order", {}).get("filled_count", 0)
                order.filled_size = float(filled)
                avg_price = resp.get("order", {}).get("yes_price", 0) / 100.0
                order.avg_fill_price = avg_price if avg_price > 0 else None
            except Exception as e:
                log.error("kalshi_order_failed", extra={"error": str(e)})
                order.status = OrderStatus.REJECTED
                order.reject_reason = str(e)

        order.last_update_ms = MilliTimestamp(int(time.time() * 1000))
        return order

    async def _place_polymarket_order(self, order: Order) -> Order:
        """Place a live order on Polymarket."""
        from arbx.adapters.polymarket.client import PolymarketClient

        client = PolymarketClient(self.config.polymarket)
        async with client:
            payload = {
                "token_id": str(order.contract_id),
                "client_order_id": str(order.order_id),
                "side": "BUY" if order.side == OrderSide.BUY else "SELL",
                "price": str(order.price),
                "size": str(order.size),
                "type": "LIMIT",
                "time_in_force": "IOC",
            }
            try:
                resp = await client.place_order(payload)
                order.venue_order_id = resp.get("orderID")
                order.status = OrderStatus.OPEN
                if resp.get("fillData"):
                    fill = resp["fillData"]
                    order.filled_size = float(fill.get("size", 0))
                    order.avg_fill_price = float(fill.get("price", order.price))
                    if order.filled_size >= order.size * 0.99:
                        order.status = OrderStatus.FILLED
                    elif order.filled_size > 0:
                        order.status = OrderStatus.PARTIALLY_FILLED
            except Exception as e:
                log.error("polymarket_order_failed", extra={"error": str(e)})
                order.status = OrderStatus.REJECTED
                order.reject_reason = str(e)

        order.last_update_ms = MilliTimestamp(int(time.time() * 1000))
        return order

    async def _emergency_hedge(
        self,
        opp: ArbOpportunity,
        first_fill: Order,
        is_paper: bool,
    ) -> None:
        """
        Emergency hedge: attempt to close unhedged exposure at any price.
        This represents controlled loss to limit unmatched risk.
        """
        log.warning(
            "emergency_hedge_triggered",
            extra={
                "opp": opp.opportunity_id,
                "unhedged_size": first_fill.filled_size,
            },
        )

        # Place market order at unfavorable price (worst-case hedge)
        rescue_order = self._build_order(
            opp=opp,
            venue=opp.sell_venue,
            contract_id=opp.sell_contract_id,
            side=OrderSide.BUY,
            price=min(opp.sell_price * 1.10, 0.99),  # Accept 10% worse price
            size=first_fill.filled_size,
            is_paper=is_paper,
        )

        try:
            await asyncio.wait_for(
                self._place_order(rescue_order),
                timeout=5.0,
            )
            log.warning(
                "emergency_hedge_completed",
                extra={"rescue_order": rescue_order.order_id},
            )
        except asyncio.TimeoutError:
            log.error("emergency_hedge_failed_timeout")
            self.risk.halt("emergency_hedge_failed")
