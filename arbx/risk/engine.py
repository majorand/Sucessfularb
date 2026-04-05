"""
Risk Engine.

First-class risk management with hard limits, circuit breakers, and
automated halt triggers. Risk controls are non-optional and cannot be
bypassed by execution code — all execution requests pass through here.

Risk state machine:
  GREEN → CAUTION → DANGER → HALTED

Transitions up (more restrictive) are automatic.
Transitions down (less restrictive) require explicit reset after review.
"""

from __future__ import annotations

import logging
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Optional

from arbx.core.config import RiskConfig
from arbx.core.models import ArbOpportunity, ArbPosition, RiskState
from arbx.core.types import Dollars, MatchPairId, MilliTimestamp

log = logging.getLogger(__name__)


@dataclass
class RiskCheckResult:
    """Result of a risk check."""
    approved: bool
    state: RiskState
    rejection_reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    max_allowed_size: Optional[float] = None


class RiskEngine:
    """
    Stateful risk engine.

    Maintains running totals and enforces hard limits.
    All pre-trade checks are synchronous for deterministic latency.
    """

    def __init__(self, config: RiskConfig) -> None:
        self.config = config
        self._state = RiskState.GREEN

        # Daily capital deployed (resets at UTC midnight)
        self._daily_capital_deployed = Dollars(0.0)
        self._day_start_epoch = self._current_day_epoch()

        # Current exposure by event
        self._event_exposure: dict[str, Dollars] = defaultdict(lambda: Dollars(0.0))

        # Current exposure by venue
        self._venue_exposure: dict[str, Dollars] = defaultdict(lambda: Dollars(0.0))

        # Total open exposure
        self._total_exposure = Dollars(0.0)

        # Open positions count
        self._open_positions = 0

        # Live orders count
        self._live_orders = 0

        # Unmatched leg notional (exposure in half-hedged state)
        self._unmatched_notional = Dollars(0.0)

        # Circuit breaker state
        self._consecutive_rejections = 0
        self._fill_mismatch_count = deque(maxlen=100)  # rolling window
        self._adapter_errors: dict[str, deque] = defaultdict(lambda: deque(maxlen=100))

        # Drawdown tracking
        self._daily_realized_pnl = Dollars(0.0)
        self._halt_reasons: list[str] = []

    @property
    def state(self) -> RiskState:
        return self._state

    def check_opportunity(
        self,
        opp: ArbOpportunity,
        current_positions: list[ArbPosition],
    ) -> RiskCheckResult:
        """
        Pre-trade risk check for an opportunity.
        Returns RiskCheckResult with approved=True if execution is permitted.

        All checks are hard limits unless noted as warnings.
        """
        self._refresh_daily_reset()
        rejections: list[str] = []
        warnings: list[str] = []

        # Hard block: system halted
        if self._state == RiskState.HALTED:
            return RiskCheckResult(
                approved=False,
                state=self._state,
                rejection_reasons=["system_halted: " + (self._halt_reasons[-1] if self._halt_reasons else "manual")],
            )

        # Hard limit: min edge
        if opp.net_edge_bps < self.config.min_edge_bps:
            rejections.append(f"edge_below_min: {opp.net_edge_bps:.1f}bps < {self.config.min_edge_bps}bps")

        # Hard limit: match confidence
        if opp.match_confidence < self.config.min_confidence:
            rejections.append(
                f"confidence_below_min: {opp.match_confidence:.3f} < {self.config.min_confidence}"
            )

        # Hard limit: quote age
        max_age = max(opp.buy_quote_age_ms, opp.sell_quote_age_ms)
        if max_age > self.config.max_quote_age_ms:
            rejections.append(f"quote_stale: {max_age}ms > {self.config.max_quote_age_ms}ms")

        # Hard limit: per-trade capital
        if opp.required_capital > self.config.max_capital_per_trade:
            rejections.append(
                f"capital_per_trade: {opp.required_capital:.2f} > {self.config.max_capital_per_trade:.2f}"
            )

        # Hard limit: daily capital
        projected_daily = self._daily_capital_deployed + opp.required_capital
        if projected_daily > self.config.max_daily_capital:
            rejections.append(
                f"daily_capital: {projected_daily:.2f} > {self.config.max_daily_capital:.2f}"
            )

        # Hard limit: simultaneous positions
        if self._open_positions >= self.config.max_simultaneous_positions:
            rejections.append(
                f"max_positions: {self._open_positions} >= {self.config.max_simultaneous_positions}"
            )

        # Hard limit: live orders
        if self._live_orders >= self.config.max_live_orders:
            rejections.append(
                f"max_live_orders: {self._live_orders} >= {self.config.max_live_orders}"
            )

        # Hard limit: duplicate opportunity (same pair already in flight)
        for pos in current_positions:
            if pos.pair_id == opp.pair_id and pos.is_open:
                rejections.append(f"duplicate_pair: {opp.pair_id}")
                break

        # Hard limit: total exposure
        projected_total = self._total_exposure + opp.required_capital
        if projected_total > self.config.max_total_exposure:
            rejections.append(
                f"total_exposure: {projected_total:.2f} > {self.config.max_total_exposure:.2f}"
            )

        # Hard limit: drawdown (only negative P&L counts as drawdown)
        if self._daily_realized_pnl < -self.config.max_daily_drawdown:
            rejections.append(
                f"daily_drawdown: {self._daily_realized_pnl:.2f} > {self.config.max_daily_drawdown:.2f}"
            )

        # Warning: minimum liquidity
        if opp.max_executable_size < self.config.min_liquidity_contracts:
            warnings.append(
                f"low_liquidity: {opp.max_executable_size:.0f} < {self.config.min_liquidity_contracts:.0f}"
            )

        # Warning: DANGER state reduces max size
        max_allowed_size = opp.max_executable_size
        if self._state == RiskState.DANGER:
            max_allowed_size = min(max_allowed_size, opp.max_executable_size * 0.25)
            warnings.append("size_reduced_danger_state")
        elif self._state == RiskState.CAUTION:
            max_allowed_size = min(max_allowed_size, opp.max_executable_size * 0.50)
            warnings.append("size_reduced_caution_state")

        if rejections:
            self._consecutive_rejections += 1
            self._check_circuit_breakers()
            return RiskCheckResult(
                approved=False,
                state=self._state,
                rejection_reasons=rejections,
                warnings=warnings,
                max_allowed_size=0.0,
            )

        self._consecutive_rejections = 0  # Reset on approval
        return RiskCheckResult(
            approved=True,
            state=self._state,
            warnings=warnings,
            max_allowed_size=max_allowed_size,
        )

    def record_order_placed(self, capital: Dollars, venue: str, event_key: str) -> None:
        """Called when an order is placed."""
        self._daily_capital_deployed = Dollars(self._daily_capital_deployed + capital)
        self._venue_exposure[venue] = Dollars(self._venue_exposure[venue] + capital)
        self._event_exposure[event_key] = Dollars(self._event_exposure[event_key] + capital)
        self._total_exposure = Dollars(self._total_exposure + capital)
        self._live_orders += 1
        self._update_state()

    def record_order_complete(self, capital: Dollars, venue: str, event_key: str) -> None:
        """Called when an order completes (filled, cancelled, or rejected)."""
        self._venue_exposure[venue] = Dollars(max(0.0, self._venue_exposure[venue] - capital))
        self._event_exposure[event_key] = Dollars(max(0.0, self._event_exposure[event_key] - capital))
        self._total_exposure = Dollars(max(0.0, self._total_exposure - capital))
        self._live_orders = max(0, self._live_orders - 1)
        self._update_state()

    def record_position_opened(self) -> None:
        self._open_positions += 1

    def record_position_closed(self, pnl: Dollars) -> None:
        self._open_positions = max(0, self._open_positions - 1)
        self._daily_realized_pnl = Dollars(self._daily_realized_pnl + pnl)
        self._update_state()

    def record_fill_mismatch(self) -> None:
        """Record a fill mismatch event (hedge leg failed)."""
        self._fill_mismatch_count.append(time.time())
        self._check_circuit_breakers()

    def record_adapter_error(self, venue: str) -> None:
        """Record an adapter error."""
        self._adapter_errors[venue].append(time.time())
        self._check_circuit_breakers()

    def record_unmatched_notional(self, notional: Dollars) -> None:
        """Record current unmatched leg exposure."""
        self._unmatched_notional = notional
        if notional > self.config.max_unmatched_leg_notional:
            self._transition_state(
                RiskState.DANGER,
                f"unmatched_notional: {notional:.2f} > {self.config.max_unmatched_leg_notional:.2f}",
            )

    def halt(self, reason: str) -> None:
        """Manual halt."""
        self._transition_state(RiskState.HALTED, f"manual_halt: {reason}")

    def reset_to_green(self) -> None:
        """Manually reset state to GREEN (requires human decision)."""
        if self._state == RiskState.HALTED:
            log.warning("risk_state_manual_reset_from_halted")
        self._state = RiskState.GREEN
        self._halt_reasons.clear()
        self._consecutive_rejections = 0

    def get_summary(self) -> dict:
        return {
            "state": self._state.value,
            "daily_capital_deployed": self._daily_capital_deployed,
            "daily_pnl": self._daily_realized_pnl,
            "total_exposure": self._total_exposure,
            "open_positions": self._open_positions,
            "live_orders": self._live_orders,
            "unmatched_notional": self._unmatched_notional,
            "halt_reasons": self._halt_reasons[-5:],
        }

    # ── Internal ──────────────────────────────────────────────────────────────

    def _update_state(self) -> None:
        """Update risk state based on current metrics."""
        # Compute thresholds
        capital_utilization = self._daily_capital_deployed / max(self.config.max_daily_capital, 1)
        exposure_utilization = self._total_exposure / max(self.config.max_total_exposure, 1)
        drawdown_utilization = max(0.0, -self._daily_realized_pnl) / max(self.config.max_daily_drawdown, 1)

        max_utilization = max(capital_utilization, exposure_utilization, drawdown_utilization)

        if self._state == RiskState.HALTED:
            return  # Can only exit halt via reset_to_green

        if max_utilization >= 1.0:
            self._transition_state(RiskState.HALTED, f"utilization_breach: {max_utilization:.2f}")
        elif max_utilization >= 0.80:
            self._transition_state(RiskState.DANGER, f"utilization_high: {max_utilization:.2f}")
        elif max_utilization >= 0.60:
            self._transition_state(RiskState.CAUTION, f"utilization_elevated: {max_utilization:.2f}")
        elif self._state in (RiskState.DANGER, RiskState.CAUTION):
            if max_utilization < 0.40:
                log.info("risk_state_recovering", extra={"utilization": max_utilization})
                self._state = RiskState.GREEN

    def _check_circuit_breakers(self) -> None:
        """Check circuit breaker conditions."""
        now = time.time()

        # Consecutive rejection breaker
        if self._consecutive_rejections >= self.config.max_consecutive_rejections:
            self._transition_state(
                RiskState.DANGER,
                f"consecutive_rejections: {self._consecutive_rejections}",
            )

        # Fill mismatch rate breaker
        recent_mismatches = sum(
            1 for t in self._fill_mismatch_count if now - t < 300  # last 5 minutes
        )
        if recent_mismatches >= 5:
            self._transition_state(
                RiskState.HALTED,
                f"fill_mismatch_spike: {recent_mismatches} in 5min",
            )

        # Adapter error rate breaker
        for venue, errors in self._adapter_errors.items():
            recent_errors = sum(1 for t in errors if now - t < 60)  # last 1 minute
            if recent_errors >= self.config.max_adapter_error_rate_1m:
                self._transition_state(
                    RiskState.DANGER,
                    f"adapter_error_spike: {venue} {recent_errors}/min",
                )

    def _transition_state(self, new_state: RiskState, reason: str) -> None:
        """Transition to a new risk state (only to more restrictive states)."""
        state_order = [
            RiskState.GREEN,
            RiskState.CAUTION,
            RiskState.DANGER,
            RiskState.HALTED,
        ]
        current_idx = state_order.index(self._state)
        new_idx = state_order.index(new_state)

        if new_idx > current_idx:
            old_state = self._state
            self._state = new_state
            self._halt_reasons.append(reason)
            log.warning(
                "risk_state_transition",
                extra={
                    "from": old_state.value,
                    "to": new_state.value,
                    "reason": reason,
                },
            )

    def _refresh_daily_reset(self) -> None:
        """Reset daily counters at UTC midnight."""
        today = self._current_day_epoch()
        if today != self._day_start_epoch:
            self._day_start_epoch = today
            self._daily_capital_deployed = Dollars(0.0)
            self._daily_realized_pnl = Dollars(0.0)
            log.info("risk_daily_counters_reset")

    @staticmethod
    def _current_day_epoch() -> int:
        """Current UTC day as Unix day (seconds // 86400)."""
        return int(time.time()) // 86400
