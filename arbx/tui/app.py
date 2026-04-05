"""
ARBX Main Terminal Application.

Built with Textual — the most advanced Python TUI framework.
Provides a futuristic, dense, professional trading terminal feel.

Layout:
  ┌─────────────────────────────────────────────────────────────┐
  │ ARBX v0.1  │  PAPER MODE  │  RISK: GREEN  │  PnL: +$0.00  │  ← Header
  ├───────────────────────────────────────────────────────────── │
  │  [Dashboard] [Opportunities] [Depth] [Positions] [Matches]   │  ← Tab bar
  ├──────────────────────────┬──────────────────────────────────┤
  │  Venue Health            │  Top Opportunities               │
  │  KALSHI  ●OK  2.1ms      │  #  Event         Edge   Score  │
  │  POLYMARKET  ●OK  3.4ms  │  1  LAL@BOS  85bps  92.4  EXEC  │
  ├──────────────────────────┴──────────────────────────────────┤
  │  Active Positions         Capital Deployed  PnL Today        │
  └─────────────────────────────────────────────────────────────┘
"""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any, Optional

from rich.text import Text
from textual import on, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Container, Horizontal, ScrollableContainer, Vertical
from textual.reactive import reactive
from textual.screen import Screen
from textual.widgets import (
    DataTable,
    Footer,
    Header,
    Label,
    Placeholder,
    Static,
    Tab,
    TabbedContent,
    TabPane,
)

from arbx.core.models import (
    AdapterHealth,
    AdapterHealthSnapshot,
    ArbOpportunity,
    ArbPosition,
    ExecutionMode,
    OpportunityClass,
    RiskState,
    SystemSnapshot,
)
from arbx.core.types import Dollars


def _edge_color(bps: float) -> str:
    if bps >= 80:
        return "edge-excellent"
    elif bps >= 40:
        return "edge-good"
    elif bps >= 20:
        return "edge-marginal"
    return "edge-poor"


def _risk_color(state: RiskState) -> str:
    return {
        RiskState.GREEN: "risk-green",
        RiskState.CAUTION: "risk-caution",
        RiskState.DANGER: "risk-danger",
        RiskState.HALTED: "risk-halted",
    }.get(state, "risk-green")


def _venue_color(health: AdapterHealth) -> str:
    return {
        AdapterHealth.OK: "venue-ok",
        AdapterHealth.DEGRADED: "venue-degraded",
        AdapterHealth.STALE: "venue-stale",
        AdapterHealth.DISCONNECTED: "venue-disconnected",
        AdapterHealth.ERROR: "venue-disconnected",
    }.get(health, "venue-disconnected")


def _pnl_color(val: float) -> str:
    if val > 0:
        return "pnl-positive"
    elif val < 0:
        return "pnl-negative"
    return "pnl-neutral"


def _opp_class_color(cls: OpportunityClass) -> str:
    return {
        OpportunityClass.EXECUTABLE: "opp-executable",
        OpportunityClass.THEORETICAL: "opp-theoretical",
        OpportunityClass.PAPER_ONLY: "opp-paper-only",
        OpportunityClass.AMBIGUOUS: "opp-ambiguous",
        OpportunityClass.TOO_RISKY: "opp-too-risky",
    }.get(cls, "opp-theoretical")


def _quote_age_str(age_ms: int) -> tuple[str, str]:
    """Return (display_string, css_class) for quote age."""
    if age_ms < 1000:
        return f"{age_ms}ms", "quote-fresh"
    elif age_ms < 3000:
        return f"{age_ms // 1000}s", "quote-aging"
    else:
        return f"{age_ms // 1000}s!", "quote-stale"


class VenueStatusWidget(Static):
    """Compact venue connectivity indicator."""

    def __init__(self, venue_name: str, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.venue_name = venue_name
        self._health: Optional[AdapterHealthSnapshot] = None

    def update_health(self, health: AdapterHealthSnapshot) -> None:
        self._health = health
        self.refresh()

    def render(self) -> Text:
        if not self._health:
            return Text(f"  {self.venue_name.upper():<12} ○ INIT", style="dim")

        h = self._health
        dot_color = _venue_color(h.health)

        status_char = {
            AdapterHealth.OK: "●",
            AdapterHealth.DEGRADED: "◐",
            AdapterHealth.STALE: "◑",
            AdapterHealth.DISCONNECTED: "○",
            AdapterHealth.ERROR: "✗",
        }.get(h.health, "○")

        t = Text()
        t.append(f"  {self.venue_name.upper():<12} ", style="bold white")
        t.append(f"{status_char} ", style=dot_color)
        t.append(f"{h.health.value.upper():<12}", style=dot_color)

        if h.p50_latency_ms > 0:
            t.append(f"  p50:{h.p50_latency_ms:.0f}ms", style="dim")
        if h.p99_latency_ms > 0:
            t.append(f"  p99:{h.p99_latency_ms:.0f}ms", style="dim")

        t.append(f"  contracts:{h.active_contracts}", style="dim")
        t.append(f"  stale:{h.stale_contract_count}", style="venue-stale" if h.stale_contract_count > 0 else "dim")
        t.append(f"  {h.message_rate_per_sec:.0f}msg/s", style="dim")

        return t


class OpportunityTableWidget(Static):
    """High-density opportunity ranking table."""

    MAX_DISPLAY = 20

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._opportunities: list[ArbOpportunity] = []

    def update_opportunities(self, opps: list[ArbOpportunity]) -> None:
        self._opportunities = opps[:self.MAX_DISPLAY]
        self.refresh()

    def render(self) -> Text:
        t = Text()

        # Column header
        t.append(
            f"  {'#':>2}  {'EVENT':<28}  {'STRAT':<10}  "
            f"{'EDGE':>7}  {'SCORE':>5}  {'FILL%':>5}  "
            f"{'SIZE':>6}  {'CONF':>5}  {'AGE':>5}  CLASS\n",
            style="bold #4fc3f7",
        )
        t.append("  " + "─" * 95 + "\n", style="dim")

        if not self._opportunities:
            t.append("  No opportunities detected\n", style="dim")
            return t

        for i, opp in enumerate(self._opportunities):
            # Event (truncated)
            event = (opp.event_description or "Unknown event")[:26]

            # Strategy abbreviation
            strat_abbrev = {
                "direct_binary": "DIR-BIN",
                "synthetic_inversion": "SYN-INV",
                "cross_venue_directional": "X-DIR",
                "stale_quote": "STALE",
            }.get(opp.strategy.value, opp.strategy.value[:8])

            # Edge
            edge_str = f"{opp.net_edge_bps:.0f}bps"
            edge_class = _edge_color(opp.net_edge_bps)

            # Fill probability
            fill_str = f"{opp.fill_probability * 100:.0f}%"

            # Quote age
            max_age = max(opp.buy_quote_age_ms, opp.sell_quote_age_ms)
            age_str, age_class = _quote_age_str(max_age)

            # Opportunity class badge
            cls_badge = {
                OpportunityClass.EXECUTABLE: "EXEC",
                OpportunityClass.THEORETICAL: "THEO",
                OpportunityClass.PAPER_ONLY: "PAPR",
                OpportunityClass.AMBIGUOUS: "AMBG",
                OpportunityClass.TOO_RISKY: "RISK",
            }.get(opp.opportunity_class, "?")
            cls_class = _opp_class_color(opp.opportunity_class)

            row_style = "bold white" if opp.opportunity_class == OpportunityClass.EXECUTABLE else "white"

            t.append(f"  {i+1:>2}  ", style="dim")
            t.append(f"{event:<28}  ", style=row_style)
            t.append(f"{strat_abbrev:<10}  ", style="strategy-direct-binary")
            t.append(f"{edge_str:>7}  ", style=edge_class)
            t.append(f"{opp.ranking_score:>5.1f}  ", style="bold white")
            t.append(f"{fill_str:>5}  ", style="dim")
            t.append(f"{opp.max_executable_size:>6.0f}  ", style="dim")
            t.append(f"{opp.match_confidence:>5.2f}  ", style="dim")
            t.append(f"{age_str:>5}  ", style=age_class)
            t.append(f"{cls_badge}", style=cls_class)
            t.append("\n")

        return t


class OrderBookWidget(Static):
    """Side-by-side order book depth display."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._kalshi_contract_id: Optional[str] = None
        self._poly_contract_id: Optional[str] = None
        self._kalshi_book: Optional[Any] = None
        self._poly_book: Optional[Any] = None

    def update_books(
        self,
        kalshi_book: Optional[Any],
        poly_book: Optional[Any],
    ) -> None:
        self._kalshi_book = kalshi_book
        self._poly_book = poly_book
        self.refresh()

    def render(self) -> Text:
        t = Text()
        depth = 8

        t.append("  KALSHI ORDERBOOK", style="bold #4fc3f7")
        t.append("                  ", style="")
        t.append("POLYMARKET ORDERBOOK\n", style="bold #4fc3f7")
        t.append("  " + "─" * 35 + "  " + "─" * 35 + "\n", style="dim")

        # Header row
        t.append(
            f"  {'SIZE':>8} {'PRICE':>8} {'DEPTH':>8}"
            f"     {'DEPTH':>8} {'PRICE':>8} {'SIZE':>8}\n",
            style="bold #4fc3f7",
        )

        k_asks = list(reversed(self._kalshi_book.asks[:depth])) if self._kalshi_book else []
        k_bids = self._kalshi_book.bids[:depth] if self._kalshi_book else []
        p_asks = list(reversed(self._poly_book.asks[:depth])) if self._poly_book else []
        p_bids = self._poly_book.bids[:depth] if self._poly_book else []

        # Pad to same length
        while len(k_asks) < depth:
            k_asks.insert(0, None)
        while len(p_asks) < depth:
            p_asks.insert(0, None)

        # Asks (reversed to show closest to mid first at bottom)
        for k_lvl, p_lvl in zip(k_asks, p_asks):
            k_depth_pct = 0.0
            p_depth_pct = 0.0

            if k_lvl:
                t.append(f"  {k_lvl.size:>8.0f} {k_lvl.price:>8.4f} {'':>8}", style="book-ask")
            else:
                t.append("  " + " " * 26, style="")

            t.append("  │  ", style="dim")

            if p_lvl:
                t.append(f"{'':>8} {p_lvl.price:>8.4f} {p_lvl.size:>8.0f}\n", style="book-ask")
            else:
                t.append(" " * 26 + "\n", style="")

        # Spread line
        k_spread = f"{self._kalshi_book.spread:.4f}" if self._kalshi_book and self._kalshi_book.spread else "─"
        p_spread = f"{self._poly_book.spread:.4f}" if self._poly_book and self._poly_book.spread else "─"

        t.append(f"  {'SPREAD':>8} {k_spread:>8} {'':>8}", style="book-mid")
        t.append("  ╪  ", style="bold #4fc3f7")
        t.append(f"{'':>8} {p_spread:>8} {'SPREAD':>8}\n", style="book-mid")

        # Bids
        for k_lvl, p_lvl in zip(k_bids, p_bids):
            if k_lvl:
                t.append(f"  {k_lvl.size:>8.0f} {k_lvl.price:>8.4f} {'':>8}", style="book-bid")
            else:
                t.append("  " + " " * 26, style="")

            t.append("  │  ", style="dim")

            if p_lvl:
                t.append(f"{'':>8} {p_lvl.price:>8.4f} {p_lvl.size:>8.0f}\n", style="book-bid")
            else:
                t.append(" " * 26 + "\n", style="")

        return t


class SystemStatsWidget(Static):
    """System performance statistics bar."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._snap: Optional[SystemSnapshot] = None

    def update_snapshot(self, snap: SystemSnapshot) -> None:
        self._snap = snap
        self.refresh()

    def render(self) -> Text:
        t = Text()
        t.append("  ", style="")

        if not self._snap:
            t.append("Initializing...", style="dim")
            return t

        s = self._snap

        # PnL
        total_pnl = float(s.realized_pnl) + float(s.unrealized_pnl)
        pnl_class = _pnl_color(total_pnl)
        t.append("PnL:", style="dim")
        t.append(f" ${total_pnl:+.2f}  ", style=pnl_class)

        # Realized
        t.append("Realized:", style="dim")
        t.append(f" ${float(s.realized_pnl):+.2f}  ", style=_pnl_color(float(s.realized_pnl)))

        # Capital deployed
        t.append("Capital:", style="dim")
        t.append(f" ${float(s.total_capital_deployed):.2f}  ", style="white")

        # Opportunity counts
        t.append("Opps:", style="dim")
        t.append(f" {s.opportunity_count}  ", style="white")
        t.append("Executable:", style="dim")
        t.append(f" {s.executable_opportunity_count}  ", style="opp-executable")

        # Positions
        t.append("Positions:", style="dim")
        t.append(f" {len(s.open_positions)}  ", style="white")

        # Risk state
        risk_class = _risk_color(s.risk_state)
        t.append("Risk:", style="dim")
        t.append(f" {s.risk_state.value.upper()}  ", style=risk_class)

        # Mode
        mode_class = "header-mode-live" if s.mode == ExecutionMode.LIVE_GUARDED else "header-mode-paper"
        t.append("Mode:", style="dim")
        t.append(f" {s.mode.value.upper()}", style=mode_class)

        return t


class PositionsWidget(Static):
    """Open positions summary panel."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._positions: list[ArbPosition] = []

    def update_positions(self, positions: list[ArbPosition]) -> None:
        self._positions = positions
        self.refresh()

    def render(self) -> Text:
        t = Text()

        t.append(
            f"  {'#':>2}  {'EVENT':<28}  {'STRATEGY':<12}  "
            f"{'SIZE':>6}  {'ENTRY':>6}  {'HEDGE':>5}  {'UNREALIZED':>10}  STATUS\n",
            style="bold #4fc3f7",
        )
        t.append("  " + "─" * 88 + "\n", style="dim")

        if not self._positions:
            t.append("  No open positions\n", style="dim")
            return t

        for i, pos in enumerate(self._positions[:15]):
            event = (pos.event_description or "Unknown")[:26]
            size = pos.buy_leg.size
            entry = float(pos.buy_leg.entry_price)

            hedge_str = "FULL" if pos.is_fully_hedged else ("PART" if pos.is_partially_hedged else "NONE")
            hedge_class = "exec-complete" if pos.is_fully_hedged else ("exec-partial" if pos.is_partially_hedged else "exec-failed")

            unreal = float(pos.unrealized_pnl)
            unreal_class = _pnl_color(unreal)

            t.append(f"  {i+1:>2}  ", style="dim")
            t.append(f"{event:<28}  ", style="white")
            t.append(f"{pos.strategy.value:<12}  ", style="strategy-direct-binary")
            t.append(f"{size:>6.0f}  ", style="white")
            t.append(f"{entry:>6.4f}  ", style="dim")
            t.append(f"{hedge_str:>5}  ", style=hedge_class)
            t.append(f"${unreal:>+9.2f}  ", style=unreal_class)
            t.append("OPEN\n", style="exec-filling")

        return t


class ArbxApp(App):
    """
    ARBX Terminal Application.

    The main Textual app. Receives live data from the engine
    via async queues and updates the display reactively.
    """

    CSS_PATH = Path(__file__).parent / "styles.tcss"

    BINDINGS = [
        Binding("q", "quit", "Quit", show=True),
        Binding("d", "tab_dashboard", "Dashboard", show=True),
        Binding("o", "tab_opportunities", "Opportunities", show=True),
        Binding("b", "tab_depth", "Book Depth", show=True),
        Binding("p", "tab_positions", "Positions", show=True),
        Binding("m", "tab_matches", "Matches", show=True),
        Binding("h", "toggle_halt", "Halt/Resume", show=False),
        Binding("r", "refresh_all", "Refresh", show=False),
    ]

    TITLE = "ARBX — Sports Prediction Market Arbitrage Engine"

    # Reactive state
    current_snapshot: reactive[Optional[SystemSnapshot]] = reactive(None)

    def __init__(
        self,
        snapshot_queue: asyncio.Queue[SystemSnapshot],
        opportunity_queue: asyncio.Queue[ArbOpportunity],
        refresh_ms: int = 250,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._snapshot_queue = snapshot_queue
        self._opportunity_queue = opportunity_queue
        self._refresh_ms = refresh_ms
        self._last_snapshot: Optional[SystemSnapshot] = None
        self._opportunities: list[ArbOpportunity] = []

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)

        with TabbedContent(id="main-tabs"):
            with TabPane("DASHBOARD [d]", id="tab-dashboard"):
                yield self._compose_dashboard()
            with TabPane("OPPORTUNITIES [o]", id="tab-opportunities"):
                yield self._compose_opportunities()
            with TabPane("DEPTH [b]", id="tab-depth"):
                yield self._compose_depth()
            with TabPane("POSITIONS [p]", id="tab-positions"):
                yield self._compose_positions()
            with TabPane("MATCHES [m]", id="tab-matches"):
                yield self._compose_matches()

        yield Footer()

    def _compose_dashboard(self) -> ComposeResult:
        yield Vertical(
            # Stats bar
            SystemStatsWidget(id="stats-widget", classes="panel"),
            # Venue health + top opportunities
            Horizontal(
                Vertical(
                    Label("─── VENUE CONNECTIVITY ─────────────────────", classes="panel-title"),
                    VenueStatusWidget("kalshi", id="kalshi-status"),
                    VenueStatusWidget("polymarket", id="poly-status"),
                    Label("", id="venue-spacer"),
                    Label("─── SYSTEM HEALTH ───────────────────────────", classes="panel-title"),
                    Label("  Eval latency:  ─", id="eval-latency"),
                    Label("  Pairs tracked: ─", id="pair-count"),
                    Label("  Contracts:     ─", id="contract-count"),
                    classes="panel",
                    id="venue-panel",
                ),
                Vertical(
                    Label("─── TOP OPPORTUNITIES ────────────────────────────────────────────────────────────────────", classes="panel-title"),
                    ScrollableContainer(
                        OpportunityTableWidget(id="dashboard-opp-table"),
                        id="dashboard-opp-scroll",
                    ),
                    classes="panel",
                    id="opp-panel",
                ),
                id="dashboard-middle",
            ),
            id="dashboard-container",
        )

    def _compose_opportunities(self) -> ComposeResult:
        yield Vertical(
            Label("─── LIVE OPPORTUNITY MONITOR ─────────────────────────────────────────────────────────────────────", classes="panel-title"),
            ScrollableContainer(
                OpportunityTableWidget(id="full-opp-table"),
                id="full-opp-scroll",
            ),
            classes="panel",
        )

    def _compose_depth(self) -> ComposeResult:
        yield Vertical(
            Label("─── CROSS-VENUE ORDER BOOK DEPTH ────────────────────────────────────────────────────────────────", classes="panel-title"),
            ScrollableContainer(
                OrderBookWidget(id="book-widget"),
                id="book-scroll",
            ),
            classes="panel",
        )

    def _compose_positions(self) -> ComposeResult:
        yield Vertical(
            Label("─── OPEN POSITIONS ──────────────────────────────────────────────────────────────────────────────", classes="panel-title"),
            ScrollableContainer(
                PositionsWidget(id="positions-widget"),
                id="positions-scroll",
            ),
            classes="panel",
        )

    def _compose_matches(self) -> ComposeResult:
        yield Vertical(
            Label("─── CONTRACT MATCH DIAGNOSTICS ──────────────────────────────────────────────────────────────────", classes="panel-title"),
            Placeholder("Match diagnostics — select an opportunity to inspect"),
            classes="panel",
        )

    async def on_mount(self) -> None:
        """Start background data ingestion workers."""
        self._update_worker = self.set_interval(
            self._refresh_ms / 1000.0,
            self._refresh_display,
        )
        self._snapshot_worker = self.set_interval(0.1, self._drain_queues)

    async def _drain_queues(self) -> None:
        """Drain snapshot and opportunity queues without blocking."""
        # Drain snapshot queue
        drained = 0
        while not self._snapshot_queue.empty() and drained < 5:
            try:
                snap = self._snapshot_queue.get_nowait()
                self._last_snapshot = snap
                drained += 1
            except asyncio.QueueEmpty:
                break

        # Drain opportunity queue
        drained = 0
        new_opps: dict[str, ArbOpportunity] = {
            o.opportunity_id: o for o in self._opportunities
        }
        while not self._opportunity_queue.empty() and drained < 20:
            try:
                opp = self._opportunity_queue.get_nowait()
                new_opps[opp.opportunity_id] = opp
                drained += 1
            except asyncio.QueueEmpty:
                break

        if drained > 0:
            # Keep only recent opportunities (last 60s)
            now_ms = int(time.time() * 1000)
            self._opportunities = [
                o for o in new_opps.values()
                if now_ms - o.detected_at_ms < 60_000
            ]

    async def _refresh_display(self) -> None:
        """Update all visible widgets."""
        snap = self._last_snapshot
        opps = sorted(self._opportunities, key=lambda o: o.ranking_score, reverse=True)

        # Update stats widget
        if snap:
            stats_widget = self.query_one("#stats-widget", SystemStatsWidget)
            stats_widget.update_snapshot(snap)

            # Update venue health
            k_health = snap.adapters.get("kalshi")
            p_health = snap.adapters.get("polymarket")

            if k_health:
                self.query_one("#kalshi-status", VenueStatusWidget).update_health(k_health)
            if p_health:
                self.query_one("#poly-status", VenueStatusWidget).update_health(p_health)

            # Update positions
            pos_widget = self.query_one("#positions-widget", PositionsWidget)
            pos_widget.update_positions(snap.open_positions)

        # Update opportunity tables
        if opps:
            for table_id in ("#dashboard-opp-table", "#full-opp-table"):
                try:
                    widget = self.query_one(table_id, OpportunityTableWidget)
                    widget.update_opportunities(opps)
                except Exception:
                    pass

    def action_tab_dashboard(self) -> None:
        self.query_one("#main-tabs", TabbedContent).active = "tab-dashboard"

    def action_tab_opportunities(self) -> None:
        self.query_one("#main-tabs", TabbedContent).active = "tab-opportunities"

    def action_tab_depth(self) -> None:
        self.query_one("#main-tabs", TabbedContent).active = "tab-depth"

    def action_tab_positions(self) -> None:
        self.query_one("#main-tabs", TabbedContent).active = "tab-positions"

    def action_tab_matches(self) -> None:
        self.query_one("#main-tabs", TabbedContent).active = "tab-matches"

    def action_toggle_halt(self) -> None:
        """Emergency halt toggle (H key)."""
        # This would connect to risk engine in a real implementation
        self.notify("HALT requested — check risk engine state", severity="warning")

    def action_refresh_all(self) -> None:
        self.refresh()
