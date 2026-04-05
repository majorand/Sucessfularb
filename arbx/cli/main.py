"""
ARBX CLI — Main entry point.

All subcommands are registered here.
Run `arbx --help` for usage.

Available commands:
  arbx monitor   — Launch full TUI dashboard (default mode)
  arbx scan      — Headless scan with console output
  arbx paper     — Paper trading mode with TUI
  arbx execute   — Live execution (requires --live flag and armed config)
  arbx replay    — Replay recorded snapshots
  arbx backtest  — Run backtesting across strategy configs
  arbx positions — Show current positions
  arbx pnl       — Show P&L summary
  arbx health    — System health check
  arbx match     — Show match diagnostics
  arbx config    — Show current configuration
  arbx doctor    — Run diagnostic checks
"""

from __future__ import annotations

import asyncio
import logging
import os
import sys
from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from arbx import __version__

# Use uvloop for better async performance
try:
    import uvloop
    asyncio.set_event_loop_policy(uvloop.EventLoopPolicy())
    _HAS_UVLOOP = True
except ImportError:
    _HAS_UVLOOP = False

app = typer.Typer(
    name="arbx",
    help="Ultra-low-latency sports prediction market arbitrage engine",
    add_completion=False,
    rich_markup_mode="rich",
)

console = Console(stderr=True)


def _banner() -> None:
    """Print the ARBX startup banner."""
    console.print(
        Panel.fit(
            Text.assemble(
                (" ARBX ", "bold cyan"),
                (f"v{__version__}", "dim cyan"),
                ("\n", ""),
                ("Sports Prediction Market Arbitrage Engine", "white"),
                ("\n", ""),
                ("Kalshi × Polymarket", "dim white"),
            ),
            border_style="bright_blue",
            padding=(0, 2),
        )
    )

    if _HAS_UVLOOP:
        console.print("[dim]  Runtime: Python + uvloop (optimized)[/dim]")
    else:
        console.print("[yellow]  Note: uvloop not installed. Install for better performance.[/yellow]")


def _load_config(profile: Optional[str] = None) -> "ArbxConfig":
    from arbx.core.config import ArbxConfig, reset_config
    reset_config()
    config = ArbxConfig()
    if profile:
        config.profile = profile
    return config


def _setup_logging(config: "ArbxConfig") -> None:
    from arbx.observability.logging import configure_logging
    configure_logging(
        level=config.logging.log_level,
        json_output=config.logging.log_json,
        log_dir=config.logging.log_dir,
    )


@app.command("monitor")
def cmd_monitor(
    sports: str = typer.Option(
        "",
        "--sports",
        help="Comma-separated sports filter (nba,nfl,mlb,nhl). Empty = all.",
    ),
    refresh_ms: int = typer.Option(
        250,
        "--refresh-ms",
        help="TUI refresh rate in milliseconds",
    ),
    profile: str = typer.Option("paper", "--profile", "-p", help="Config profile"),
    record: bool = typer.Option(False, "--record", help="Record market snapshots to JSONL"),
) -> None:
    """
    [bold cyan]Launch the full ARBX trading terminal.[/bold cyan]

    Starts real-time data ingestion from both venues and displays
    the futuristic TUI dashboard.

    Example:
      arbx monitor --sports nba,nfl --refresh-ms 200
    """
    _banner()
    config = _load_config(profile)
    _setup_logging(config)

    if sports:
        sport_list = [s.strip().lower() for s in sports.split(",")]
        config.kalshi.sports_filter = sport_list
        config.polymarket.sports_filter = sport_list

    asyncio.run(_run_monitor(config, refresh_ms, record))


async def _run_monitor(config: "ArbxConfig", refresh_ms: int, record: bool) -> None:
    from arbx.engine import ArbxEngine
    from arbx.tui.app import ArbxApp
    from arbx.core.models import ArbOpportunity, SystemSnapshot

    engine = ArbxEngine(config)

    if record:
        engine.enable_snapshot_recording()

    await engine.start()

    snapshot_q: asyncio.Queue[SystemSnapshot] = engine.snapshot_queue
    opp_q: asyncio.Queue[ArbOpportunity] = engine.opportunity_queue

    tui = ArbxApp(
        snapshot_queue=snapshot_q,
        opportunity_queue=opp_q,
        refresh_ms=refresh_ms,
    )

    try:
        await tui.run_async()
    finally:
        await engine.stop()


@app.command("scan")
def cmd_scan(
    min_edge_bps: float = typer.Option(
        25.0,
        "--min-edge-bps",
        help="Minimum net edge in basis points",
    ),
    min_confidence: float = typer.Option(
        0.85,
        "--min-confidence",
        help="Minimum contract match confidence [0-1]",
    ),
    sports: str = typer.Option("", "--sports", help="Sports filter"),
    output_json: bool = typer.Option(False, "--json", help="Output as JSON"),
) -> None:
    """
    [bold]Headless opportunity scanner — no TUI.[/bold]

    Scans for opportunities and prints them to stdout.
    Useful for piping to other tools.

    Example:
      arbx scan --min-edge-bps 35 --min-confidence 0.92
      arbx scan --json | jq '.[] | select(.net_edge_bps > 50)'
    """
    _banner()
    config = _load_config()
    config.risk.min_edge_bps = min_edge_bps
    config.risk.min_confidence = min_confidence
    config.execution.mode = "scan_only"

    _setup_logging(config)
    asyncio.run(_run_scan(config, output_json))


async def _run_scan(config: "ArbxConfig", output_json: bool) -> None:
    import orjson
    from arbx.engine import ArbxEngine
    from rich.live import Live

    engine = ArbxEngine(config)
    await engine.start()

    console.print("[bold cyan]Scanning for opportunities... (Ctrl+C to stop)[/bold cyan]")

    try:
        while True:
            await asyncio.sleep(1.0)
            opps = engine._arb_engine.get_opportunities(
                min_edge_bps=config.risk.min_edge_bps,
                min_confidence=config.risk.min_confidence,
            )

            if opps:
                if output_json:
                    for opp in opps:
                        print(orjson.dumps(opp.model_dump()).decode())
                else:
                    _print_opportunities_table(opps)

    except KeyboardInterrupt:
        pass
    finally:
        await engine.stop()


def _print_opportunities_table(opps: list) -> None:
    from arbx.core.models import OpportunityClass

    table = Table(
        title="Live Arbitrage Opportunities",
        show_header=True,
        header_style="bold cyan",
        style="on black",
        border_style="bright_blue",
        min_width=100,
    )
    table.add_column("#", style="dim", width=3)
    table.add_column("Event", width=30)
    table.add_column("Strategy", width=12)
    table.add_column("Net Edge", justify="right", width=10)
    table.add_column("Score", justify="right", width=6)
    table.add_column("Fill%", justify="right", width=6)
    table.add_column("Conf", justify="right", width=5)
    table.add_column("Class", width=8)

    class_colors = {
        OpportunityClass.EXECUTABLE: "bold cyan",
        OpportunityClass.THEORETICAL: "green",
        OpportunityClass.PAPER_ONLY: "dim",
        OpportunityClass.AMBIGUOUS: "yellow",
        OpportunityClass.TOO_RISKY: "red",
    }

    for i, opp in enumerate(opps[:20]):
        color = class_colors.get(opp.opportunity_class, "white")
        table.add_row(
            str(i + 1),
            (opp.event_description or "?")[:28],
            opp.strategy.value.replace("_", "-")[:12],
            f"[{color}]{opp.net_edge_bps:.0f}bps[/{color}]",
            f"{opp.ranking_score:.1f}",
            f"{opp.fill_probability * 100:.0f}%",
            f"{opp.match_confidence:.2f}",
            f"[{color}]{opp.opportunity_class.value[:4].upper()}[/{color}]",
        )

    console.print(table)


@app.command("paper")
def cmd_paper(
    strategy: str = typer.Option(
        "all",
        "--strategy",
        help="Strategy to trade: direct-binary, synthetic-inversion, all",
    ),
    max_risk: float = typer.Option(500.0, "--max-risk", help="Max capital per trade ($)"),
    sports: str = typer.Option("", "--sports", help="Sports filter"),
) -> None:
    """
    [bold]Paper trading mode.[/bold]

    Simulates order execution with realistic fill modeling.
    Safe to run — no real orders are placed.

    Example:
      arbx paper --strategy direct-binary --max-risk 100
    """
    _banner()
    config = _load_config("paper")
    config.execution.mode = "paper"
    config.risk.max_capital_per_trade = max_risk
    _setup_logging(config)

    asyncio.run(_run_monitor(config, refresh_ms=250, record=False))


@app.command("execute")
def cmd_execute(
    live: bool = typer.Option(
        False,
        "--live",
        help="Enable live execution (requires ARBX_LIVE_ARMED env var)",
    ),
    strategy: str = typer.Option("all", "--strategy"),
    max_risk: float = typer.Option(100.0, "--max-risk"),
) -> None:
    """
    [bold red]Live execution mode.[/bold red]

    REQUIRES:
      1. --live flag
      2. ARBX_LIVE_ARMED=I_UNDERSTAND_LIVE_TRADING_RISKS in environment
      3. Valid venue credentials configured

    Example:
      ARBX_LIVE_ARMED='I_UNDERSTAND_LIVE_TRADING_RISKS' arbx execute --live
    """
    if not live:
        console.print("[red]Error: --live flag required for live execution[/red]")
        console.print("[dim]Use 'arbx paper' for paper trading[/dim]")
        raise typer.Exit(1)

    armed = os.environ.get("ARBX_LIVE_ARMED", "")
    from arbx.core.constants import LIVE_ARMED_PHRASE
    if armed != LIVE_ARMED_PHRASE:
        console.print("[bold red]LIVE MODE BLOCKED[/bold red]")
        console.print(
            f"[red]Set ARBX_LIVE_ARMED='{LIVE_ARMED_PHRASE}' to arm the system.[/red]"
        )
        raise typer.Exit(1)

    console.print(
        Panel(
            "[bold red]⚠ LIVE TRADING MODE ARMED[/bold red]\n"
            "[white]Real orders will be placed on Kalshi and Polymarket.[/white]\n"
            "[dim]Press Ctrl+C to abort before countdown...[/dim]",
            border_style="red",
        )
    )

    import time as _time
    for i in range(5, 0, -1):
        console.print(f"[red bold]  Starting in {i}...[/red bold]")
        _time.sleep(1)

    config = _load_config("live_guarded")
    config.execution.mode = "live_guarded"
    config.risk.max_capital_per_trade = max_risk
    _setup_logging(config)

    asyncio.run(_run_monitor(config, refresh_ms=250, record=True))


@app.command("replay")
def cmd_replay(
    input_file: str = typer.Argument(..., help="Path to JSONL snapshot file"),
    speed: float = typer.Option(1.0, "--speed", help="Replay speed multiplier (10=10x faster)"),
    stats_only: bool = typer.Option(False, "--stats-only", help="Print stats without TUI"),
) -> None:
    """
    [bold]Replay recorded market snapshots.[/bold]

    Feeds a JSONL snapshot file through the detection engine.
    Useful for debugging and backtesting.

    Example:
      arbx replay ./data/snapshots/snapshot_1234567890.jsonl --speed 10
    """
    _banner()
    console.print(f"[cyan]Replaying: {input_file}[/cyan]")
    console.print(f"[dim]Speed: {speed}x[/dim]")

    config = _load_config("replay")
    config.execution.mode = "scan_only"
    _setup_logging(config)

    asyncio.run(_run_replay(config, input_file, speed, stats_only))


async def _run_replay(
    config: "ArbxConfig",
    input_file: str,
    speed: float,
    stats_only: bool,
) -> None:
    from arbx.arbitrage.engine import ArbEngine
    from arbx.core.models import ArbOpportunity
    from arbx.matching.engine import ContractMatchingEngine
    from arbx.research.replay import ReplayEngine

    opp_queue: asyncio.Queue[ArbOpportunity] = asyncio.Queue(maxsize=10_000)
    matching = ContractMatchingEngine(min_confidence=config.risk.min_confidence)
    arb = ArbEngine(config, opp_queue)
    replay = ReplayEngine(matching, arb, speed_multiplier=speed)

    async def progress(done: int, total: int) -> None:
        pct = done / max(total, 1) * 100
        console.print(f"[dim]  Progress: {done}/{total} ({pct:.0f}%)[/dim]")

    stats = await replay.replay_file(input_file, progress_callback=progress)

    # Print results
    summary = stats.summary()
    table = Table(title="Replay Results", border_style="bright_blue")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", justify="right", style="white")

    for k, v in summary.items():
        if isinstance(v, float):
            table.add_row(k, f"{v:.2f}")
        else:
            table.add_row(k, str(v))

    console.print(table)


@app.command("health")
def cmd_health() -> None:
    """
    [bold]System health check.[/bold]

    Verifies configuration, connectivity, and dependencies.
    """
    _banner()
    config = _load_config()

    table = Table(title="ARBX Health Check", border_style="bright_blue")
    table.add_column("Check", style="cyan")
    table.add_column("Status", width=12)
    table.add_column("Details", style="dim")

    def check(name: str, ok: bool, detail: str = "") -> None:
        status = "[green]✓ OK[/green]" if ok else "[red]✗ FAIL[/red]"
        table.add_row(name, status, detail)

    # Check dependencies
    try:
        import uvloop
        check("uvloop", True, "Fast async runtime")
    except ImportError:
        check("uvloop", False, "pip install uvloop (recommended)")

    try:
        import rapidfuzz
        check("rapidfuzz", True, "Fuzzy matching available")
    except ImportError:
        check("rapidfuzz", False, "pip install rapidfuzz (required for fuzzy match)")

    try:
        import numpy
        check("numpy", True, f"v{numpy.__version__}")
    except ImportError:
        check("numpy", False, "pip install numpy")

    try:
        import textual
        check("textual", True, "TUI available")
    except ImportError:
        check("textual", False, "pip install textual")

    # Check credentials
    check(
        "Kalshi credentials",
        config.kalshi.is_configured,
        "KALSHI_API_KEY + KALSHI_PRIVATE_KEY_PATH" if not config.kalshi.is_configured else "configured",
    )
    check(
        "Polymarket credentials",
        config.polymarket.is_configured,
        "POLYMARKET_API_KEY or POLYMARKET_PRIVATE_KEY" if not config.polymarket.is_configured else "configured",
    )

    # Check storage dirs
    import os
    check(
        "Data directory",
        os.path.exists(config.storage.data_dir),
        config.storage.data_dir,
    )

    # Check live arming
    is_armed = config.execution.live_is_armed
    check(
        "Live mode arming",
        not is_armed,  # Green = NOT armed (safer default)
        "SAFE — not armed" if not is_armed else "ARMED — live trading enabled",
    )

    console.print(table)


@app.command("positions")
def cmd_positions() -> None:
    """Show open positions from the database."""
    _banner()
    config = _load_config()

    async def _show() -> None:
        from arbx.storage.database import Database
        db = Database(config.storage)
        await db.connect()
        positions = await db.get_open_positions()
        await db.close()

        if not positions:
            console.print("[dim]No open positions.[/dim]")
            return

        table = Table(title="Open Positions", border_style="bright_blue")
        table.add_column("ID", style="dim", width=16)
        table.add_column("Strategy", width=16)
        table.add_column("Event", width=30)
        table.add_column("Hedged", width=6)
        table.add_column("Entry Edge", justify="right", width=10)
        table.add_column("Unrealized PnL", justify="right", width=14)

        for pos in positions:
            table.add_row(
                pos["id"],
                pos["strategy"],
                (pos.get("event_description") or "?")[:28],
                "YES" if pos["is_fully_hedged"] else "NO",
                f"{pos['entry_edge_bps']:.0f}bps",
                f"${pos.get('realized_pnl', 0):.2f}",
            )
        console.print(table)

    asyncio.run(_show())


@app.command("pnl")
def cmd_pnl() -> None:
    """Show P&L summary from the database."""
    _banner()
    config = _load_config()

    async def _show() -> None:
        from arbx.storage.database import Database
        db = Database(config.storage)
        await db.connect()
        # Get recent closed positions
        async with db._db.execute(
            "SELECT strategy, COUNT(*) as cnt, SUM(realized_pnl) as total_pnl, "
            "SUM(total_fees) as total_fees FROM positions WHERE is_open=0 GROUP BY strategy"
        ) as cursor:
            rows = await cursor.fetchall()

        await db.close()

        if not rows:
            console.print("[dim]No closed positions yet.[/dim]")
            return

        table = Table(title="P&L by Strategy", border_style="bright_blue")
        table.add_column("Strategy", style="cyan")
        table.add_column("Count", justify="right")
        table.add_column("Realized PnL", justify="right")
        table.add_column("Fees Paid", justify="right")
        table.add_column("Net PnL", justify="right")

        total_pnl = 0.0
        total_fees = 0.0

        for row in rows:
            pnl = row["total_pnl"] or 0.0
            fees = row["total_fees"] or 0.0
            net = pnl - fees
            total_pnl += pnl
            total_fees += fees

            color = "green" if net > 0 else "red"
            table.add_row(
                row["strategy"],
                str(row["cnt"]),
                f"[{color}]${pnl:.2f}[/{color}]",
                f"[red]${fees:.2f}[/red]",
                f"[{color}]${net:.2f}[/{color}]",
            )

        console.print(table)

    asyncio.run(_show())


@app.command("match")
def cmd_match(
    event: str = typer.Option("", "--event", help="Filter by event description"),
    show_ambiguous: bool = typer.Option(False, "--show-ambiguous", help="Show ambiguous pairs"),
    min_confidence: float = typer.Option(0.0, "--min-confidence", help="Min confidence threshold"),
) -> None:
    """
    [bold]Show contract match diagnostics.[/bold]

    Example:
      arbx match --event "Lakers vs Celtics" --show-ambiguous
    """
    _banner()
    console.print("[dim]Match diagnostics available in live monitor (press M)[/dim]")


@app.command("config")
def cmd_config() -> None:
    """Show current configuration."""
    _banner()
    config = _load_config()

    table = Table(title="ARBX Configuration", border_style="bright_blue")
    table.add_column("Setting", style="cyan", width=30)
    table.add_column("Value", width=40)

    rows = [
        ("Mode", config.execution.mode),
        ("Profile", config.profile),
        ("Kalshi configured", str(config.kalshi.is_configured)),
        ("Kalshi base URL", config.kalshi.base_url[:40]),
        ("Polymarket configured", str(config.polymarket.is_configured)),
        ("Polymarket base URL", config.polymarket.base_url[:40]),
        ("Min edge (bps)", str(config.risk.min_edge_bps)),
        ("Min confidence", str(config.risk.min_confidence)),
        ("Max quote age (ms)", str(config.risk.max_quote_age_ms)),
        ("Max capital/trade", f"${config.risk.max_capital_per_trade:.2f}"),
        ("Max daily capital", f"${config.risk.max_daily_capital:.2f}"),
        ("Max total exposure", f"${config.risk.max_total_exposure:.2f}"),
        ("Live armed", "YES ⚠" if config.execution.live_is_armed else "NO (safe)"),
        ("DB path", config.storage.db_path),
        ("Log level", config.logging.log_level),
    ]

    for name, val in rows:
        table.add_row(name, val)

    console.print(table)


@app.command("doctor")
def cmd_doctor() -> None:
    """
    [bold]Run diagnostic checks.[/bold]

    Verifies the full system can be initialized without errors.
    """
    _banner()
    console.print("[cyan]Running ARBX diagnostics...[/cyan]")

    errors = []

    # Test config loading
    try:
        config = _load_config()
        console.print("  [green]✓[/green] Configuration loaded")
    except Exception as e:
        errors.append(f"Config: {e}")
        console.print(f"  [red]✗[/red] Configuration error: {e}")

    # Test alias DB
    try:
        from arbx.matching.aliases import TeamAliasDB
        db = TeamAliasDB()
        result = db.resolve("LAL", "nba")
        assert "Lakers" in result, f"Expected Lakers, got {result}"
        console.print("  [green]✓[/green] Team alias database working")
    except Exception as e:
        errors.append(f"Alias DB: {e}")
        console.print(f"  [red]✗[/red] Alias DB error: {e}")

    # Test matching engine
    try:
        from arbx.matching.engine import ContractMatchingEngine
        engine = ContractMatchingEngine()
        console.print("  [green]✓[/green] Matching engine initialized")
    except Exception as e:
        errors.append(f"Matching: {e}")
        console.print(f"  [red]✗[/red] Matching engine error: {e}")

    # Test microstructure model
    try:
        from arbx.arbitrage.microstructure import MicrostructureModel
        model = MicrostructureModel()
        console.print("  [green]✓[/green] Microstructure model initialized")
    except Exception as e:
        errors.append(f"Microstructure: {e}")
        console.print(f"  [red]✗[/red] Microstructure error: {e}")

    if errors:
        console.print(f"\n[red]{len(errors)} error(s) found.[/red]")
        raise typer.Exit(1)
    else:
        console.print("\n[bold green]✓ All checks passed.[/bold green]")


# Ensure all init files for commands subdirectory
@app.callback(invoke_without_command=True)
def _main_callback(
    ctx: typer.Context,
    version: bool = typer.Option(False, "--version", "-V", help="Show version"),
) -> None:
    if version:
        console.print(f"ARBX v{__version__}")
        raise typer.Exit()

    if ctx.invoked_subcommand is None:
        # Default to monitor when no subcommand given
        console.print("[dim]No subcommand. Use 'arbx monitor' to start.[/dim]")
        console.print("[dim]Run 'arbx --help' for all commands.[/dim]")
