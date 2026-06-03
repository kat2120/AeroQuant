"""
aeroquant/main.py
─────────────────
Main orchestration loop.

Usage:
    python -m aeroquant.main --profile conservative --symbols SPY QQQ AAPL
    python -m aeroquant.main --profile moderate --symbols NVDA MSFT TSLA
    python -m aeroquant.main --profile aggressive --symbols SPY QQQ
    python -m aeroquant.main --help
"""
from __future__ import annotations

import argparse
import asyncio
import os
import sys
from datetime import datetime
from typing import Dict, List, Optional

import uvloop
from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich import box

from aeroquant.ai.ollama_client import OllamaClient
from aeroquant.ingestion.yfinance_client import YFinanceClient
from aeroquant.math.greeks import enrich_tick_greeks
from aeroquant.math.technicals import build_underlying_context_map
from aeroquant.profiles.risk_profiles import MathFilterEngine
from aeroquant.utils.logging import configure_logging, get_logger
from aeroquant.utils.models import (
    AIEvaluation,
    CandidateContract,
    Recommendation,
    RiskProfile,
    ScreeningResult,
)

# ── Env & logging ─────────────────────────────────────────────────────────────
load_dotenv()
configure_logging(
    level=os.getenv("LOG_LEVEL", "INFO"),
    log_file=os.getenv("LOG_FILE", "logs/aeroquant.log"),
)
logger = get_logger(__name__)
console = Console()

# ── Intel MKL thread tuning from .env ─────────────────────────────────────────
for _var in ("MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    _val = os.getenv(_var)
    if _val:
        os.environ[_var] = _val


# ──────────────────────────────────────────────────────────────────────────────
# Orchestrator
# ──────────────────────────────────────────────────────────────────────────────

class AeroQuantOrchestrator:
    """
    Ties together:
      YFinanceClient → greeks enrichment → MathFilterEngine → OllamaClient

    The AI layer is optional — if Ollama is unreachable, the screener
    still outputs the math-filtered candidates without annotations.
    """

    SCREENING_INTERVAL = int(os.getenv("YF_POLL_INTERVAL", "60"))

    def __init__(
        self,
        symbols: List[str],
        profile: RiskProfile,
        ollama_model: str = "llama3:8b",
        ollama_url: str = "http://localhost:11434",
        dry_run: bool = False,
    ) -> None:
        self.symbols   = symbols
        self.profile   = profile
        self.dry_run   = dry_run

        self.data_client = YFinanceClient(symbols=symbols)
        self.filter_engine = MathFilterEngine(profile=profile)
        self.ollama = OllamaClient(
            base_url=ollama_url,
            model=ollama_model,
            temperature=float(os.getenv("OLLAMA_TEMPERATURE", "0.15")),
            timeout=float(os.getenv("OLLAMA_TIMEOUT", "30")),
        )

    async def run(self) -> None:
        """Main loop — fetches, filters, evaluates, and displays every interval."""
        _print_banner(self.profile, self.symbols, self.dry_run)

        # Check Ollama health once at startup (non-fatal)
        ollama_available = False
        if not self.dry_run:
            ollama_available = await self.ollama.health_check()
            if not ollama_available:
                console.print(
                    "[yellow]⚠  Ollama not available — running in math-only mode.[/yellow]\n"
                    "   Start Ollama with: [bold]systemctl start ollama[/bold]\n"
                    "   Then pull model:   [bold]ollama pull llama3:8b[/bold]\n"
                )

        # Start the data client polling loop in the background
        fetch_task = asyncio.create_task(
            self.data_client.run(poll_interval=self.SCREENING_INTERVAL)
        )

        # Give the first fetch time to complete
        console.print(f"[dim]Fetching options chains for {', '.join(self.symbols)}…[/dim]")
        await asyncio.sleep(self.SCREENING_INTERVAL + 5)

        try:
            while True:
                await self._screening_cycle(ollama_available)
                console.print(
                    f"[dim]Next screening in {self.SCREENING_INTERVAL}s "
                    f"— press Ctrl+C to stop[/dim]\n"
                )
                await asyncio.sleep(self.SCREENING_INTERVAL)

        except (KeyboardInterrupt, asyncio.CancelledError):
            console.print("\n[bold]Shutting down AeroQuant…[/bold]")
        finally:
            await self.data_client.stop()
            fetch_task.cancel()
            try:
                await fetch_task
            except asyncio.CancelledError:
                pass

    async def _screening_cycle(self, ollama_available: bool) -> None:
        """One full screening cycle: drain → enrich → filter → AI → display."""
        # 1. Drain buffered ticks
        raw_ticks = await self.data_client.drain()
        if not raw_ticks:
            console.print(f"[dim]{_ts()} No ticks buffered yet — still fetching…[/dim]")
            return

        # 2. Enrich Greeks (fills in any missing delta/IV via Black-Scholes)
        enriched = [enrich_tick_greeks(t) for t in raw_ticks]
        logger.info("orchestrator.enriched", count=len(enriched))

        # 3. Math filter
        candidates = self.filter_engine.filter(enriched)
        if not candidates:
            console.print(
                f"[dim]{_ts()} Screened {len(enriched):,} contracts → "
                f"[yellow]0 passed filters[/yellow] for {self.profile.value}[/dim]"
            )
            return

        # 4. Fetch underlying technical context
        underlying_syms = list({c.tick.symbol for c in candidates})
        ctx_map = build_underlying_context_map(underlying_syms)

        # 5. AI evaluation (if Ollama available)
        evaluations: List[AIEvaluation] = []
        if ollama_available and not self.dry_run:
            evaluations = await self.ollama.evaluate(
                candidates=candidates,
                underlying_contexts=ctx_map,
                risk_profile=self.profile.value,
            )

        # 6. Bundle results
        eval_map: Dict[str, AIEvaluation] = {e.contract_symbol: e for e in evaluations}
        results = [
            ScreeningResult(
                candidate=c,
                evaluation=eval_map.get(c.tick.contract_symbol),
            )
            for c in candidates
        ]

        # 7. Display
        _print_results_table(results, self.profile, len(enriched))


# ──────────────────────────────────────────────────────────────────────────────
# Rich display helpers
# ──────────────────────────────────────────────────────────────────────────────

_REC_COLOURS = {
    Recommendation.STRONG_PASS:  "bold green",
    Recommendation.PASS:         "green",
    Recommendation.NEUTRAL:      "yellow",
    Recommendation.AVOID:        "red",
    Recommendation.STRONG_AVOID: "bold red",
}


def _print_banner(profile: RiskProfile, symbols: List[str], dry_run: bool) -> None:
    text = (
        f"[bold cyan]AeroQuant Options Screener[/bold cyan]\n"
        f"Profile: [bold]{profile.value.upper()}[/bold] | "
        f"Symbols: [bold]{', '.join(symbols)}[/bold] | "
        f"Data: Yahoo Finance (free, 15-min delay)\n"
        f"{'[yellow]DRY RUN — AI disabled[/yellow]' if dry_run else 'AI: local Ollama'}"
    )
    console.print(Panel(text, border_style="cyan"))


def _print_results_table(
    results: List[ScreeningResult],
    profile: RiskProfile,
    total_screened: int,
) -> None:
    table = Table(
        title=f"{_ts()}  Screening Results — {profile.value.upper()}  "
              f"(screened {total_screened:,} contracts → {len(results)} passed)",
        box=box.ROUNDED,
        border_style="cyan",
        show_lines=True,
    )

    table.add_column("Contract",      style="bold white", min_width=24)
    table.add_column("Type",          justify="center",   width=5)
    table.add_column("Strike/Expiry", justify="right",    width=16)
    table.add_column("Δ / IV%",       justify="right",    width=12)
    table.add_column("DTE",           justify="right",    width=5)
    table.add_column("AnnRoC%",       justify="right",    width=9)
    table.add_column("OI / Vol",      justify="right",    width=14)
    table.add_column("AI Rec",        justify="center",   width=14)
    table.add_column("Confidence",    justify="center",   width=10)
    table.add_column("Rationale",     min_width=28)

    for r in results:
        c   = r.candidate
        t   = c.tick
        ev  = r.evaluation

        delta_str = f"{t.delta:.3f}" if t.delta is not None else "N/A"
        iv_str    = f"{t.implied_vol*100:.1f}%" if t.implied_vol else "N/A"

        if ev:
            rec_colour = _REC_COLOURS.get(ev.recommendation, "white")
            rec_str    = f"[{rec_colour}]{ev.recommendation.value}[/{rec_colour}]"
            conf_str   = ev.confidence.value
            rat_str    = ev.rationale[:80] + ("…" if len(ev.rationale) > 80 else "")
        else:
            rec_str  = "[dim]—[/dim]"
            conf_str = "[dim]—[/dim]"
            rat_str  = "[dim]math-only mode[/dim]"

        table.add_row(
            t.contract_symbol,
            t.option_type.value.upper()[:1],
            f"${t.strike:.1f}\n{t.expiry}",
            f"{delta_str}\n{iv_str}",
            str(c.dte),
            f"{c.annualised_return:.1f}%",
            f"{t.open_interest:,}\n{t.volume:,}",
            rec_str,
            conf_str,
            rat_str,
        )

    console.print(table)


def _ts() -> str:
    return f"[dim]{datetime.utcnow().strftime('%H:%M:%S')}Z[/dim]"


# ──────────────────────────────────────────────────────────────────────────────
# CLI entry point
# ──────────────────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="aeroquant",
        description="AeroQuant — Real-time options screener powered by local AI",
    )
    parser.add_argument(
        "--profile",
        choices=[p.value for p in RiskProfile],
        default=os.getenv("DEFAULT_PROFILE", "conservative"),
        help="Risk profile to apply (default: conservative)",
    )
    parser.add_argument(
        "--symbols",
        nargs="+",
        default=os.getenv("DEFAULT_SYMBOLS", "SPY,QQQ,AAPL").split(","),
        help="Underlying symbols to screen (space-separated)",
    )
    parser.add_argument(
        "--model",
        default=os.getenv("OLLAMA_MODEL", "llama3:8b"),
        help="Ollama model name (default: llama3:8b)",
    )
    parser.add_argument(
        "--ollama-url",
        default=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        help="Ollama base URL",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Skip AI evaluation — run math filter only",
    )
    return parser.parse_args()


def cli_entry() -> None:
    """Entry point for `aeroquant` CLI command (defined in pyproject.toml)."""
    args = _parse_args()

    orchestrator = AeroQuantOrchestrator(
        symbols=[s.upper() for s in args.symbols],
        profile=RiskProfile(args.profile),
        ollama_model=args.model,
        ollama_url=args.ollama_url,
        dry_run=args.dry_run,
    )

    # Use uvloop for high-performance async I/O on Linux
    uvloop.install()
    asyncio.run(orchestrator.run())


if __name__ == "__main__":
    cli_entry()
