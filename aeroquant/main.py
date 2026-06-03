"""
aeroquant/main.py
─────────────────
Main orchestration loop — fat premium hunter with LLM strike selection.

Usage:
    python -m aeroquant.main --profile conservative --symbols SPY QQQ AAPL
    python -m aeroquant.main --dry-run --symbols SPY QQQ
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
    CandidateContract,
    Recommendation,
    RiskProfile,
    ScreeningResult,
    StrikeRecommendation,
)

load_dotenv()

configure_logging(
    level=os.getenv("LOG_LEVEL", "INFO"),
    log_file=os.getenv("LOG_FILE", "logs/aeroquant.log"),
)
logger  = get_logger(__name__)
console = Console()

for _var in ("MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    _val = os.getenv(_var)
    if _val:
        os.environ[_var] = _val


# ──────────────────────────────────────────────────────────────────────────────
# Colour maps
# ──────────────────────────────────────────────────────────────────────────────

_REC_COLOURS = {
    Recommendation.STRONG_PASS:  "bold green",
    Recommendation.PASS:         "green",
    Recommendation.NEUTRAL:      "yellow",
    Recommendation.AVOID:        "red",
    Recommendation.STRONG_AVOID: "bold red",
}


# ──────────────────────────────────────────────────────────────────────────────
# Orchestrator
# ──────────────────────────────────────────────────────────────────────────────

class AeroQuantOrchestrator:
    """
    Pipeline:
      YFinanceClient → Greek enrichment → MathFilterEngine (premium score)
      → OllamaClient.pick_strikes() → rich display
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
        self.symbols      = symbols
        self.profile      = profile
        self.dry_run      = dry_run
        self.data_client  = YFinanceClient(symbols=symbols)
        self.filter_engine = MathFilterEngine(profile=profile)
        self.ollama = OllamaClient(
            base_url=ollama_url,
            model=ollama_model,
            temperature=float(os.getenv("OLLAMA_TEMPERATURE", "0.15")),
            timeout=float(os.getenv("OLLAMA_TIMEOUT", "60")),
        )

    async def run(self) -> None:
        _print_banner(self.profile, self.symbols, self.dry_run)

        ollama_available = False
        if not self.dry_run:
            ollama_available = await self.ollama.health_check()
            if not ollama_available:
                console.print(
                    "[yellow]⚠ Ollama not reachable — running math-only mode.[/yellow]\n"
                    "  Start with: [bold]systemctl start ollama[/bold]\n"
                    "  Pull model: [bold]ollama pull llama3:8b[/bold]\n"
                )

        fetch_task = asyncio.create_task(
            self.data_client.run(poll_interval=self.SCREENING_INTERVAL)
        )

        console.print(f"[dim]Fetching options chains for {', '.join(self.symbols)}…[/dim]")
        await asyncio.sleep(self.SCREENING_INTERVAL + 5)

        try:
            while True:
                await self._screening_cycle(ollama_available)
                console.print(
                    f"[dim]Next scan in {self.SCREENING_INTERVAL}s — Ctrl+C to stop[/dim]\n"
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
        # 1. Drain buffered ticks
        raw_ticks = await self.data_client.drain()
        if not raw_ticks:
            console.print(f"[dim]{_ts()} No ticks yet — still fetching…[/dim]")
            return

        # 2. Enrich Greeks
        enriched = [enrich_tick_greeks(t) for t in raw_ticks]
        logger.info("orchestrator.enriched", count=len(enriched))

        # 3. Math filter — ranked by premium score
        candidates = self.filter_engine.filter(enriched)
        if not candidates:
            console.print(
                f"[dim]{_ts()} Screened {len(enriched):,} contracts → "
                f"[yellow]0 passed filters[/yellow] ({self.profile.value})[/dim]"
            )
            return

        console.print(
            f"[dim]{_ts()} {len(enriched):,} contracts → "
            f"[green]{len(candidates)} passed[/green] — sending to LLM…[/dim]"
        )

        # 4. Technical context (now includes ATR, MACD, S/R levels)
        underlying_syms = list({c.tick.symbol for c in candidates})
        ctx_map = build_underlying_context_map(underlying_syms)

        # 5. LLM strike selection
        strike_picks: List[StrikeRecommendation] = []
        if ollama_available and not self.dry_run:
            strike_picks = await self.ollama.pick_strikes(
                candidates=candidates,
                underlying_contexts=ctx_map,
                risk_profile=self.profile.value,
            )

        # 6. Bundle and display
        pick_map: Dict[str, StrikeRecommendation] = {p.symbol: p for p in strike_picks}

        # One result per symbol (the LLM's chosen strike) — fall back to best candidate
        symbols_seen = set()
        results: List[ScreeningResult] = []
        for c in candidates:
            sym = c.tick.symbol
            if sym in symbols_seen:
                continue
            symbols_seen.add(sym)
            results.append(ScreeningResult(
                candidate=c,
                strike_pick=pick_map.get(sym),
            ))

        _print_results(results, self.profile, len(enriched), len(candidates))


# ──────────────────────────────────────────────────────────────────────────────
# Display
# ──────────────────────────────────────────────────────────────────────────────

def _print_banner(profile: RiskProfile, symbols: List[str], dry_run: bool) -> None:
    text = (
        f"[bold cyan]AeroQuant — Fat Premium Hunter[/bold cyan]\n"
        f"Profile: [bold]{profile.value.upper()}[/bold] | "
        f"Symbols: [bold]{', '.join(symbols)}[/bold] | "
        f"Data: Yahoo Finance (free, 15-min delay)\n"
        f"{'[yellow]DRY RUN — math filter only, no LLM[/yellow]' if dry_run else 'AI: local Ollama — picks best strike per symbol'}"
    )
    console.print(Panel(text, border_style="cyan"))


def _print_results(
    results: List[ScreeningResult],
    profile: RiskProfile,
    total_screened: int,
    passed: int,
) -> None:
    # ── Summary panel ─────────────────────────────────────────────────────────
    console.print(
        f"\n{_ts()} [bold]Screened[/bold] {total_screened:,} contracts → "
        f"[green]{passed} passed filters[/green] → "
        f"[cyan]{len(results)} LLM strike picks[/cyan]  "
        f"[dim]({profile.value.upper()})[/dim]"
    )

    for r in results:
        c   = r.candidate
        t   = c.tick
        sp  = r.strike_pick

        if sp:
            _print_strike_pick(sp, c)
        else:
            _print_math_only(c)


def _print_strike_pick(sp: StrikeRecommendation, best_candidate: CandidateContract) -> None:
    """Rich panel for one LLM strike recommendation."""
    rec_colour = _REC_COLOURS.get(sp.recommendation, "white")
    conf_icon  = {"high": "🟢", "medium": "🟡", "low": "🔴"}.get(sp.confidence.value, "⚪")

    title = (
        f"[bold cyan]{sp.symbol}[/bold cyan]  "
        f"[{rec_colour}]{sp.recommendation.value.upper().replace('_',' ')}[/{rec_colour}]  "
        f"{conf_icon} {sp.confidence.value.upper()}"
    )

    entry_str    = f"${sp.entry_price:.3f}"   if sp.entry_price  else "N/A"
    exit_str     = f"${sp.exit_target:.3f}"   if sp.exit_target  else "N/A"
    max_loss_str = f"${sp.max_loss:.2f}"       if sp.max_loss     else "N/A"
    ann_str      = f"{sp.annualised_return:.1f}%" if sp.annualised_return else "N/A"

    body = (
        f"  [bold]Strike:[/bold]  ${sp.recommended_strike:.2f}  "
        f"[dim]{sp.option_type.upper()}[/dim]  "
        f"Exp: {sp.expiry}  |  "
        f"[bold]Entry:[/bold] {entry_str}  "
        f"[bold]Exit:[/bold] {exit_str}  "
        f"[bold]MaxLoss:[/bold] {max_loss_str}  "
        f"[bold]AnnRoC:[/bold] [green]{ann_str}[/green]\n\n"
        f"  [bold]📐 Technical:[/bold] {sp.technical_reasoning}\n\n"
        f"  [bold]💰 Premium:[/bold]  {sp.premium_reasoning}\n\n"
        f"  [bold]⚠ Risk:[/bold]     [yellow]{sp.key_risk}[/yellow]"
    )

    console.print(Panel(body, title=title, border_style="cyan", padding=(0, 1)))


def _print_math_only(c: CandidateContract) -> None:
    """Fallback display when LLM is unavailable."""
    t = c.tick
    iv_str    = f"{t.implied_vol*100:.1f}%" if t.implied_vol else "N/A"
    delta_str = f"{t.delta:+.3f}"           if t.delta is not None else "N/A"
    theta_str = f"{t.theta:.4f}"            if t.theta is not None else "N/A"

    body = (
        f"  [bold]Best candidate (math-only):[/bold] {t.contract_symbol}\n"
        f"  Strike: ${t.strike:.2f}  {t.option_type.value.upper()}  "
        f"Exp: {t.expiry}  DTE: {c.dte}\n"
        f"  Δ={delta_str}  IV={iv_str}  θ={theta_str}  "
        f"Mid=${t.mid_price:.3f}  AnnRoC={c.annualised_return:.1f}%  "
        f"PremScore={c.premium_score:.4f}\n"
        f"  [dim]Ollama unavailable — start with: systemctl start ollama[/dim]"
    )
    console.print(Panel(body, title=f"[bold]{t.symbol}[/bold]  [dim]math-only[/dim]", border_style="dim"))


def _ts() -> str:
    return f"[dim]{datetime.utcnow().strftime('%H:%M:%S')}Z[/dim]"


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="aeroquant",
        description="AeroQuant — Fat premium hunter with LLM strike selection",
    )
    parser.add_argument(
        "--profile",
        choices=[p.value for p in RiskProfile],
        default=os.getenv("DEFAULT_PROFILE", "conservative"),
    )
    parser.add_argument(
        "--symbols",
        nargs="+",
        default=os.getenv("DEFAULT_SYMBOLS", "SPY,QQQ,AAPL").split(","),
    )
    parser.add_argument("--model",      default=os.getenv("OLLAMA_MODEL",    "llama3:8b"))
    parser.add_argument("--ollama-url", default=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"))
    parser.add_argument("--dry-run",    action="store_true")
    return parser.parse_args()


def cli_entry() -> None:
    args = _parse_args()
    orchestrator = AeroQuantOrchestrator(
        symbols=[s.upper() for s in args.symbols],
        profile=RiskProfile(args.profile),
        ollama_model=args.model,
        ollama_url=args.ollama_url,
        dry_run=args.dry_run,
    )
    uvloop.install()
    asyncio.run(orchestrator.run())


if __name__ == "__main__":
    cli_entry()
