"""
optionscreener/main.py

Main async orchestration loop.

Architecture summary
--------------------
                  ┌─────────────────────────────────────────┐
  WebSocket feed  │  PolygonOptionsClient (asyncio + uvloop) │
  (Polygon / etc) │  → bounded asyncio.Queue (2,048 ticks)  │
                  └─────────────┬───────────────────────────┘
                                │  OptionTick (normalised)
                  ┌─────────────▼───────────────────────────┐
                  │  MathFilterEngine                        │
                  │  → enrich_tick_greeks (BS / SciPy)       │
                  │  → RiskBoundary checks (15 criteria)     │
                  │  → rank by annualised premium            │
                  └─────────────┬───────────────────────────┘
                                │  CandidateContract[0..5]
                  ┌─────────────▼───────────────────────────┐
                  │  OllamaClient                            │
                  │  → PromptBuilder → compact plaintext     │
                  │  → POST localhost:11434 (async aiohttp)  │
                  │  → parse JSON → AIEvaluation[]           │
                  └─────────────┬───────────────────────────┘
                                │  AIEvaluation[]
                         print / store / alert

Execution
---------
  python -m optionscreener.main --profile conservative --symbols AAPL SPY QQQ
"""
from __future__ import annotations

import argparse
import asyncio
import os
import signal
import sys
from typing import Optional

import uvloop                        # drops in as asyncio policy on Linux
from dotenv import load_dotenv

from optionscreener.ai.ollama_client import OllamaClient
from optionscreener.ingestion.polygon_client import PolygonOptionsClient
from optionscreener.math.technicals import build_underlying_context
from optionscreener.profiles.risk_profiles import MathFilterEngine
from optionscreener.utils.logging import configure_logging, get_logger
from optionscreener.utils.models import RiskProfile, UnderlyingContext

# Bootstrap env and logging before any other imports
load_dotenv()
configure_logging(
    level=os.getenv("LOG_LEVEL", "INFO"),
    fmt=os.getenv("LOG_FORMAT", "console"),
)
logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Settings from environment
# ---------------------------------------------------------------------------

def _settings() -> dict:
    return {
        "polygon_api_key":      os.environ["POLYGON_API_KEY"],
        "polygon_ws_url":       os.getenv("POLYGON_WS_URL", "wss://socket.polygon.io/options"),
        "ollama_base_url":      os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        "ollama_model":         os.getenv("OLLAMA_MODEL", "llama3:8b"),
        "ollama_timeout":       float(os.getenv("OLLAMA_REQUEST_TIMEOUT_SECS", "25")),
        "screening_interval":   float(os.getenv("SCREENING_INTERVAL_SECS", "30")),
        "ai_candidate_limit":   int(os.getenv("AI_CANDIDATE_LIMIT", "5")),
        "default_risk_profile": os.getenv("DEFAULT_RISK_PROFILE", "moderate"),
    }


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

class ScreenerOrchestrator:
    """
    Wires ingestion → math filter → AI evaluation into a single
    async runloop.

    Parameters
    ----------
    symbols:          List of underlying tickers to screen (e.g. ["AAPL", "SPY"]).
    profile:          RiskProfile enum value.
    screening_interval: How often (seconds) to flush the tick buffer and run
                      a full screening pass.
    """

    def __init__(
        self,
        symbols:             list[str],
        profile:             RiskProfile,
        settings:            dict,
        screening_interval:  float = 30.0,
    ) -> None:
        self._symbols            = symbols
        self._profile            = profile
        self._settings           = settings
        self._screening_interval = screening_interval

        self._data_client = PolygonOptionsClient(
            api_key        = settings["polygon_api_key"],
            ws_url         = settings["polygon_ws_url"],
            channel_prefix = "Q",   # Quote channel for real-time NBBO
        )

        self._filter_engine = MathFilterEngine()

        self._ai_client = OllamaClient(
            base_url   = settings["ollama_base_url"],
            model      = settings["ollama_model"],
            max_tokens = 512,
            timeout    = settings["ollama_timeout"],
        )

        # Rolling tick buffer: keyed by OCC symbol, stores latest tick only
        # This deduplicates the stream — we screen the *current* state of
        # each contract, not every intermediate quote update.
        self._tick_buffer: dict[str, object] = {}
        self._underlying_prices: dict[str, float] = {}
        self._stop = asyncio.Event()

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    async def run(self) -> None:
        logger.info(
            "orchestrator.starting",
            symbols       = self._symbols,
            profile       = self._profile,
            interval_secs = self._screening_interval,
        )

        # Launch the tick ingestion background coroutine
        ingest_task    = asyncio.ensure_future(self._run_ingestion())
        # Launch the periodic screening pass
        screening_task = asyncio.ensure_future(self._run_screening_loop())

        try:
            await asyncio.gather(ingest_task, screening_task)
        except asyncio.CancelledError:
            logger.info("orchestrator.cancelled")
        finally:
            self._data_client.stop()

    def stop(self) -> None:
        self._stop.set()
        self._data_client.stop()

    # ------------------------------------------------------------------
    # Ingestion coroutine
    # ------------------------------------------------------------------

    async def _run_ingestion(self) -> None:
        """
        Consumes the WebSocket stream and updates the tick buffer.
        One tick per OCC symbol is retained — always the freshest quote.
        """
        # Build Polygon subscription list: subscribe to all contracts for
        # each underlying using wildcard prefix (e.g. "O:AAPL*")
        # NOTE: full-chain wildcards are Polygon paid-tier.
        # For free/starter tiers, subscribe to specific OCC symbols.
        subscription_symbols = self._symbols   # passed directly to subscribe

        async for tick in self._data_client.stream(subscription_symbols):
            if self._stop.is_set():
                break

            # Update tick buffer (latest quote wins)
            self._tick_buffer[tick.symbol] = tick

            # Track underlying prices from tick metadata when available
            if tick.underlying_price:
                self._underlying_prices[tick.underlying] = tick.underlying_price

    # ------------------------------------------------------------------
    # Screening loop
    # ------------------------------------------------------------------

    async def _run_screening_loop(self) -> None:
        """
        Every `screening_interval` seconds:
          1. Snapshot the current tick buffer.
          2. Run math filter.
          3. Build underlying contexts.
          4. Forward top candidates to AI.
          5. Log / act on evaluations.
        """
        while not self._stop.is_set():
            await asyncio.sleep(self._screening_interval)

            if not self._tick_buffer:
                logger.debug("screening.buffer_empty_skipping")
                continue

            # Snapshot — don't hold the buffer lock while filtering
            ticks = list(self._tick_buffer.values())
            logger.info(
                "screening.pass_started",
                tick_buffer_size = len(ticks),
                known_underlyings = len(self._underlying_prices),
            )

            # ---- Math filter ----
            candidates = self._filter_engine.filter(
                ticks,
                self._profile,
                self._underlying_prices,
                max_candidates=self._settings["ai_candidate_limit"],
            )

            if not candidates:
                logger.info("screening.no_candidates_after_filter")
                continue

            # ---- Build underlying contexts ----
            # In production: fetch fresh OHLCV from Polygon REST here.
            # For now we build a minimal context from what we know.
            contexts: dict[str, UnderlyingContext] = {}
            for sym, price in self._underlying_prices.items():
                contexts[sym] = UnderlyingContext(
                    symbol=sym, price=price
                )

            # ---- AI evaluation ----
            evaluations = await self._ai_client.evaluate(
                candidates,
                contexts,
                self._profile,
                max_contracts=self._settings["ai_candidate_limit"],
            )

            # ---- Output ----
            self._handle_evaluations(candidates, evaluations)

    # ------------------------------------------------------------------
    # Output handler — replace with DB write / alerting webhook in prod
    # ------------------------------------------------------------------

    def _handle_evaluations(self, candidates, evaluations) -> None:
        from rich.console import Console
        from rich.table import Table

        console = Console()
        table   = Table(title=f"[bold]Screening Results — {self._profile}[/bold]")
        table.add_column("Symbol",         style="cyan",  no_wrap=True)
        table.add_column("Strike/Exp",     style="white")
        table.add_column("Δ / IV%",        style="yellow")
        table.add_column("AnnRoC%",        style="green")
        table.add_column("AI",             style="bold")
        table.add_column("Confidence",     style="dim")
        table.add_column("Rationale",      style="dim",   max_width=55)

        eval_map = {e.contract_symbol: e for e in evaluations}

        for c in candidates:
            e = eval_map.get(c.tick.symbol)
            ai_rec  = e.recommendation if e else "—"
            ai_conf = e.confidence     if e else "—"
            ai_rat  = e.rationale[:55] if e else "—"

            color = {
                "strong_pass": "[green]",
                "pass":        "[bright_green]",
                "hold":        "[yellow]",
                "avoid":       "[red]",
            }.get(ai_rec, "")

            table.add_row(
                c.tick.symbol,
                f"${c.tick.strike:.0f} / {c.tick.expiration}",
                f"{c.tick.delta:.2f} / {(c.tick.implied_vol or 0)*100:.0f}%",
                f"{c.annualised_premium:.1f}" if c.annualised_premium else "—",
                f"{color}{ai_rec}",
                ai_conf,
                ai_rat,
            )

        console.print(table)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Real-Time Options Screener & AI Risk Adviser"
    )
    parser.add_argument(
        "--profile", "-p",
        choices=[p.value for p in RiskProfile],
        default=None,
        help="Risk profile (overrides DEFAULT_RISK_PROFILE env var)",
    )
    parser.add_argument(
        "--symbols", "-s",
        nargs="+",
        default=["SPY", "QQQ", "AAPL"],
        help="Underlying symbols to screen (space-separated)",
    )
    return parser.parse_args()


def main() -> None:
    args     = _parse_args()
    cfg      = _settings()
    profile_str = args.profile or cfg["default_risk_profile"]
    profile  = RiskProfile(profile_str)

    orchestrator = ScreenerOrchestrator(
        symbols             = [s.upper() for s in args.symbols],
        profile             = profile,
        settings            = cfg,
        screening_interval  = cfg["screening_interval"],
    )

    # Install uvloop as the event-loop policy (Linux only)
    # Provides ~2-4x higher async I/O throughput using libuv
    uvloop.install()
    loop = asyncio.get_event_loop()

    # Graceful shutdown on Ctrl-C / SIGTERM
    def _shutdown(sig, _frame):
        logger.info("orchestrator.shutdown_signal", signal=sig)
        orchestrator.stop()
        loop.stop()

    signal.signal(signal.SIGINT,  _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    try:
        loop.run_until_complete(orchestrator.run())
    finally:
        loop.close()
        logger.info("orchestrator.exited_cleanly")


if __name__ == "__main__":
    main()
