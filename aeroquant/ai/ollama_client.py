"""
aeroquant/ai/ollama_client.py
──────────────────────────────
LLM integration for fat-premium strike selection.

v2 design — the LLM no longer just rates pre-filtered contracts.
It receives the full strike ladder for each symbol and picks THE BEST
SINGLE STRIKE to trade, with full technical reasoning.

Output per symbol:
  - recommended_strike
  - option_type (put/call)
  - expiry
  - entry_price target
  - exit_target (when to close for profit)
  - max_loss (margin / defined risk)
  - technical_reasoning (why this strike given trend/RSI/ATR/S-R levels)
  - premium_reasoning (why this premium is fat relative to risk)
  - key_risk
"""
from __future__ import annotations

import json
import re
from typing import Dict, List, Optional

import httpx

from aeroquant.math.technicals import UnderlyingContext
from aeroquant.utils.logging import get_logger
from aeroquant.utils.models import (
    AIEvaluation,
    CandidateContract,
    ConfidenceLevel,
    Recommendation,
    StrikeRecommendation,
)

logger = get_logger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# Prompt builder
# ──────────────────────────────────────────────────────────────────────────────

class PromptBuilder:

    SYSTEM_PROMPT = """You are an expert options trader specialising in premium selling and technical analysis. Your job is to hunt for the fattest, highest-quality option premium opportunities.

For each underlying symbol provided, analyse the full strike ladder and pick THE SINGLE BEST STRIKE to trade. Consider:
- Where premium is fattest relative to risk (IV rank, theta decay, spread tightness)
- Technical levels (support/resistance, ATR, trend, RSI, MACD) to place strikes safely
- Strike placement: for puts, ideally below support; for calls, above resistance
- Premium quality: annualised return vs assignment/loss risk

Respond ONLY with a valid JSON array — one object per symbol. No prose, no markdown, no commentary.

Each object must have EXACTLY these fields:
{
  "symbol": "<string>",
  "recommended_strike": <number>,
  "option_type": "<call|put>",
  "expiry": "<YYYY-MM-DD>",
  "contract_symbol": "<string>",
  "recommendation": "<strong_pass|pass|neutral|avoid|strong_avoid>",
  "confidence": "<high|medium|low>",
  "entry_price": <number>,
  "exit_target": <number>,
  "max_loss": <number>,
  "annualised_return": <number>,
  "technical_reasoning": "<max 500 chars — explain WHY this strike given the technicals>",
  "premium_reasoning": "<max 300 chars — explain WHY this premium is fat>",
  "key_risk": "<max 200 chars>"
}"""

    @staticmethod
    def build_user_message(
        candidates_by_symbol: Dict[str, List[CandidateContract]],
        underlying_contexts: dict[str, Optional[UnderlyingContext]],
        risk_profile: str,
    ) -> str:
        lines = [
            f"RISK PROFILE: {risk_profile.upper()}",
            f"GOAL: Find the fattest premium opportunity per symbol. Rank by premium quality, not just yield.",
            "",
        ]

        for symbol, candidates in candidates_by_symbol.items():
            ctx = underlying_contexts.get(symbol)
            lines.append(f"{'='*60}")
            lines.append(f"SYMBOL: {symbol}")

            # Technical context block
            if ctx:
                lines.append(f"\n[TECHNICAL CONTEXT]")
                lines.append(f"  Price:       ${ctx.current_price:.2f}")
                lines.append(f"  SMA20:       ${ctx.sma_20:.2f} ({ctx.pct_from_sma20:+.1f}%) — {ctx.trend}")
                sma50_str = f"${ctx.sma_50:.2f}" if ctx.sma_50 else "N/A"
                lines.append(f"  SMA50:       {sma50_str}")
                lines.append(f"  RSI(14):     {ctx.rsi_14:.1f}" if ctx.rsi_14 else "  RSI(14):     N/A")
                lines.append(f"  MACD:        {ctx.macd_signal} (hist={ctx.macd_histogram:+.4f})" if ctx.macd_histogram is not None else f"  MACD:        {ctx.macd_signal}")
                lines.append(f"  ATR(14):     ${ctx.atr_14:.2f} ({ctx.atr_pct:.1f}% of price)" if ctx.atr_14 else "  ATR(14):     N/A")
                lines.append(f"  Volume:      {ctx.volume_vs_avg}")
                if ctx.nearest_support:
                    lines.append(f"  Support:     ${ctx.nearest_support:.2f} ({ctx.pct_to_support:+.1f}% from price)")
                if ctx.nearest_resistance:
                    lines.append(f"  Resistance:  ${ctx.nearest_resistance:.2f} ({ctx.pct_to_resistance:+.1f}% from price)")
            else:
                lines.append("  [Technical context unavailable]")

            # Strike ladder
            lines.append(f"\n[STRIKE LADDER — sorted by premium score, fattest first]")
            lines.append(f"  {'#':<3} {'Contract':<26} {'Type':<5} {'Strike':>7} {'Expiry':<12} {'DTE':>4} {'Delta':>7} {'IV%':>6} {'Theta':>7} {'Mid$':>6} {'AnnRoC%':>8} {'PremScore':>10} {'OI':>7}")
            lines.append(f"  {'-'*120}")

            for i, c in enumerate(candidates, 1):
                t = c.tick
                iv_pct   = f"{t.implied_vol*100:.1f}%" if t.implied_vol else " N/A"
                delta_s  = f"{t.delta:+.3f}"           if t.delta is not None else "  N/A"
                theta_s  = f"{t.theta:.4f}"            if t.theta is not None else "  N/A"
                lines.append(
                    f"  {i:<3} {t.contract_symbol:<26} {t.option_type.value.upper():<5} "
                    f"${t.strike:>6.2f} {str(t.expiry):<12} {c.dte:>4} "
                    f"{delta_s:>7} {iv_pct:>6} {theta_s:>7} "
                    f"${t.mid_price:>5.3f} {c.annualised_return:>7.1f}% "
                    f"{c.premium_score:>10.4f} {t.open_interest:>7,}"
                )

            lines.append("")
            lines.append(
                f"  → Pick the single best strike for {symbol}. "
                f"Place it relative to technicals. Justify with ATR/support/resistance."
            )
            lines.append("")

        lines.append("Return a JSON array with one object per symbol. Raw JSON only.")
        return "\n".join(lines)


# ──────────────────────────────────────────────────────────────────────────────
# Ollama client
# ──────────────────────────────────────────────────────────────────────────────

class OllamaClient:

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "llama3:8b",
        temperature: float = 0.15,
        timeout: float = 60.0,   # increased — richer prompt needs more time
    ) -> None:
        self.base_url    = base_url.rstrip("/")
        self.model       = model
        self.temperature = temperature
        self.timeout     = timeout

    async def pick_strikes(
        self,
        candidates: List[CandidateContract],
        underlying_contexts: dict[str, Optional[UnderlyingContext]],
        risk_profile: str,
    ) -> List[StrikeRecommendation]:
        """
        Main method: group candidates by symbol, send the full strike ladder
        to the LLM, and get back one recommended strike per symbol.
        """
        if not candidates:
            return []

        # Group by symbol
        by_symbol: Dict[str, List[CandidateContract]] = {}
        for c in candidates:
            by_symbol.setdefault(c.tick.symbol, []).append(c)

        user_message = PromptBuilder.build_user_message(
            by_symbol, underlying_contexts, risk_profile
        )

        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": PromptBuilder.SYSTEM_PROMPT},
                {"role": "user",   "content": user_message},
            ],
            "stream": False,
            "options": {
                "temperature": self.temperature,
                "num_predict": 2048,   # more tokens for richer output
            },
        }

        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.post(f"{self.base_url}/api/chat", json=payload)
                response.raise_for_status()
                data = response.json()
        except httpx.ConnectError:
            logger.error("ollama.connect_error", hint="systemctl start ollama")
            return []
        except httpx.TimeoutException:
            logger.warning("ollama.timeout", timeout=self.timeout)
            return []
        except Exception as exc:
            logger.error("ollama.request_error", error=str(exc))
            return []

        raw_text = data.get("message", {}).get("content", "")
        return self._parse_strike_picks(raw_text, candidates)

    # kept for fallback / dry-run compatibility
    async def evaluate(
        self,
        candidates: List[CandidateContract],
        underlying_contexts: dict[str, Optional[UnderlyingContext]],
        risk_profile: str,
    ) -> List[AIEvaluation]:
        """Legacy per-contract evaluation — used in math-only / dry-run mode."""
        picks = await self.pick_strikes(candidates, underlying_contexts, risk_profile)
        # Convert StrikeRecommendation → AIEvaluation for backward compat
        evals = []
        for p in picks:
            evals.append(AIEvaluation(
                contract_symbol=p.contract_symbol,
                recommendation=p.recommendation,
                confidence=p.confidence,
                rationale=p.technical_reasoning[:300],
                key_risk=p.key_risk,
            ))
        return evals

    def _parse_strike_picks(
        self,
        raw_text: str,
        candidates: List[CandidateContract],
    ) -> List[StrikeRecommendation]:
        cleaned = re.sub(r"```(?:json)?\s*", "", raw_text).strip()

        try:
            parsed = json.loads(cleaned)
        except json.JSONDecodeError:
            match = re.search(r"\[.*\]", cleaned, re.DOTALL)
            if match:
                try:
                    parsed = json.loads(match.group())
                except json.JSONDecodeError:
                    logger.warning("ollama.parse_failed", raw=raw_text[:300])
                    return []
            else:
                logger.warning("ollama.no_json_found", raw=raw_text[:300])
                return []

        if not isinstance(parsed, list):
            logger.warning("ollama.not_a_list")
            return []

        picks: List[StrikeRecommendation] = []

        for item in parsed:
            if not isinstance(item, dict):
                continue
            try:
                rec_raw = item.get("recommendation", "neutral")
                try:
                    rec = Recommendation(rec_raw)
                except ValueError:
                    rec = Recommendation.NEUTRAL

                conf_raw = item.get("confidence", "low")
                try:
                    conf = ConfidenceLevel(conf_raw)
                except ValueError:
                    conf = ConfidenceLevel.LOW

                pick = StrikeRecommendation(
                    symbol=str(item.get("symbol", "")),
                    recommended_strike=float(item.get("recommended_strike", 0)),
                    option_type=str(item.get("option_type", "put")),
                    expiry=str(item.get("expiry", "")),
                    contract_symbol=str(item.get("contract_symbol", "")),
                    recommendation=rec,
                    confidence=conf,
                    entry_price=float(item.get("entry_price", 0)),
                    exit_target=float(item.get("exit_target", 0)),
                    max_loss=float(item.get("max_loss", 0)),
                    annualised_return=float(item.get("annualised_return", 0)),
                    technical_reasoning=str(item.get("technical_reasoning", ""))[:500],
                    premium_reasoning=str(item.get("premium_reasoning", ""))[:300],
                    key_risk=str(item.get("key_risk", ""))[:200],
                )
                picks.append(pick)

            except Exception as exc:
                logger.debug("ollama.item_parse_error", error=str(exc), item=item)

        logger.info("ollama.picks", model=self.model, returned=len(picks))
        return picks

    async def health_check(self) -> bool:
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                r = await client.get(f"{self.base_url}/api/tags")
                r.raise_for_status()
                tags   = r.json()
                models = [m["name"] for m in tags.get("models", [])]
                available = any(self.model in m for m in models)
                if not available:
                    logger.warning("ollama.model_not_found", model=self.model, available=models)
                return available
        except Exception as exc:
            logger.warning("ollama.health_check_failed", error=str(exc))
            return False
