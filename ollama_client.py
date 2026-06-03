"""
aeroquant/ai/ollama_client.py
──────────────────────────────
Local Ollama LLM integration for AI risk evaluation.

Design rules:
  - System prompt defines OUTPUT SCHEMA only — not context data.
  - User message carries all financial data — keeps system prompt small.
  - Max 5 contracts per call — prevents token overflow and keeps latency low.
  - temperature=0.15 — near-deterministic, consistent JSON output.
  - Resilient JSON parsing — handles markdown fences many models emit.
"""
from __future__ import annotations

import json
import re
from typing import List, Optional

import httpx

from aeroquant.math.technicals import UnderlyingContext
from aeroquant.utils.logging import get_logger
from aeroquant.utils.models import (
    AIEvaluation,
    CandidateContract,
    ConfidenceLevel,
    Recommendation,
)

logger = get_logger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# Prompt builder
# ──────────────────────────────────────────────────────────────────────────────

class PromptBuilder:
    """Builds structured prompts for options risk evaluation."""

    SYSTEM_PROMPT = """You are a quantitative options risk adviser. You will receive a list of pre-filtered option contracts and market context. Evaluate each contract and respond ONLY with a valid JSON array. No prose, no markdown fences, no commentary — raw JSON only.

Each element in the array must have exactly these fields:
{
  "contract_symbol": "<string>",
  "recommendation": "<strong_pass|pass|neutral|avoid|strong_avoid>",
  "confidence": "<high|medium|low>",
  "rationale": "<max 300 chars>",
  "key_risk": "<max 200 chars>"
}"""

    @staticmethod
    def build_user_message(
        candidates: List[CandidateContract],
        underlying_contexts: dict[str, Optional[UnderlyingContext]],
        risk_profile: str,
    ) -> str:
        """
        Serialise candidates into compact labelled plaintext.
        LLMs parse labelled text more reliably than raw JSON objects,
        and it's ~40% fewer tokens per contract at 5 contracts.
        """
        lines = [f"Risk Profile: {risk_profile.upper()}", ""]

        # Underlying context section
        lines.append("=== UNDERLYING MARKET CONTEXT ===")
        for symbol, ctx in underlying_contexts.items():
            if ctx:
                rsi_str = f"RSI={ctx.rsi_14:.0f}" if ctx.rsi_14 else "RSI=N/A"
                lines.append(
                    f"{symbol}: ${ctx.current_price:.2f} | "
                    f"SMA20=${ctx.sma_20:.2f} ({ctx.pct_from_sma20:+.1f}%) | "
                    f"{rsi_str} | Volume={ctx.volume_vs_avg} | Trend={ctx.trend}"
                )
            else:
                lines.append(f"{symbol}: context unavailable")
        lines.append("")

        # Contracts section
        lines.append("=== CANDIDATE CONTRACTS (pre-filtered, rank ordered) ===")
        for i, c in enumerate(candidates, 1):
            t = c.tick
            lines.append(
                f"#{i} {t.contract_symbol}\n"
                f"  Type={t.option_type.value.upper()} | Strike=${t.strike:.2f} | "
                f"Expiry={t.expiry} | DTE={c.dte}\n"
                f"  Δ={t.delta:.3f} | IV={t.implied_vol*100:.1f}% | "
                f"θ={t.theta:.4f} | γ={t.gamma:.5f}\n"
                f"  Mid=${t.mid_price:.4f} | Spread=${t.spread:.4f} | "
                f"SpreadPct={c.spread_pct*100:.1f}%\n"
                f"  OI={t.open_interest:,} | Vol={t.volume:,} | "
                f"AnnRoC={c.annualised_return:.1f}% | Moneyness={c.moneyness:.4f}\n"
            )

        lines.append("Evaluate each contract. Return JSON array only.")
        return "\n".join(lines)


# ──────────────────────────────────────────────────────────────────────────────
# Ollama client
# ──────────────────────────────────────────────────────────────────────────────

class OllamaClient:
    """
    Sends contract batches to a locally running Ollama instance and
    returns validated AIEvaluation objects.

    Args:
        base_url:    Ollama HTTP endpoint (default: http://localhost:11434)
        model:       Model name as it appears in `ollama list`
        temperature: Sampling temperature (0.15 = near-deterministic)
        timeout:     HTTP request timeout in seconds
    """

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "llama3:8b",
        temperature: float = 0.15,
        timeout: float = 30.0,
    ) -> None:
        self.base_url    = base_url.rstrip("/")
        self.model       = model
        self.temperature = temperature
        self.timeout     = timeout
        self._builder    = PromptBuilder()

    async def evaluate(
        self,
        candidates: List[CandidateContract],
        underlying_contexts: dict[str, Optional[UnderlyingContext]],
        risk_profile: str,
    ) -> List[AIEvaluation]:
        """
        Send candidates to Ollama and return a list of AIEvaluation objects.

        On any error (network, parse, validation), returns an empty list
        so the pipeline degrades gracefully — the math filter output is
        still actionable without AI annotations.
        """
        if not candidates:
            return []

        system_prompt = PromptBuilder.SYSTEM_PROMPT
        user_message  = PromptBuilder.build_user_message(
            candidates, underlying_contexts, risk_profile
        )

        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": user_message},
            ],
            "stream": False,
            "options": {
                "temperature": self.temperature,
                "num_predict": 1024,
            },
        }

        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.post(
                    f"{self.base_url}/api/chat",
                    json=payload,
                )
                response.raise_for_status()
                data = response.json()

        except httpx.ConnectError:
            logger.error(
                "ollama.connect_error",
                hint="Is Ollama running? Try: systemctl start ollama",
            )
            return []
        except httpx.TimeoutException:
            logger.warning("ollama.timeout", timeout=self.timeout)
            return []
        except Exception as exc:  # pylint: disable=broad-except
            logger.error("ollama.request_error", error=str(exc))
            return []

        raw_text = data.get("message", {}).get("content", "")
        return self._parse_response(raw_text, candidates)

    def _parse_response(
        self,
        raw_text: str,
        candidates: List[CandidateContract],
    ) -> List[AIEvaluation]:
        """
        Parse and validate the LLM's JSON response.
        Handles markdown fence wrapping which many models emit despite instructions.
        """
        # Strip markdown fences if present: ```json ... ``` or ``` ... ```
        cleaned = re.sub(r"```(?:json)?\s*", "", raw_text).strip()

        try:
            parsed = json.loads(cleaned)
        except json.JSONDecodeError:
            # Try to extract a JSON array from anywhere in the text
            match = re.search(r"\[.*\]", cleaned, re.DOTALL)
            if match:
                try:
                    parsed = json.loads(match.group())
                except json.JSONDecodeError:
                    logger.warning("ollama.parse_failed", raw=raw_text[:200])
                    return []
            else:
                logger.warning("ollama.no_json_found", raw=raw_text[:200])
                return []

        if not isinstance(parsed, list):
            logger.warning("ollama.not_a_list", type=type(parsed).__name__)
            return []

        evaluations: List[AIEvaluation] = []
        valid_symbols = {c.tick.contract_symbol for c in candidates}

        for item in parsed:
            if not isinstance(item, dict):
                continue
            try:
                symbol = item.get("contract_symbol", "")

                # Validate recommendation enum
                rec_raw = item.get("recommendation", "neutral")
                try:
                    rec = Recommendation(rec_raw)
                except ValueError:
                    rec = Recommendation.NEUTRAL

                # Validate confidence enum
                conf_raw = item.get("confidence", "low")
                try:
                    conf = ConfidenceLevel(conf_raw)
                except ValueError:
                    conf = ConfidenceLevel.LOW

                evaluation = AIEvaluation(
                    contract_symbol=symbol,
                    recommendation=rec,
                    confidence=conf,
                    rationale=str(item.get("rationale", ""))[:300],
                    key_risk=str(item.get("key_risk",   ""))[:200],
                )
                evaluations.append(evaluation)

            except Exception as exc:  # pylint: disable=broad-except
                logger.debug("ollama.item_parse_error", error=str(exc), item=item)

        logger.info(
            "ollama.evaluations",
            model=self.model,
            returned=len(evaluations),
            requested=len(candidates),
        )
        return evaluations

    async def health_check(self) -> bool:
        """Return True if Ollama is reachable and the model is available."""
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                r = await client.get(f"{self.base_url}/api/tags")
                r.raise_for_status()
                tags = r.json()
                models = [m["name"] for m in tags.get("models", [])]
                available = any(self.model in m for m in models)
                if not available:
                    logger.warning(
                        "ollama.model_not_found",
                        model=self.model,
                        available=models,
                        hint=f"Run: ollama pull {self.model}",
                    )
                return available
        except Exception as exc:
            logger.warning("ollama.health_check_failed", error=str(exc))
            return False
