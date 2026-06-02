"""
optionscreener/ai/ollama_client.py

Prompt orchestrator and HTTP client for local Ollama inference.

Design principles
-----------------
1. The LLM never sees raw option chains — only the pre-filtered
   CandidateContract list (2–5 contracts at most).
2. The system prompt is deterministic and structured so that:
     a. The model output is parseable JSON, not free prose.
     b. Token count is minimised → sub-second latency on Core Ultra 9.
3. A strict token budget (max_tokens=512) prevents the model from
   rambling — we want terse, actionable risk commentary, not an essay.
4. All HTTP is async (aiohttp) to keep the screener loop non-blocking.
5. Inference latency is measured wall-clock and stored on AIEvaluation.

Ollama API reference: http://localhost:11434/api/generate
"""
from __future__ import annotations

import json
import time
from typing import Optional

import aiohttp

from optionscreener.utils.logging import get_logger
from optionscreener.utils.models import (
    AIEvaluation,
    CandidateContract,
    RiskProfile,
    UnderlyingContext,
)

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_OLLAMA_GENERATE_URL = "/api/generate"
_OLLAMA_CHAT_URL     = "/api/chat"

_RECOMMENDATION_VALUES = {"strong_pass", "pass", "hold", "avoid"}
_CONFIDENCE_VALUES     = {"high", "medium", "low"}

# ---------------------------------------------------------------------------
# Prompt builder
# ---------------------------------------------------------------------------

class PromptBuilder:
    """
    Constructs the full system + user prompt payload for Ollama.

    Keeps prompts compact by:
      - Using a numbered contract list instead of verbose JSON blobs.
      - Trimming floats to 3 decimal places.
      - Expressing Greeks as intuitive English ("delta -0.12 (far OTM put)").
      - Capping underlying context to the 5 most decision-relevant indicators.
    """

    @staticmethod
    def build_system_prompt(profile: RiskProfile) -> str:
        profile_str = profile.value if hasattr(profile, "value") else str(profile)
        return (
            "You are a quantitative options risk analyst. "
            f"The user's risk profile is: {profile_str.upper()}. "
            "You will receive a short list of pre-filtered option contracts and "
            "basic underlying technical indicators. "
            "For each contract, output ONLY a JSON array. "
            "Each element must have exactly these keys: "
            '{"symbol": str, "recommendation": str, "confidence": str, '
            '"rationale": str, "key_risks": [str]}. '
            "recommendation must be one of: strong_pass, pass, hold, avoid. "
            "confidence must be one of: high, medium, low. "
            "rationale is a single sentence (max 120 chars). "
            "key_risks is a list of 1–3 short strings. "
            "Output ONLY valid JSON. No preamble. No markdown. No explanations."
        )

    @staticmethod
    def build_user_message(
        candidates:  list[CandidateContract],
        contexts:    dict[str, UnderlyingContext],
        max_contracts: int = 5,
    ) -> str:
        """
        Serialise up to `max_contracts` filtered contracts + their
        underlying technical context into a compact plaintext block.
        """
        lines: list[str] = ["### OPTION CONTRACTS TO EVALUATE\n"]

        for i, c in enumerate(candidates[:max_contracts], 1):
            t = c.tick
            ctx = contexts.get(t.underlying)

            lines.append(f"[{i}] {t.symbol}")
            lines.append(f"    Underlying: {t.underlying} @ ${t.underlying_price:.2f}" if t.underlying_price else f"    Underlying: {t.underlying}")
            lines.append(f"    Type: {str(t.option_type).upper().replace('OPTIONTYPE.', '')}  "
                         f"Strike: ${t.strike:.2f}  "
                         f"Expiry: {t.expiration}  "
                         f"DTE: {c.dte}d")

            # Greeks — only what matters for risk profiling
            greeks_parts = []
            if t.delta is not None:
                greeks_parts.append(f"Δ={t.delta:.3f}")
            if t.implied_vol is not None:
                greeks_parts.append(f"IV={t.implied_vol*100:.1f}%")
            if t.theta is not None:
                greeks_parts.append(f"θ={t.theta:.4f}/day")
            if greeks_parts:
                lines.append(f"    Greeks: {', '.join(greeks_parts)}")

            # Liquidity
            liq_parts = []
            if t.open_interest:
                liq_parts.append(f"OI={t.open_interest:,}")
            if t.volume:
                liq_parts.append(f"Vol={t.volume:,}")
            if c.spread_pct:
                liq_parts.append(f"Spread={c.spread_pct:.1f}%")
            if c.annualised_premium:
                liq_parts.append(f"AnnRoC={c.annualised_premium:.1f}%")
            if liq_parts:
                lines.append(f"    Liquidity: {', '.join(liq_parts)}")

            # Underlying technical context
            if ctx:
                tech_parts = []
                if ctx.trend_bias:
                    tech_parts.append(f"Trend={ctx.trend_bias}")
                if ctx.rsi_14:
                    tech_parts.append(f"RSI={ctx.rsi_14:.0f}")
                if ctx.pct_above_support:
                    tech_parts.append(f"AboveSupport={ctx.pct_above_support:.1f}%")
                if ctx.above_vwap is not None:
                    tech_parts.append(f"AboveVWAP={'yes' if ctx.above_vwap else 'no'}")
                if ctx.price_change_pct_1d:
                    tech_parts.append(f"1dChg={ctx.price_change_pct_1d:+.2f}%")
                if tech_parts:
                    lines.append(f"    Context: {', '.join(tech_parts)}")

            lines.append("")   # blank line between contracts

        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Ollama async HTTP client
# ---------------------------------------------------------------------------

class OllamaClient:
    """
    Async Ollama client that sends a structured prompt and parses
    the JSON response into a list of AIEvaluation objects.

    Parameters
    ----------
    base_url:    Ollama base URL (default http://localhost:11434).
    model:       Ollama model tag (e.g. "llama3:8b").
    max_tokens:  Hard token ceiling for model output.
    timeout:     aiohttp total timeout in seconds.
    temperature: Sampling temperature — lower = more deterministic.
    """

    def __init__(
        self,
        base_url:    str   = "http://localhost:11434",
        model:       str   = "llama3:8b",
        max_tokens:  int   = 512,
        timeout:     float = 25.0,
        temperature: float = 0.15,   # near-zero for deterministic structured output
    ) -> None:
        self._base_url    = base_url.rstrip("/")
        self._model       = model
        self._max_tokens  = max_tokens
        self._timeout     = aiohttp.ClientTimeout(total=timeout)
        self._temperature = temperature
        self._prompt_builder = PromptBuilder()

    async def evaluate(
        self,
        candidates:    list[CandidateContract],
        contexts:      dict[str, UnderlyingContext],
        profile:       RiskProfile,
        max_contracts: int = 5,
    ) -> list[AIEvaluation]:
        """
        Build prompt → call Ollama → parse response → return AIEvaluation list.

        Safely handles malformed JSON by returning a HOLD evaluation
        with the parse error as rationale rather than crashing the loop.
        """
        if not candidates:
            return []

        system_prompt = PromptBuilder.build_system_prompt(profile)
        user_message  = PromptBuilder.build_user_message(
            candidates, contexts, max_contracts
        )

        payload = {
            "model":  self._model,
            "system": system_prompt,
            "prompt": user_message,
            "stream": False,
            "options": {
                "temperature":  self._temperature,
                "num_predict":  self._max_tokens,
                "num_ctx":      2048,       # keep context window small → faster
                "repeat_penalty": 1.1,
            },
        }

        logger.info(
            "ollama.request",
            model         = self._model,
            contracts_cnt = min(len(candidates), max_contracts),
        )

        t0 = time.monotonic()
        raw_response: Optional[str] = None

        try:
            async with aiohttp.ClientSession(timeout=self._timeout) as session:
                async with session.post(
                    f"{self._base_url}{_OLLAMA_GENERATE_URL}",
                    json=payload,
                ) as resp:
                    resp.raise_for_status()
                    data = await resp.json(content_type=None)
                    raw_response = data.get("response", "")
        except aiohttp.ClientConnectorError:
            logger.error("ollama.connection_refused", url=self._base_url)
            return self._fallback_evaluations(candidates, "Ollama not reachable")
        except aiohttp.ServerTimeoutError:
            logger.warning("ollama.timeout", timeout_secs=self._timeout.total)
            return self._fallback_evaluations(candidates, "Ollama inference timeout")
        except Exception as exc:  # noqa: BLE001
            logger.error("ollama.unexpected_error", error=str(exc))
            return self._fallback_evaluations(candidates, str(exc))

        inference_ms = int((time.monotonic() - t0) * 1000)
        logger.info("ollama.response_received", inference_ms=inference_ms)

        return self._parse_response(
            raw_response or "",
            candidates[:max_contracts],
            inference_ms,
        )

    # ------------------------------------------------------------------
    # Response parsing
    # ------------------------------------------------------------------

    def _parse_response(
        self,
        raw:          str,
        candidates:   list[CandidateContract],
        inference_ms: int,
    ) -> list[AIEvaluation]:
        """
        Parse the model's JSON array output into AIEvaluation objects.
        Resilient to: leading/trailing whitespace, markdown fences,
        partial arrays, and missing keys.
        """
        # Strip markdown fences if the model wrapped output
        cleaned = raw.strip()
        if cleaned.startswith("```"):
            lines = cleaned.split("\n")
            cleaned = "\n".join(
                l for l in lines
                if not l.strip().startswith("```")
            ).strip()

        # Find the JSON array boundaries
        start = cleaned.find("[")
        end   = cleaned.rfind("]")
        if start == -1 or end == -1 or end <= start:
            logger.warning("ollama.json_array_not_found", raw=cleaned[:300])
            return self._fallback_evaluations(candidates, "Model did not return JSON array")

        try:
            items = json.loads(cleaned[start: end + 1])
        except json.JSONDecodeError as exc:
            logger.warning("ollama.json_decode_error", error=str(exc), raw=cleaned[:300])
            return self._fallback_evaluations(candidates, f"JSON parse error: {exc}")

        evaluations: list[AIEvaluation] = []
        for item in items:
            try:
                rec = str(item.get("recommendation", "hold")).lower()
                if rec not in _RECOMMENDATION_VALUES:
                    rec = "hold"

                conf = str(item.get("confidence", "low")).lower()
                if conf not in _CONFIDENCE_VALUES:
                    conf = "low"

                evaluations.append(AIEvaluation(
                    contract_symbol = item.get("symbol", "UNKNOWN"),
                    recommendation  = rec,   # type: ignore[arg-type]
                    confidence      = conf,  # type: ignore[arg-type]
                    rationale       = str(item.get("rationale", ""))[:800],
                    key_risks       = [str(r) for r in item.get("key_risks", [])],
                    model_used      = self._model,
                    inference_ms    = inference_ms,
                ))
            except Exception as exc:  # noqa: BLE001
                logger.warning("ollama.item_parse_error", error=str(exc), item=item)

        return evaluations

    # ------------------------------------------------------------------
    # Fallback: safe "hold" evaluations when Ollama is unavailable
    # ------------------------------------------------------------------

    def _fallback_evaluations(
        self, candidates: list[CandidateContract], reason: str
    ) -> list[AIEvaluation]:
        return [
            AIEvaluation(
                contract_symbol = c.tick.symbol,
                recommendation  = "hold",
                confidence      = "low",
                rationale       = f"AI evaluation unavailable: {reason[:80]}",
                key_risks       = ["AI layer offline — manual review required"],
                model_used      = self._model,
            )
            for c in candidates
        ]
