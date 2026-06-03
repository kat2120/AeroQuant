"""
aeroquant/utils/models.py
─────────────────────────
Canonical data models for the entire pipeline.

Flow:
  raw yfinance dict
      → OptionTick              (normalised, immutable snapshot)
      → CandidateContract       (after math filter — enriched with analytics)
      → StrikeRecommendation    (LLM picks a specific strike with reasoning)
      → ScreeningResult         (final bundle for display)
"""
from __future__ import annotations

from datetime import date, datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field, computed_field, model_validator


# ──────────────────────────────────────────────────────────────────────────────
# Enums
# ──────────────────────────────────────────────────────────────────────────────

class OptionType(str, Enum):
    CALL = "call"
    PUT  = "put"


class RiskProfile(str, Enum):
    CONSERVATIVE = "conservative"
    MODERATE     = "moderate"
    AGGRESSIVE   = "aggressive"


class Recommendation(str, Enum):
    STRONG_PASS  = "strong_pass"
    PASS         = "pass"
    NEUTRAL      = "neutral"
    AVOID        = "avoid"
    STRONG_AVOID = "strong_avoid"


class ConfidenceLevel(str, Enum):
    HIGH   = "high"
    MEDIUM = "medium"
    LOW    = "low"


# ──────────────────────────────────────────────────────────────────────────────
# Stage 1 — Raw normalised tick from data provider
# ──────────────────────────────────────────────────────────────────────────────

class OptionTick(BaseModel):
    """
    A single normalised option quote.
    All fields that yfinance may omit are Optional.
    Greeks are populated by greeks.py if missing from the feed.
    """
    model_config = {"frozen": True}

    # Identity
    symbol:          str
    option_type:     OptionType
    strike:          float
    expiry:          date
    contract_symbol: str

    # Quote
    bid:             float = 0.0
    ask:             float = 0.0
    last_price:      float = 0.0
    volume:          int   = 0
    open_interest:   int   = 0

    # Greeks (may be None — computed later by greeks.py)
    delta:           Optional[float] = None
    gamma:           Optional[float] = None
    theta:           Optional[float] = None
    vega:            Optional[float] = None
    implied_vol:     Optional[float] = None   # decimal, e.g. 0.25 for 25%

    # Underlying snapshot at time of tick
    underlying_price: Optional[float] = None

    # Metadata
    fetched_at: datetime = Field(default_factory=datetime.utcnow)

    @computed_field  # type: ignore[misc]
    @property
    def mid_price(self) -> float:
        """Best-effort mid. Falls back to last_price if spread unavailable."""
        if self.bid > 0 and self.ask > 0:
            return round((self.bid + self.ask) / 2, 4)
        return self.last_price

    @computed_field  # type: ignore[misc]
    @property
    def spread(self) -> float:
        """Bid-ask spread. 0 if quotes unavailable."""
        if self.bid > 0 and self.ask > 0:
            return round(self.ask - self.bid, 4)
        return 0.0


# ──────────────────────────────────────────────────────────────────────────────
# Stage 2 — Enriched contract after math filter
# ──────────────────────────────────────────────────────────────────────────────

class CandidateContract(BaseModel):
    """
    Produced exclusively by MathFilterEngine.
    Carries the original tick plus derived analytics including premium score.
    """
    tick:              OptionTick
    dte:               int    = 0
    moneyness:         float  = 0.0
    annualised_return: float  = 0.0   # (premium / strike) * (365 / dte) * 100
    spread_pct:        float  = 0.0   # spread / mid — quality metric
    filter_score:      float  = 0.0   # composite rank score (higher = better)
    premium_score:     float  = 0.0   # fat premium score: IV * |theta| / (spread_pct + 0.01)

    @model_validator(mode="after")
    def _compute_derived(self) -> "CandidateContract":
        t = self.tick
        today = date.today()
        self.dte = max((t.expiry - today).days, 1)

        if t.underlying_price and t.underlying_price > 0:
            self.moneyness = round(t.strike / t.underlying_price, 4)

        if t.strike > 0 and self.dte > 0 and t.mid_price > 0:
            self.annualised_return = round(
                (t.mid_price / t.strike) * (365 / self.dte) * 100, 2
            )

        if t.mid_price > 0 and t.spread > 0:
            self.spread_pct = round(t.spread / t.mid_price, 4)

        # Premium score: reward high IV and fast theta decay, penalise wide spreads
        iv    = t.implied_vol or 0.0
        theta = abs(t.theta or 0.0)
        sp    = self.spread_pct if self.spread_pct > 0 else 0.01
        if iv > 0 and theta > 0:
            self.premium_score = round((iv * theta * 1000) / sp, 4)

        return self


# ──────────────────────────────────────────────────────────────────────────────
# Stage 3 — LLM strike recommendation
# ──────────────────────────────────────────────────────────────────────────────

class StrikeRecommendation(BaseModel):
    """
    The LLM's output: picks the single best strike for a given symbol
    and provides full technical reasoning.
    """
    symbol:               str
    recommended_strike:   float
    option_type:          str                    # "call" or "put"
    expiry:               str                    # ISO date string
    contract_symbol:      str
    recommendation:       Recommendation
    confidence:           ConfidenceLevel
    entry_price:          float                  # suggested mid to target
    exit_target:          float                  # price at which to close / take profit
    max_loss:             float                  # defined risk or margin required
    annualised_return:    float
    technical_reasoning:  str = Field(max_length=500)   # why this strike given technicals
    premium_reasoning:    str = Field(max_length=300)   # why this premium is fat
    key_risk:             str = Field(max_length=200)
    evaluated_at:         datetime = Field(default_factory=datetime.utcnow)


class AIEvaluation(BaseModel):
    """
    Legacy per-contract evaluation — kept for fallback / math-only mode display.
    """
    contract_symbol: str
    recommendation:  Recommendation
    confidence:      ConfidenceLevel
    rationale:       str = Field(max_length=300)
    key_risk:        str = Field(max_length=200)
    evaluated_at:    datetime = Field(default_factory=datetime.utcnow)


class ScreeningResult(BaseModel):
    """Bundles a candidate with its AI strike recommendation for display."""
    candidate:           CandidateContract
    strike_pick:         Optional[StrikeRecommendation] = None
    evaluation:          Optional[AIEvaluation] = None   # fallback if strike_pick unavailable
