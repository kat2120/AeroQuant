"""
optionscreener/utils/models.py

Canonical Pydantic data models shared across all pipeline stages.
These are the single source of truth for option contract shapes —
every ingestion adapter, math filter, and AI prompt builder
receives and emits these types.
"""
from __future__ import annotations

import enum
from datetime import date, datetime
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator, model_validator


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------

class OptionType(str, enum.Enum):
    CALL = "call"
    PUT  = "put"


class RiskProfile(str, enum.Enum):
    CONSERVATIVE = "conservative"
    MODERATE     = "moderate"
    AGGRESSIVE   = "aggressive"


class ScreeningStatus(str, enum.Enum):
    """Tracking label attached by the math filter layer."""
    PASSED    = "passed"
    REJECTED  = "rejected"
    PENDING   = "pending"


# ---------------------------------------------------------------------------
# Raw tick off the wire (ingestion layer output)
# ---------------------------------------------------------------------------

class OptionTick(BaseModel):
    """
    Minimal normalised snapshot of a single option quote as it arrives
    from a WebSocket feed.  All fields are Optional so partial updates
    (e.g. trade-only or quote-only ticks) can be represented without
    fabricating values.
    """
    # Identity
    symbol:           str                     # OCC-style: AAPL240119C00190000
    underlying:       str                     # e.g. "AAPL"
    option_type:      OptionType
    strike:           float
    expiration:       date

    # Pricing
    bid:              Optional[float] = None
    ask:              Optional[float] = None
    last:             Optional[float] = None
    mid:              Optional[float] = Field(default=None, description="Computed (bid+ask)/2")

    # Volume / liquidity
    volume:           Optional[int]   = None
    open_interest:    Optional[int]   = None

    # Greeks (may be exchange-provided or locally computed)
    delta:            Optional[float] = None
    gamma:            Optional[float] = None
    theta:            Optional[float] = None
    vega:             Optional[float] = None
    implied_vol:      Optional[float] = None   # annualised, decimal (0.35 = 35%)

    # Underlying snapshot at tick time
    underlying_price: Optional[float] = None

    # Metadata
    received_at:      datetime = Field(default_factory=datetime.utcnow)
    sequence:         Optional[int]   = None   # exchange sequence number

    @model_validator(mode="after")
    def _compute_mid(self) -> "OptionTick":
        if self.mid is None and self.bid is not None and self.ask is not None:
            self.mid = round((self.bid + self.ask) / 2, 4)
        return self

    @field_validator("delta")
    @classmethod
    def _delta_bounds(cls, v: Optional[float]) -> Optional[float]:
        if v is not None and not (-1.0 <= v <= 1.0):
            raise ValueError(f"Delta {v} outside [-1, 1]")
        return v

    @field_validator("implied_vol")
    @classmethod
    def _iv_positive(cls, v: Optional[float]) -> Optional[float]:
        if v is not None and v < 0:
            raise ValueError("Implied volatility cannot be negative")
        return v

    class Config:
        use_enum_values = True


# ---------------------------------------------------------------------------
# Filtered candidate contract (math layer output)
# ---------------------------------------------------------------------------

class CandidateContract(BaseModel):
    """
    Enriched option contract that has cleared the math filter stage.
    Adds computed analytics and a human-readable screening rationale
    that feeds directly into the AI prompt builder.
    """
    tick:               OptionTick
    status:             ScreeningStatus = ScreeningStatus.PENDING
    risk_profile:       RiskProfile

    # Locally computed analytics (populated by math.greeks module)
    dte:                int   = Field(..., description="Days to expiration")
    moneyness:          float = Field(..., description="strike / underlying_price")
    bid_ask_spread:     Optional[float] = None
    spread_pct:         Optional[float] = Field(
        default=None, description="Spread as % of mid — proxy for execution slippage"
    )
    iv_rank:            Optional[float] = Field(
        default=None,
        description="IV rank 0-100 relative to 52-week IV range (requires historical IV)",
    )
    annualised_premium: Optional[float] = Field(
        default=None,
        description="Premium / (strike * DTE/365) — return on capital proxy for CSPs",
    )

    # Rejection metadata
    rejection_reasons:  list[str] = Field(default_factory=list)
    filter_timestamp:   datetime  = Field(default_factory=datetime.utcnow)

    @model_validator(mode="after")
    def _compute_spread_metrics(self) -> "CandidateContract":
        t = self.tick
        if t.bid is not None and t.ask is not None:
            self.bid_ask_spread = round(t.ask - t.bid, 4)
            if t.mid and t.mid > 0:
                self.spread_pct = round(self.bid_ask_spread / t.mid * 100, 2)
        return self

    class Config:
        use_enum_values = True


# ---------------------------------------------------------------------------
# Underlying technical context (fed to AI alongside candidates)
# ---------------------------------------------------------------------------

class UnderlyingContext(BaseModel):
    symbol:                str
    price:                 float
    price_change_pct_1d:   Optional[float] = None
    rsi_14:                Optional[float] = None
    volume_ratio:          Optional[float] = Field(
        default=None, description="Today's volume / 20-day avg volume"
    )
    # Simple support / resistance levels computed by math.technicals
    nearest_support:       Optional[float] = None
    nearest_resistance:    Optional[float] = None
    pct_above_support:     Optional[float] = None   # (price - support) / support * 100
    vwap:                  Optional[float] = None
    above_vwap:            Optional[bool]  = None
    # 20/50-day SMA relationship
    sma_20:                Optional[float] = None
    sma_50:                Optional[float] = None
    trend_bias:            Optional[Literal["bullish", "bearish", "neutral"]] = None

    as_of:                 datetime = Field(default_factory=datetime.utcnow)


# ---------------------------------------------------------------------------
# AI evaluation result (AI layer output)
# ---------------------------------------------------------------------------

class AIEvaluation(BaseModel):
    contract_symbol: str
    recommendation:  Literal["strong_pass", "pass", "hold", "avoid"]
    confidence:      Literal["high", "medium", "low"]
    rationale:       str          = Field(..., max_length=800)
    key_risks:       list[str]    = Field(default_factory=list)
    model_used:      str
    inference_ms:    Optional[int] = None   # wall-clock inference latency
    evaluated_at:    datetime     = Field(default_factory=datetime.utcnow)
