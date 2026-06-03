"""
aeroquant/profiles/risk_profiles.py
────────────────────────────────────
Translates risk tolerance levels (Conservative / Moderate / Aggressive)
into explicit mathematical filter boundaries, then applies them.

Design principles:
  - RiskBoundary is a frozen dataclass — pure data, not behaviour.
  - All filtering logic lives in MathFilterEngine, not in boundaries.
  - Every rejected contract reports ALL failure reasons, not just the first.
  - PROFILES is the single source of truth for all thresholds.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date
from typing import List, Optional, Tuple

from aeroquant.utils.logging import get_logger
from aeroquant.utils.models import CandidateContract, OptionTick, OptionType, RiskProfile

logger = get_logger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# Risk Boundary Definitions
# ──────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class RiskBoundary:
    """
    Mathematical constraints for a given risk profile.
    All values are inclusive bounds unless noted.
    """
    # Delta range (absolute value)
    delta_min:      float   # minimum |delta|
    delta_max:      float   # maximum |delta|

    # Days to expiry window
    dte_min:        int     # minimum DTE
    dte_max:        int     # maximum DTE

    # Liquidity gates
    min_open_interest:  int     # minimum open interest per contract
    min_daily_volume:   int     # minimum daily volume
    min_mid_price:      float   # minimum option mid-price ($)

    # Spread quality (spread / mid_price — lower is tighter)
    max_spread_pct:     float   # maximum bid-ask spread as % of mid

    # IV range (decimal: 0.10 = 10%)
    iv_min:         float
    iv_max:         float

    # Annualised return threshold (%)
    min_annualised_return: float

    # Option type filter: "put", "call", or "both"
    allowed_types:  str = "both"


# ── Single source of truth for all profile thresholds ────────────────────────
PROFILES: dict[RiskProfile, RiskBoundary] = {

    RiskProfile.CONSERVATIVE: RiskBoundary(
        # Far OTM puts — premium generation with low assignment risk
        delta_min=0.05,
        delta_max=0.15,
        dte_min=21,
        dte_max=45,
        min_open_interest=500,
        min_daily_volume=50,
        min_mid_price=0.10,
        max_spread_pct=0.40,     # tight spread required
        iv_min=0.12,
        iv_max=0.55,
        min_annualised_return=6.0,
        allowed_types="put",
    ),

    RiskProfile.MODERATE: RiskBoundary(
        # Slightly closer to ATM — more premium, higher delta
        delta_min=0.15,
        delta_max=0.35,
        dte_min=14,
        dte_max=60,
        min_open_interest=200,
        min_daily_volume=20,
        min_mid_price=0.05,
        max_spread_pct=0.50,
        iv_min=0.10,
        iv_max=0.80,
        min_annualised_return=10.0,
        allowed_types="both",
    ),

    RiskProfile.AGGRESSIVE: RiskBoundary(
        # Near ATM, short DTE — maximum premium, maximum gamma risk
        delta_min=0.25,
        delta_max=0.50,
        dte_min=7,
        dte_max=30,
        min_open_interest=100,
        min_daily_volume=10,
        min_mid_price=0.05,
        max_spread_pct=0.60,
        iv_min=0.10,
        iv_max=2.00,
        min_annualised_return=15.0,
        allowed_types="both",
    ),
}


# ──────────────────────────────────────────────────────────────────────────────
# Filter Engine
# ──────────────────────────────────────────────────────────────────────────────

class MathFilterEngine:
    """
    Applies risk boundary filters to a batch of OptionTick objects.

    Usage:
        engine = MathFilterEngine(profile=RiskProfile.CONSERVATIVE)
        candidates = engine.filter(ticks)
    """

    def __init__(self, profile: RiskProfile) -> None:
        self.profile  = profile
        self.boundary = PROFILES[profile]
        logger.info("filter_engine.init", profile=profile.value)

    def filter(self, ticks: List[OptionTick]) -> List[CandidateContract]:
        """
        Filter and rank a list of ticks.

        Returns up to MAX_CANDIDATES CandidateContracts sorted by
        annualised return descending.
        """
        MAX_CANDIDATES = 5
        passed: List[Tuple[CandidateContract, List[str]]] = []

        for tick in ticks:
            ok, reasons = self._check(tick)
            if ok:
                candidate = CandidateContract(tick=tick)
                passed.append((candidate, reasons))

        # Sort by annualised return (best first)
        passed.sort(key=lambda x: x[0].annualised_return, reverse=True)
        top = [c for c, _ in passed[:MAX_CANDIDATES]]

        # Assign composite scores (1.0 = best in batch)
        for i, candidate in enumerate(top):
            score = 1.0 - (i / max(len(top), 1))
            # Pydantic model — update via model_copy
            top[i] = candidate.model_copy(update={"filter_score": round(score, 3)})

        logger.info(
            "filter_engine.results",
            profile=self.profile.value,
            input_count=len(ticks),
            passed_count=len(passed),
            returned_count=len(top),
        )
        return top

    def _check(self, tick: OptionTick) -> Tuple[bool, List[str]]:
        """
        Run all 10 filter checks against the tick.
        Collects ALL failure reasons (does not short-circuit).

        Returns:
            (passed: bool, reasons: list of failure strings)
        """
        b = self.boundary
        reasons: List[str] = []

        # 1. Option type filter
        if b.allowed_types != "both":
            if tick.option_type.value != b.allowed_types:
                reasons.append(f"type={tick.option_type.value} not in allowed={b.allowed_types}")

        # 2. Delta bounds (use absolute value)
        delta = tick.delta
        if delta is None:
            reasons.append("delta=None (could not be computed)")
        else:
            abs_delta = abs(delta)
            if not (b.delta_min <= abs_delta <= b.delta_max):
                reasons.append(
                    f"|delta|={abs_delta:.3f} outside [{b.delta_min}, {b.delta_max}]"
                )

        # 3. Days to expiry
        today = date.today()
        dte   = (tick.expiry - today).days
        if not (b.dte_min <= dte <= b.dte_max):
            reasons.append(f"dte={dte} outside [{b.dte_min}, {b.dte_max}]")

        # 4. Open interest
        if tick.open_interest < b.min_open_interest:
            reasons.append(
                f"open_interest={tick.open_interest} < min={b.min_open_interest}"
            )

        # 5. Daily volume
        if tick.volume < b.min_daily_volume:
            reasons.append(f"volume={tick.volume} < min={b.min_daily_volume}")

        # 6. Mid price floor
        if tick.mid_price < b.min_mid_price:
            reasons.append(f"mid_price={tick.mid_price:.4f} < min={b.min_mid_price}")

        # 7. Spread quality
        if tick.mid_price > 0 and tick.spread > 0:
            spread_pct = tick.spread / tick.mid_price
            if spread_pct > b.max_spread_pct:
                reasons.append(
                    f"spread_pct={spread_pct:.2f} > max={b.max_spread_pct}"
                )

        # 8. Implied volatility range
        iv = tick.implied_vol
        if iv is None or iv <= 0:
            reasons.append("implied_vol=None")
        elif not (b.iv_min <= iv <= b.iv_max):
            reasons.append(f"iv={iv:.3f} outside [{b.iv_min}, {b.iv_max}]")

        # 9. DTE > 0 (can't price an expired option)
        if dte <= 0:
            reasons.append(f"expired (dte={dte})")

        # 10. Annualised return threshold (approximate at filter time)
        if dte > 0 and tick.strike > 0 and tick.mid_price > 0:
            ann_return = (tick.mid_price / tick.strike) * (365 / dte) * 100
            if ann_return < b.min_annualised_return:
                reasons.append(
                    f"ann_return={ann_return:.1f}% < min={b.min_annualised_return}%"
                )

        return (len(reasons) == 0), reasons
