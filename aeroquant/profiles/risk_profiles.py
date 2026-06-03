"""
aeroquant/profiles/risk_profiles.py
────────────────────────────────────
Translates risk tolerance levels into explicit mathematical filter boundaries.

Key change from v1: contracts are now ranked by premium_score (fat premium
quality = IV * |theta| / spread_pct) rather than raw annualised return.
This ensures the LLM sees the genuinely fattest premium opportunities first.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date
from typing import List, Tuple

from aeroquant.utils.logging import get_logger
from aeroquant.utils.models import CandidateContract, OptionTick, OptionType, RiskProfile

logger = get_logger(__name__)


@dataclass(frozen=True)
class RiskBoundary:
    """Mathematical constraints for a given risk profile."""
    delta_min:             float
    delta_max:             float
    dte_min:               int
    dte_max:               int
    min_open_interest:     int
    min_daily_volume:      int
    min_mid_price:         float
    max_spread_pct:        float
    iv_min:                float
    iv_max:                float
    min_annualised_return: float
    allowed_types:         str = "both"
    # New: minimum IV * |theta| product — ensures meaningful premium
    min_premium_score:     float = 0.0


PROFILES: dict[RiskProfile, RiskBoundary] = {

    RiskProfile.CONSERVATIVE: RiskBoundary(
        # Far OTM puts — fat steady premium, low assignment risk
        delta_min=0.05,
        delta_max=0.20,      # slightly widened to catch more candidates
        dte_min=21,
        dte_max=45,
        min_open_interest=300,
        min_daily_volume=30,
        min_mid_price=0.08,
        max_spread_pct=0.45,
        iv_min=0.12,
        iv_max=0.60,
        min_annualised_return=5.0,
        allowed_types="put",
        min_premium_score=0.01,
    ),

    RiskProfile.MODERATE: RiskBoundary(
        # Mid-range delta — balance of premium and risk
        delta_min=0.15,
        delta_max=0.40,
        dte_min=14,
        dte_max=60,
        min_open_interest=150,
        min_daily_volume=15,
        min_mid_price=0.05,
        max_spread_pct=0.55,
        iv_min=0.10,
        iv_max=0.90,
        min_annualised_return=8.0,
        allowed_types="both",
        min_premium_score=0.005,
    ),

    RiskProfile.AGGRESSIVE: RiskBoundary(
        # Near ATM, short DTE — maximum premium capture
        delta_min=0.25,
        delta_max=0.55,
        dte_min=5,
        dte_max=30,
        min_open_interest=80,
        min_daily_volume=8,
        min_mid_price=0.05,
        max_spread_pct=0.65,
        iv_min=0.10,
        iv_max=2.50,
        min_annualised_return=12.0,
        allowed_types="both",
        min_premium_score=0.002,
    ),
}


class MathFilterEngine:
    """
    Applies risk boundary filters to a batch of OptionTick objects.
    Returns contracts ranked by premium_score descending (fattest premium first).
    Sends up to MAX_CANDIDATES to the LLM for strike selection.
    """

    MAX_CANDIDATES = 10   # increased from 5 — give LLM a fuller strike ladder

    def __init__(self, profile: RiskProfile) -> None:
        self.profile  = profile
        self.boundary = PROFILES[profile]
        logger.info("filter_engine.init", profile=profile.value)

    def filter(self, ticks: List[OptionTick]) -> List[CandidateContract]:
        """
        Filter ticks and return top candidates ranked by premium_score.
        """
        passed: List[CandidateContract] = []

        for tick in ticks:
            ok, _ = self._check(tick)
            if ok:
                passed.append(CandidateContract(tick=tick))

        # Sort by premium_score (fat premium first), break ties by annualised_return
        passed.sort(
            key=lambda c: (c.premium_score, c.annualised_return),
            reverse=True,
        )
        top = passed[:self.MAX_CANDIDATES]

        # Assign relative filter scores (1.0 = best in batch)
        for i, candidate in enumerate(top):
            score = 1.0 - (i / max(len(top), 1))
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
        """Run all filter checks. Collects ALL failure reasons."""
        b = self.boundary
        reasons: List[str] = []

        # 1. Option type
        if b.allowed_types != "both":
            if tick.option_type.value != b.allowed_types:
                reasons.append(f"type={tick.option_type.value} not in allowed={b.allowed_types}")

        # 2. Delta bounds
        delta = tick.delta
        if delta is None:
            reasons.append("delta=None")
        else:
            abs_delta = abs(delta)
            if not (b.delta_min <= abs_delta <= b.delta_max):
                reasons.append(f"|delta|={abs_delta:.3f} outside [{b.delta_min},{b.delta_max}]")

        # 3. DTE
        today = date.today()
        dte   = (tick.expiry - today).days
        if not (b.dte_min <= dte <= b.dte_max):
            reasons.append(f"dte={dte} outside [{b.dte_min},{b.dte_max}]")

        # 4. Open interest
        if tick.open_interest < b.min_open_interest:
            reasons.append(f"oi={tick.open_interest} < min={b.min_open_interest}")

        # 5. Volume
        if tick.volume < b.min_daily_volume:
            reasons.append(f"vol={tick.volume} < min={b.min_daily_volume}")

        # 6. Mid price floor
        if tick.mid_price < b.min_mid_price:
            reasons.append(f"mid={tick.mid_price:.4f} < min={b.min_mid_price}")

        # 7. Spread quality
        if tick.mid_price > 0 and tick.spread > 0:
            spread_pct = tick.spread / tick.mid_price
            if spread_pct > b.max_spread_pct:
                reasons.append(f"spread_pct={spread_pct:.2f} > max={b.max_spread_pct}")

        # 8. IV range
        iv = tick.implied_vol
        if iv is None or iv <= 0:
            reasons.append("iv=None")
        elif not (b.iv_min <= iv <= b.iv_max):
            reasons.append(f"iv={iv:.3f} outside [{b.iv_min},{b.iv_max}]")

        # 9. Not expired
        if dte <= 0:
            reasons.append(f"expired (dte={dte})")

        # 10. Annualised return threshold
        if dte > 0 and tick.strike > 0 and tick.mid_price > 0:
            ann_return = (tick.mid_price / tick.strike) * (365 / dte) * 100
            if ann_return < b.min_annualised_return:
                reasons.append(f"ann_return={ann_return:.1f}% < min={b.min_annualised_return}%")

        # 11. Premium score threshold (iv * theta product)
        iv    = tick.implied_vol or 0.0
        theta = abs(tick.theta or 0.0)
        sp    = max((tick.spread / tick.mid_price) if tick.mid_price > 0 else 1.0, 0.01)
        if iv > 0 and theta > 0:
            ps = (iv * theta * 1000) / sp
            if ps < b.min_premium_score:
                reasons.append(f"premium_score={ps:.4f} < min={b.min_premium_score}")

        return (len(reasons) == 0), reasons
