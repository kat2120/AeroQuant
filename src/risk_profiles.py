"""
optionscreener/profiles/risk_profiles.py

Translates discrete user risk tolerances (Conservative / Moderate / Aggressive)
into explicit, auditable mathematical filter boundaries.

Architecture note
-----------------
The filter is deliberately *data-driven* — each profile is a plain
`RiskBoundary` dataclass.  Adding a new profile or tweaking a boundary
requires only editing the `PROFILES` dict, not any control-flow logic.

The `MathFilterEngine` class is the single gate between the raw tick
stream and the AI layer.  Nothing reaches the LLM unless it passes every
criterion defined in the relevant profile.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Optional

from optionscreener.utils.logging import get_logger
from optionscreener.utils.models import (
    CandidateContract,
    OptionTick,
    OptionType,
    RiskProfile,
    ScreeningStatus,
)
from optionscreener.math.greeks import dte as calc_dte, enrich_tick_greeks

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Risk boundary dataclass
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RiskBoundary:
    """
    All filter thresholds for a single risk profile.
    None means "no constraint on this dimension."

    Conservative:   Low-delta short puts far OTM; high-liquidity underlyings only.
    Moderate:       Moderate-delta contracts; broader universe.
    Aggressive:     Wider delta range; higher IV acceptable; smaller universe ok.
    """
    name:               RiskProfile

    # ---- Greek bounds ---------------------------------------------------
    # For short put premium strategies, target negative-delta puts (e.g. -0.15 to -0.05)
    # Here we express absolute delta so the user doesn't need to remember sign.
    delta_abs_min:      float       # abs(delta) must be >= this
    delta_abs_max:      float       # abs(delta) must be <= this

    # ---- IV / volatility ------------------------------------------------
    iv_min:             float       # minimum IV (annualised decimal) — avoid dead options
    iv_max:             float       # maximum IV — avoid lottery tickets / vol crush risk

    # ---- Liquidity gates ------------------------------------------------
    min_open_interest:  int         # absolute OI — ensures fills are realistic
    min_daily_volume:   int         # minimum daily volume

    # ---- Spread / slippage ----------------------------------------------
    max_spread_pct:     float       # bid-ask spread as % of mid — execution quality gate

    # ---- Time constraints -----------------------------------------------
    min_dte:            int         # minimum days to expiration
    max_dte:            int         # maximum days to expiration

    # ---- Underlying universe --------------------------------------------
    allowed_underlyings: Optional[frozenset[str]] = None  # None = unrestricted
    min_underlying_price: float = 0.0    # avoid sub-penny underlyings
    max_underlying_price: Optional[float] = None

    # ---- Option type constraint -----------------------------------------
    allowed_option_types: frozenset[str] = field(
        default_factory=lambda: frozenset({"call", "put"})
    )

    # ---- Premium floor (annualised ROC proxy) ---------------------------
    # For CSPs: min acceptable annualised return on collateral
    min_annualised_premium_pct: Optional[float] = None


# ---------------------------------------------------------------------------
# Profile definitions
# ---------------------------------------------------------------------------

_CONSERVATIVE_UNDERLYINGS = frozenset({
    # Large-cap, liquid, index ETFs — the only universe for conservative CSPs
    "SPY", "QQQ", "IWM", "DIA",
    "AAPL", "MSFT", "AMZN", "GOOGL", "META", "NVDA", "TSLA", "JPM",
    "V", "MA", "BRK.B", "JNJ", "UNH", "XOM", "CVX",
})

PROFILES: dict[RiskProfile, RiskBoundary] = {

    RiskProfile.CONSERVATIVE: RiskBoundary(
        name                     = RiskProfile.CONSERVATIVE,
        # Short puts far OTM: target abs(delta) 0.05 – 0.15
        delta_abs_min            = 0.05,
        delta_abs_max            = 0.15,
        iv_min                   = 0.12,    # skip illiquid dead options
        iv_max                   = 0.55,    # avoid extreme vol events (earnings, crisis)
        min_open_interest        = 2_000,
        min_daily_volume         = 500,
        max_spread_pct           = 8.0,     # max 8% spread — tight liquidity required
        min_dte                  = 21,      # avoid gamma risk near expiry
        max_dte                  = 45,      # theta decay sweet spot
        allowed_underlyings      = _CONSERVATIVE_UNDERLYINGS,
        min_underlying_price     = 50.0,    # avoid micro-caps
        allowed_option_types     = frozenset({"put"}),  # CSP only
        min_annualised_premium_pct = 8.0,  # minimum 8% annualised ROC
    ),

    RiskProfile.MODERATE: RiskBoundary(
        name                     = RiskProfile.MODERATE,
        delta_abs_min            = 0.15,
        delta_abs_max            = 0.35,
        iv_min                   = 0.15,
        iv_max                   = 0.90,
        min_open_interest        = 500,
        min_daily_volume         = 100,
        max_spread_pct           = 15.0,
        min_dte                  = 14,
        max_dte                  = 60,
        allowed_underlyings      = None,    # no universe restriction
        min_underlying_price     = 10.0,
        allowed_option_types     = frozenset({"call", "put"}),
        min_annualised_premium_pct = 5.0,
    ),

    RiskProfile.AGGRESSIVE: RiskBoundary(
        name                     = RiskProfile.AGGRESSIVE,
        delta_abs_min            = 0.30,
        delta_abs_max            = 0.55,
        iv_min                   = 0.20,
        iv_max                   = 3.0,     # meme/event stocks — high IV is the point
        min_open_interest        = 100,
        min_daily_volume         = 25,
        max_spread_pct           = 25.0,
        min_dte                  = 7,
        max_dte                  = 30,
        allowed_underlyings      = None,
        min_underlying_price     = 1.0,
        allowed_option_types     = frozenset({"call", "put"}),
        min_annualised_premium_pct = None,  # no ROC floor — pure speculative
    ),
}


# ---------------------------------------------------------------------------
# Math filter engine
# ---------------------------------------------------------------------------

class MathFilterEngine:
    """
    Stateless filtering engine.  Given a list of OptionTick objects and
    a risk profile, returns only the contracts that clear every boundary
    defined for that profile, annotated as CandidateContract objects.

    Usage::

        engine = MathFilterEngine()
        candidates = engine.filter(ticks, RiskProfile.CONSERVATIVE,
                                   underlying_prices={"SPY": 450.10})
    """

    def __init__(self) -> None:
        self._profiles = PROFILES

    def filter(
        self,
        ticks:             list[OptionTick],
        profile:           RiskProfile,
        underlying_prices: dict[str, float],
        max_candidates:    int = 10,
    ) -> list[CandidateContract]:
        """
        Apply all math boundaries for `profile` to `ticks`.

        Parameters
        ----------
        ticks:              Raw OptionTick objects from the ingestion layer.
        profile:            Which risk profile to screen against.
        underlying_prices:  Map of {underlying_symbol: current_price}.
                            Ticks for underlyings not in this map are skipped.
        max_candidates:     Hard cap on returned candidates (best ranked first).

        Returns
        -------
        List of CandidateContract, status=PASSED, sorted by annualised premium desc.
        """
        boundary = self._profiles[profile]
        passed:   list[CandidateContract] = []
        rejected: list[CandidateContract] = []

        for tick in ticks:
            underlying_price = underlying_prices.get(tick.underlying)
            if underlying_price is None:
                continue   # can't score without underlying price

            # Enrich Greeks if needed
            enrich_tick_greeks(tick, underlying_price)

            reasons: list[str] = []
            self._check(tick, boundary, underlying_price, reasons)

            days = calc_dte(tick.expiration)
            moneyness = tick.strike / underlying_price if underlying_price else 0.0

            # Annualised premium for CSPs
            ann_premium: Optional[float] = None
            if tick.mid and tick.mid > 0 and tick.strike > 0 and days > 0:
                ann_premium = round(
                    (tick.mid / tick.strike) * (365 / max(days, 1)) * 100, 2
                )

            candidate = CandidateContract(
                tick              = tick,
                risk_profile      = profile,
                dte               = days,
                moneyness         = round(moneyness, 4),
                iv_rank           = None,   # enriched by historical IV module
                annualised_premium = ann_premium,
                status            = ScreeningStatus.PASSED if not reasons else ScreeningStatus.REJECTED,
                rejection_reasons = reasons,
            )

            if not reasons:
                passed.append(candidate)
            else:
                rejected.append(candidate)

        logger.info(
            "math_filter.complete",
            profile       = profile,
            input_count   = len(ticks),
            passed_count  = len(passed),
            rejected_count = len(rejected),
        )

        # Rank by annualised premium descending; fall back to IV
        passed.sort(
            key=lambda c: c.annualised_premium or c.tick.implied_vol or 0,
            reverse=True,
        )
        return passed[:max_candidates]

    # ------------------------------------------------------------------
    # Individual boundary checks — each appends a reason string on fail
    # ------------------------------------------------------------------

    def _check(
        self,
        tick:             OptionTick,
        b:                RiskBoundary,
        underlying_price: float,
        reasons:          list[str],
    ) -> None:
        """Run all boundary checks; populate `reasons` list on failures."""

        # 1. Option type
        opt_str = str(tick.option_type).lower().replace("optiontype.", "")
        if b.allowed_option_types and opt_str not in b.allowed_option_types:
            reasons.append(f"option_type={opt_str} not in {b.allowed_option_types}")

        # 2. Underlying universe
        if b.allowed_underlyings and tick.underlying not in b.allowed_underlyings:
            reasons.append(f"underlying={tick.underlying} not in allowed universe")

        # 3. Underlying price
        if underlying_price < b.min_underlying_price:
            reasons.append(f"underlying_price={underlying_price} < min={b.min_underlying_price}")
        if b.max_underlying_price and underlying_price > b.max_underlying_price:
            reasons.append(f"underlying_price={underlying_price} > max={b.max_underlying_price}")

        # 4. Delta
        if tick.delta is None:
            reasons.append("delta=None (could not compute)")
        else:
            abs_delta = abs(tick.delta)
            if abs_delta < b.delta_abs_min:
                reasons.append(f"abs_delta={abs_delta:.3f} < min={b.delta_abs_min}")
            if abs_delta > b.delta_abs_max:
                reasons.append(f"abs_delta={abs_delta:.3f} > max={b.delta_abs_max}")

        # 5. Implied volatility
        if tick.implied_vol is None or math.isnan(tick.implied_vol):
            reasons.append("implied_vol=None")
        else:
            if tick.implied_vol < b.iv_min:
                reasons.append(f"iv={tick.implied_vol:.3f} < min={b.iv_min}")
            if tick.implied_vol > b.iv_max:
                reasons.append(f"iv={tick.implied_vol:.3f} > max={b.iv_max}")

        # 6. Open interest
        if tick.open_interest is None or tick.open_interest < b.min_open_interest:
            reasons.append(
                f"oi={tick.open_interest} < min={b.min_open_interest}"
            )

        # 7. Daily volume
        if tick.volume is not None and tick.volume < b.min_daily_volume:
            reasons.append(f"volume={tick.volume} < min={b.min_daily_volume}")

        # 8. Spread quality
        if tick.mid and tick.bid is not None and tick.ask is not None:
            spread_pct = ((tick.ask - tick.bid) / tick.mid * 100) if tick.mid > 0 else 999
            if spread_pct > b.max_spread_pct:
                reasons.append(f"spread_pct={spread_pct:.1f}% > max={b.max_spread_pct}%")

        # 9. DTE
        days = calc_dte(tick.expiration)
        if days < b.min_dte:
            reasons.append(f"dte={days} < min={b.min_dte}")
        if days > b.max_dte:
            reasons.append(f"dte={days} > max={b.max_dte}")

        # 10. Annualised premium floor
        if b.min_annualised_premium_pct is not None and tick.mid and tick.strike and days > 0:
            ann = (tick.mid / tick.strike) * (365 / max(days, 1)) * 100
            if ann < b.min_annualised_premium_pct:
                reasons.append(
                    f"ann_premium={ann:.1f}% < min={b.min_annualised_premium_pct}%"
                )
