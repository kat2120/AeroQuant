"""
tests/unit/test_greeks_and_filter.py
─────────────────────────────────────
Unit tests for Black-Scholes Greeks and the MathFilterEngine.

Run:
    pytest tests/ -v
"""
from __future__ import annotations

from datetime import date, timedelta

import pytest

from aeroquant.math.greeks import (
    bs_delta,
    bs_gamma,
    bs_price,
    bs_theta,
    bs_vega,
    enrich_tick_greeks,
    solve_iv,
)
from aeroquant.profiles.risk_profiles import MathFilterEngine
from aeroquant.utils.models import OptionTick, OptionType, RiskProfile


# ── Fixtures ──────────────────────────────────────────────────────────────────

def make_tick(
    symbol: str = "SPY",
    option_type: OptionType = OptionType.PUT,
    strike: float = 430.0,
    dte_days: int = 30,
    bid: float = 0.40,
    ask: float = 0.50,
    volume: int = 500,
    open_interest: int = 2000,
    delta: float | None = -0.10,
    implied_vol: float | None = 0.20,
    underlying_price: float = 480.0,
) -> OptionTick:
    expiry = date.today() + timedelta(days=dte_days)
    return OptionTick(
        symbol=symbol,
        option_type=option_type,
        strike=strike,
        expiry=expiry,
        contract_symbol=f"{symbol}_TEST_{strike}_{option_type.value}",
        bid=bid,
        ask=ask,
        volume=volume,
        open_interest=open_interest,
        delta=delta,
        implied_vol=implied_vol,
        underlying_price=underlying_price,
    )


# ── Black-Scholes tests ───────────────────────────────────────────────────────

class TestBlackScholes:

    def test_call_put_parity(self):
        """Call - Put = S - K*exp(-rT) (put-call parity)."""
        S, K, T, r, sigma = 100.0, 100.0, 0.25, 0.05, 0.20
        call = bs_price(S, K, T, r, sigma, OptionType.CALL)
        put  = bs_price(S, K, T, r, sigma, OptionType.PUT)
        import math
        expected_diff = S - K * math.exp(-r * T)
        assert abs((call - put) - expected_diff) < 1e-6

    def test_atm_call_delta_near_half(self):
        """ATM call delta should be close to 0.5."""
        delta = bs_delta(100.0, 100.0, 0.5, 0.05, 0.20, OptionType.CALL)
        assert 0.45 < delta < 0.60, f"ATM call delta {delta:.4f} not near 0.5"

    def test_put_delta_negative(self):
        """Put delta must always be negative."""
        delta = bs_delta(100.0, 90.0, 0.25, 0.05, 0.20, OptionType.PUT)
        assert delta < 0, f"Put delta should be negative, got {delta}"

    def test_gamma_positive(self):
        """Gamma is always positive for both calls and puts."""
        gamma = bs_gamma(100.0, 100.0, 0.25, 0.05, 0.20)
        assert gamma > 0

    def test_theta_negative(self):
        """Theta (time decay) should be negative for long options."""
        theta = bs_theta(100.0, 100.0, 0.25, 0.05, 0.20, OptionType.PUT)
        assert theta < 0, f"Theta should be negative, got {theta}"

    def test_vega_positive(self):
        """Vega should be positive (higher IV = more expensive)."""
        vega = bs_vega(100.0, 100.0, 0.25, 0.05, 0.20)
        assert vega > 0

    def test_deep_itm_call_delta_near_one(self):
        """Deep in-the-money call should have delta near 1."""
        delta = bs_delta(200.0, 100.0, 0.5, 0.05, 0.20, OptionType.CALL)
        assert delta > 0.95, f"Deep ITM call delta {delta:.4f} not near 1.0"

    def test_deep_otm_put_delta_near_zero(self):
        """Deep OTM put should have |delta| near 0."""
        delta = bs_delta(200.0, 50.0, 0.25, 0.05, 0.20, OptionType.PUT)
        assert abs(delta) < 0.05, f"Deep OTM put |delta| {abs(delta):.4f} not near 0"


# ── IV Solver tests ───────────────────────────────────────────────────────────

class TestIVSolver:

    def test_round_trip(self):
        """BS price → IV solver → BS price should round-trip within tolerance."""
        S, K, T, r, sigma_true = 100.0, 100.0, 0.25, 0.05, 0.25
        market_price = bs_price(S, K, T, r, sigma_true, OptionType.PUT)
        solved_iv    = solve_iv(market_price, S, K, T, r, OptionType.PUT)
        assert solved_iv is not None, "IV solver returned None"
        assert abs(solved_iv - sigma_true) < 1e-4, (
            f"IV round-trip error: expected {sigma_true}, got {solved_iv}"
        )

    def test_zero_price_returns_none(self):
        assert solve_iv(0.0, 100.0, 100.0, 0.25, 0.05, OptionType.PUT) is None

    def test_expired_returns_none(self):
        assert solve_iv(1.0, 100.0, 100.0, 0.0, 0.05, OptionType.PUT) is None

    def test_below_intrinsic_returns_none(self):
        """Price below intrinsic value is invalid."""
        # ITM put with S=80, K=100 → intrinsic = 20; market price of 5 is invalid
        result = solve_iv(5.0, 80.0, 100.0, 0.25, 0.05, OptionType.PUT)
        assert result is None


# ── Greek enrichment tests ────────────────────────────────────────────────────

class TestEnrichTickGreeks:

    def test_enrichment_fills_missing_greeks(self):
        """A tick with no Greeks should have them after enrichment."""
        tick = make_tick(delta=None, implied_vol=None)
        enriched = enrich_tick_greeks(tick)
        assert enriched.delta        is not None
        assert enriched.implied_vol  is not None
        assert enriched.gamma        is not None
        assert enriched.theta        is not None
        assert enriched.vega         is not None

    def test_enrichment_preserves_existing_greeks(self):
        """If Greeks are already present, they should not be overwritten."""
        tick     = make_tick(delta=-0.123, implied_vol=0.30)
        enriched = enrich_tick_greeks(tick)
        assert enriched.delta       == -0.123
        assert enriched.implied_vol ==  0.30

    def test_enrichment_without_underlying_returns_unchanged(self):
        """Without underlying price, enrichment cannot compute Greeks."""
        tick = OptionTick(
            symbol="SPY", option_type=OptionType.PUT, strike=430.0,
            expiry=date.today() + timedelta(days=30),
            contract_symbol="SPY_TEST",
            bid=0.40, ask=0.50,
            underlying_price=None,  # missing
        )
        enriched = enrich_tick_greeks(tick)
        assert enriched.delta is None


# ── MathFilterEngine tests ────────────────────────────────────────────────────

class TestMathFilterEngine:

    def test_conservative_passes_valid_put(self):
        """A well-formed conservative put should pass all filters."""
        engine = MathFilterEngine(RiskProfile.CONSERVATIVE)
        tick   = make_tick(
            option_type=OptionType.PUT,
            strike=430.0,
            dte_days=30,
            bid=0.35, ask=0.45,
            volume=200,
            open_interest=1000,
            delta=-0.10,
            implied_vol=0.22,
            underlying_price=480.0,
        )
        results = engine.filter([tick])
        assert len(results) == 1, "Expected 1 passing candidate"

    def test_conservative_rejects_call(self):
        """Conservative profile only allows puts."""
        engine = MathFilterEngine(RiskProfile.CONSERVATIVE)
        tick   = make_tick(option_type=OptionType.CALL, delta=0.10)
        results = engine.filter([tick])
        assert len(results) == 0, "Calls should be rejected by conservative profile"

    def test_rejects_low_open_interest(self):
        """Contracts with insufficient OI should be rejected."""
        engine = MathFilterEngine(RiskProfile.CONSERVATIVE)
        tick   = make_tick(open_interest=5)   # well below 500 minimum
        results = engine.filter([tick])
        assert len(results) == 0

    def test_rejects_expired(self):
        """Expired options should never pass."""
        engine = MathFilterEngine(RiskProfile.CONSERVATIVE)
        tick   = make_tick(dte_days=0)
        results = engine.filter([tick])
        assert len(results) == 0

    def test_returns_max_five(self):
        """Filter should return at most 5 candidates."""
        engine = MathFilterEngine(RiskProfile.CONSERVATIVE)
        ticks = [
            make_tick(
                strike=400.0 + i * 5,
                open_interest=1000 + i * 100,
                volume=200 + i * 50,
                delta=-0.10,
                implied_vol=0.22,
                bid=0.35, ask=0.45,
            )
            for i in range(20)  # 20 valid ticks
        ]
        results = engine.filter(ticks)
        assert len(results) <= 5

    def test_aggressive_profile_wider_delta(self):
        """Aggressive profile should pass higher-delta contracts."""
        engine = MathFilterEngine(RiskProfile.AGGRESSIVE)
        tick   = make_tick(
            option_type=OptionType.PUT,
            strike=470.0,
            dte_days=14,
            bid=1.80, ask=2.00,
            volume=100,
            open_interest=500,
            delta=-0.40,
            implied_vol=0.30,
            underlying_price=480.0,
        )
        results = engine.filter([tick])
        assert len(results) == 1, "Aggressive profile should pass 0.40 delta contracts"
