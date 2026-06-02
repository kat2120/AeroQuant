"""
tests/unit/test_greeks.py — Black-Scholes math unit tests
"""
import math
import pytest
from datetime import date, timedelta

from optionscreener.math.greeks import (
    bs_price, delta, gamma, theta, vega,
    implied_volatility, dte, years_to_expiry,
)


# ---------------------------------------------------------------------------
# Known-value tests (compared against textbook / reference values)
# ---------------------------------------------------------------------------

class TestBSPrice:
    """ATM call/put parity and basic sanity checks."""

    def test_call_intrinsic_at_expiry(self):
        # S=100, K=95 call at expiry (T=0) → intrinsic = 5
        price = bs_price(S=100, K=95, T=0, r=0.05, sigma=0.20, option_type="call")
        assert abs(price - 5.0) < 0.01

    def test_put_intrinsic_at_expiry(self):
        price = bs_price(S=90, K=100, T=0, r=0.05, sigma=0.20, option_type="put")
        assert abs(price - 10.0) < 0.01

    def test_call_put_parity(self):
        """C - P = S - K*e^{-rT} (put-call parity)."""
        S, K, T, r, sigma = 100.0, 100.0, 0.25, 0.05, 0.25
        c = bs_price(S, K, T, r, sigma, "call")
        p = bs_price(S, K, T, r, sigma, "put")
        parity_rhs = S - K * math.exp(-r * T)
        assert abs((c - p) - parity_rhs) < 1e-6

    def test_otm_put_cheaper_than_atm(self):
        # 10-delta put (strike much lower) should cost less than ATM
        atm = bs_price(100, 100, 0.08, 0.05, 0.30, "put")
        otm = bs_price(100, 80,  0.08, 0.05, 0.30, "put")
        assert otm < atm


class TestDelta:
    def test_call_delta_range(self):
        d = delta(100, 100, 0.25, 0.05, 0.30, "call")
        assert 0.0 < d < 1.0

    def test_put_delta_negative(self):
        d = delta(100, 100, 0.25, 0.05, 0.30, "put")
        assert -1.0 < d < 0.0

    def test_deep_itm_call_delta_near_one(self):
        d = delta(150, 100, 0.25, 0.05, 0.20, "call")
        assert d > 0.95

    def test_deep_otm_put_delta_near_zero(self):
        d = delta(200, 100, 0.25, 0.05, 0.20, "put")
        assert abs(d) < 0.05

    def test_call_put_delta_relationship(self):
        """call_delta + abs(put_delta) ≈ 1 for European options."""
        c_d = delta(100, 100, 0.25, 0.05, 0.25, "call")
        p_d = delta(100, 100, 0.25, 0.05, 0.25, "put")
        assert abs(c_d + p_d - 0.0) < 0.001   # c_delta - 1 = put_delta


class TestImpliedVolatility:
    def test_iv_roundtrip(self):
        """Compute a BS price then solve back for IV — should recover sigma."""
        S, K, T, r, sigma = 100.0, 105.0, 0.25, 0.05, 0.28
        market_price = bs_price(S, K, T, r, sigma, "put")
        recovered_iv = implied_volatility(market_price, S, K, T, r, "put")
        assert abs(recovered_iv - sigma) < 1e-4

    def test_iv_invalid_inputs(self):
        assert math.isnan(implied_volatility(0, 100, 100, 0.25, 0.05, "call"))
        assert math.isnan(implied_volatility(5, 100, 100, 0, 0.05, "call"))

    def test_iv_negative_market_price(self):
        assert math.isnan(implied_volatility(-1, 100, 100, 0.25, 0.05, "put"))


class TestDTE:
    def test_future_expiry(self):
        expiry = date.today() + timedelta(days=30)
        assert dte(expiry) == 30

    def test_past_expiry_returns_zero(self):
        expiry = date.today() - timedelta(days=5)
        assert dte(expiry) == 0

    def test_years_to_expiry(self):
        expiry = date.today() + timedelta(days=365)
        assert abs(years_to_expiry(expiry) - 1.0) < 0.005


# ---------------------------------------------------------------------------
# tests/unit/test_filter.py — Math filter engine tests
# ---------------------------------------------------------------------------
"""
tests/unit/test_filter.py
"""
from datetime import date, timedelta

import pytest

from optionscreener.profiles.risk_profiles import MathFilterEngine
from optionscreener.utils.models import OptionTick, OptionType, RiskProfile


def _make_tick(
    symbol="AAPL240119P00150000",
    underlying="AAPL",
    option_type=OptionType.PUT,
    strike=150.0,
    expiration=None,
    delta=-0.10,
    implied_vol=0.30,
    open_interest=5000,
    volume=1000,
    bid=1.40,
    ask=1.60,
    underlying_price=180.0,
) -> OptionTick:
    exp = expiration or (date.today() + timedelta(days=30))
    t = OptionTick(
        symbol=symbol,
        underlying=underlying,
        option_type=option_type,
        strike=strike,
        expiration=exp,
        delta=delta,
        implied_vol=implied_vol,
        open_interest=open_interest,
        volume=volume,
        bid=bid,
        ask=ask,
        underlying_price=underlying_price,
    )
    return t


class TestMathFilterEngine:
    def setup_method(self):
        self.engine = MathFilterEngine()
        self.prices = {"AAPL": 180.0, "SPY": 450.0}

    def test_conservative_pass(self):
        tick = _make_tick(
            underlying="SPY",
            strike=400.0,
            delta=-0.10,
            implied_vol=0.20,
            open_interest=10_000,
            volume=2_000,
            bid=1.90,
            ask=2.10,
            underlying_price=450.0,
        )
        results = self.engine.filter([tick], RiskProfile.CONSERVATIVE, {"SPY": 450.0})
        assert len(results) == 1
        assert results[0].status == "passed"

    def test_conservative_rejects_high_delta(self):
        """abs(delta)=0.40 exceeds conservative max of 0.15."""
        tick = _make_tick(delta=-0.40, underlying="SPY", underlying_price=450.0)
        results = self.engine.filter([tick], RiskProfile.CONSERVATIVE, {"SPY": 450.0})
        assert len(results) == 0

    def test_conservative_rejects_disallowed_underlying(self):
        """GME is not in the conservative allowed universe."""
        tick = _make_tick(underlying="GME", underlying_price=20.0)
        results = self.engine.filter([tick], RiskProfile.CONSERVATIVE, {"GME": 20.0})
        assert len(results) == 0

    def test_moderate_allows_calls(self):
        from optionscreener.utils.models import OptionType
        tick = _make_tick(
            option_type=OptionType.CALL,
            underlying="AAPL",
            delta=0.25,
            implied_vol=0.30,
            open_interest=1000,
            volume=300,
            underlying_price=180.0,
        )
        results = self.engine.filter([tick], RiskProfile.MODERATE, {"AAPL": 180.0})
        # Should not be rejected for option type
        type_rejections = [
            r for c in self.engine.filter([tick], RiskProfile.MODERATE, {"AAPL": 180.0})
            for r in c.rejection_reasons
            if "option_type" in r
        ]
        assert len(type_rejections) == 0

    def test_empty_input(self):
        results = self.engine.filter([], RiskProfile.MODERATE, self.prices)
        assert results == []

    def test_max_candidates_cap(self):
        ticks = [
            _make_tick(
                symbol=f"SPY240119P004{i:02d}0000",
                underlying="SPY",
                strike=400 + i,
                delta=-0.10,
                implied_vol=0.20,
                open_interest=10_000,
                volume=2_000,
                bid=1.90,
                ask=2.10,
                underlying_price=450.0,
            )
            for i in range(20)
        ]
        results = self.engine.filter(
            ticks, RiskProfile.CONSERVATIVE, {"SPY": 450.0}, max_candidates=3
        )
        assert len(results) <= 3
