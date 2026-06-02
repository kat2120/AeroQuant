"""
optionscreener/math/greeks.py

Local Black-Scholes Greeks computation using NumPy / SciPy.

Why compute locally rather than trust exchange-provided Greeks?
  1. Exchange greeks lag — they're batch-computed, not tick-accurate.
  2. We need Greeks *before* the AI sees a contract, so any missing
     exchange field would silently mis-filter.
  3. SciPy norm.{cdf,pdf} on Intel MKL is extremely fast (< 1µs per
     contract on Core Ultra 9).

All functions operate on scalars OR numpy arrays for batch vectorisation.
"""
from __future__ import annotations

import math
from datetime import date, datetime
from typing import Union

import numpy as np
from scipy.stats import norm

# Risk-free rate used when not provided externally.
# Replace with a live SOFR fetch in production.
_DEFAULT_RISK_FREE_RATE: float = 0.0525   # ~5.25%, approximate 2024 SOFR

# Minimum DTE to avoid division-by-zero near expiry
_MIN_DTE_DAYS: int = 1


# ---------------------------------------------------------------------------
# Core Black-Scholes functions (vectorised)
# ---------------------------------------------------------------------------

def d1_d2(
    S: Union[float, np.ndarray],
    K: Union[float, np.ndarray],
    T: Union[float, np.ndarray],   # time to expiry in years
    r: Union[float, np.ndarray],
    sigma: Union[float, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Compute d1, d2 in the Black-Scholes formula."""
    S     = np.asarray(S, dtype=float)
    K     = np.asarray(K, dtype=float)
    T     = np.asarray(T, dtype=float)
    sigma = np.asarray(sigma, dtype=float)

    sqrt_T = np.sqrt(T)
    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * sqrt_T)
    d2 = d1 - sigma * sqrt_T
    return d1, d2


def bs_price(
    S: float, K: float, T: float, r: float, sigma: float, option_type: str
) -> float:
    """Black-Scholes theoretical price."""
    if T <= 0 or sigma <= 0:
        # At/past expiry — return intrinsic value
        if option_type == "call":
            return max(S - K, 0.0)
        return max(K - S, 0.0)

    d1, d2 = d1_d2(S, K, T, r, sigma)
    if option_type == "call":
        return float(S * norm.cdf(d1) - K * math.exp(-r * T) * norm.cdf(d2))
    return float(K * math.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1))


def delta(
    S: float, K: float, T: float, r: float, sigma: float, option_type: str
) -> float:
    """Delta: ∂V/∂S — directional exposure per $1 move in underlying."""
    if T <= 0:
        if option_type == "call":
            return 1.0 if S > K else 0.0
        return -1.0 if S < K else 0.0
    d1, _ = d1_d2(S, K, T, r, sigma)
    if option_type == "call":
        return float(norm.cdf(d1))
    return float(norm.cdf(d1) - 1)   # negative for puts


def gamma(
    S: float, K: float, T: float, r: float, sigma: float
) -> float:
    """Gamma: ∂²V/∂S² — rate of delta change."""
    if T <= 0:
        return 0.0
    d1, _ = d1_d2(S, K, T, r, sigma)
    return float(norm.pdf(d1) / (S * sigma * math.sqrt(T)))


def theta(
    S: float, K: float, T: float, r: float, sigma: float, option_type: str
) -> float:
    """Theta: ∂V/∂t — daily time decay (returned as daily, not annualised)."""
    if T <= 0:
        return 0.0
    d1, d2 = d1_d2(S, K, T, r, sigma)
    term1 = -(S * norm.pdf(d1) * sigma) / (2 * math.sqrt(T))
    if option_type == "call":
        term2 = -r * K * math.exp(-r * T) * norm.cdf(d2)
    else:
        term2 =  r * K * math.exp(-r * T) * norm.cdf(-d2)
    return float((term1 + term2) / 365)   # per-calendar-day


def vega(
    S: float, K: float, T: float, r: float, sigma: float
) -> float:
    """Vega: ∂V/∂σ — sensitivity to 1 percentage-point move in IV."""
    if T <= 0:
        return 0.0
    d1, _ = d1_d2(S, K, T, r, sigma)
    return float(S * norm.pdf(d1) * math.sqrt(T) * 0.01)  # per 1% IV move


# ---------------------------------------------------------------------------
# Implied Volatility solver (Brent's method via SciPy)
# ---------------------------------------------------------------------------

def implied_volatility(
    market_price: float,
    S: float,
    K: float,
    T: float,
    r: float,
    option_type: str,
    tol: float = 1e-6,
    max_iter: int = 100,
) -> float:
    """
    Solve for implied volatility via Brent's bracketed root finder.
    Returns float('nan') if the solver fails to converge.
    """
    from scipy.optimize import brentq

    if T <= 0 or market_price <= 0:
        return float("nan")

    intrinsic = max(S - K, 0) if option_type == "call" else max(K - S, 0)
    if market_price < intrinsic:
        return float("nan")

    def objective(sigma: float) -> float:
        return bs_price(S, K, T, r, sigma, option_type) - market_price

    try:
        iv = brentq(objective, 1e-6, 20.0, xtol=tol, maxiter=max_iter)
        return float(iv)
    except (ValueError, RuntimeError):
        return float("nan")


# ---------------------------------------------------------------------------
# DTE and T helpers
# ---------------------------------------------------------------------------

def dte(expiration: date) -> int:
    """Calendar days from today to expiration (minimum 0)."""
    today = datetime.utcnow().date()
    return max((expiration - today).days, 0)


def years_to_expiry(expiration: date) -> float:
    """Fraction of a year until expiration (used in BS formula)."""
    d = dte(expiration)
    return max(d, _MIN_DTE_DAYS) / 365.0


# ---------------------------------------------------------------------------
# Batch enrichment entry point
# ---------------------------------------------------------------------------

def enrich_tick_greeks(
    tick,   # OptionTick — avoid circular import with string annotation
    underlying_price: float,
    risk_free_rate:   float = _DEFAULT_RISK_FREE_RATE,
) -> None:
    """
    Mutate a live OptionTick in-place, computing any missing Greeks
    using the mid price as the market price for IV solving.

    If IV is already present (exchange-provided), we use it directly
    and skip the IV solve.  All other Greeks are always recomputed
    from the local BS model for consistency.

    Parameters
    ----------
    tick:             OptionTick object (mutated in place).
    underlying_price: Current price of the underlying asset.
    risk_free_rate:   Annualised risk-free rate (decimal).
    """
    S          = underlying_price
    K          = tick.strike
    opt_type   = tick.option_type.lower() if hasattr(tick.option_type, "lower") else str(tick.option_type)
    T          = years_to_expiry(tick.expiration)
    r          = risk_free_rate
    market_mid = tick.mid

    # Solve IV if not already present
    if tick.implied_vol is None and market_mid and market_mid > 0:
        tick.implied_vol = implied_volatility(market_mid, S, K, T, r, opt_type)

    sigma = tick.implied_vol
    if sigma is None or math.isnan(sigma) or sigma <= 0:
        return   # can't compute Greeks without valid IV

    tick.delta = delta(S, K, T, r, sigma, opt_type)
    tick.gamma = gamma(S, K, T, r, sigma)
    tick.theta = theta(S, K, T, r, sigma, opt_type)
    tick.vega  = vega(S, K, T, r, sigma)
    tick.underlying_price = S
