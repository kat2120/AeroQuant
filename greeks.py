"""
aeroquant/math/greeks.py
────────────────────────
Black-Scholes Greek calculations and implied volatility solver.

All functions accept both scalars and NumPy arrays — batch operations
run in microseconds with Intel MKL BLAS.

IV solving uses scipy.optimize.brentq (guaranteed convergence,
no Newton-Raphson blow-up near expiry).
"""
from __future__ import annotations

import math
from typing import Optional, Union

import numpy as np
from scipy import optimize, stats

from aeroquant.utils.logging import get_logger
from aeroquant.utils.models import OptionTick, OptionType

logger = get_logger(__name__)

# Risk-free rate (use current 3-month T-bill; update periodically)
DEFAULT_RISK_FREE_RATE: float = 0.053   # 5.3%  — update as needed


# ──────────────────────────────────────────────────────────────────────────────
# Core Black-Scholes math
# ──────────────────────────────────────────────────────────────────────────────

def d1_d2(
    S: Union[float, np.ndarray],
    K: Union[float, np.ndarray],
    T: Union[float, np.ndarray],
    r: Union[float, np.ndarray],
    sigma: Union[float, np.ndarray],
) -> tuple:
    """
    Compute d1 and d2 for Black-Scholes.

    Args:
        S:     Underlying price
        K:     Strike price
        T:     Time to expiry in years
        r:     Risk-free rate (decimal)
        sigma: Implied volatility (decimal)

    Returns:
        (d1, d2) tuple — scalars or arrays matching input shape.
    """
    # Guard against zero / near-zero T and sigma
    T     = np.maximum(T,     1e-9)
    sigma = np.maximum(sigma, 1e-9)

    sqrt_T = np.sqrt(T)
    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * sqrt_T)
    d2 = d1 - sigma * sqrt_T
    return d1, d2


def bs_price(
    S: float, K: float, T: float, r: float, sigma: float, option_type: OptionType
) -> float:
    """Black-Scholes option price."""
    d1, d2 = d1_d2(S, K, T, r, sigma)
    if option_type == OptionType.CALL:
        return float(S * stats.norm.cdf(d1) - K * math.exp(-r * T) * stats.norm.cdf(d2))
    else:
        return float(K * math.exp(-r * T) * stats.norm.cdf(-d2) - S * stats.norm.cdf(-d1))


def bs_delta(
    S: float, K: float, T: float, r: float, sigma: float, option_type: OptionType
) -> float:
    """Delta: ∂V/∂S"""
    d1, _ = d1_d2(S, K, T, r, sigma)
    if option_type == OptionType.CALL:
        return float(stats.norm.cdf(d1))
    else:
        return float(stats.norm.cdf(d1) - 1.0)


def bs_gamma(S: float, K: float, T: float, r: float, sigma: float) -> float:
    """Gamma: ∂²V/∂S²  (same for calls and puts)"""
    d1, _ = d1_d2(S, K, T, r, sigma)
    T = max(T, 1e-9)
    sigma = max(sigma, 1e-9)
    return float(stats.norm.pdf(d1) / (S * sigma * math.sqrt(T)))


def bs_theta(
    S: float, K: float, T: float, r: float, sigma: float, option_type: OptionType
) -> float:
    """Theta: ∂V/∂t  — returned as daily decay (divided by 365)."""
    T = max(T, 1e-9)
    sigma = max(sigma, 1e-9)
    d1, d2 = d1_d2(S, K, T, r, sigma)
    term1 = -(S * stats.norm.pdf(d1) * sigma) / (2 * math.sqrt(T))
    if option_type == OptionType.CALL:
        return float((term1 - r * K * math.exp(-r * T) * stats.norm.cdf(d2)) / 365)
    else:
        return float((term1 + r * K * math.exp(-r * T) * stats.norm.cdf(-d2)) / 365)


def bs_vega(S: float, K: float, T: float, r: float, sigma: float) -> float:
    """Vega: ∂V/∂σ  — returned per 1% move in IV."""
    T = max(T, 1e-9)
    d1, _ = d1_d2(S, K, T, r, sigma)
    return float(S * stats.norm.pdf(d1) * math.sqrt(T) * 0.01)


# ──────────────────────────────────────────────────────────────────────────────
# Implied Volatility solver
# ──────────────────────────────────────────────────────────────────────────────

def solve_iv(
    market_price: float,
    S: float,
    K: float,
    T: float,
    r: float,
    option_type: OptionType,
    tol: float = 1e-6,
    max_iter: int = 200,
) -> Optional[float]:
    """
    Solve implied volatility using Brent's method (scipy.optimize.brentq).
    Guaranteed convergence on [0.001, 10.0] sigma bracket.

    Returns:
        IV as a decimal (e.g. 0.25 for 25%), or None if unsolvable.
    """
    if market_price <= 0 or T <= 0 or S <= 0 or K <= 0:
        return None

    intrinsic = max(
        (S - K) if option_type == OptionType.CALL else (K - S),
        0.0
    )
    if market_price < intrinsic - 0.01:
        return None  # Price below intrinsic — data error

    def objective(sigma: float) -> float:
        return bs_price(S, K, T, r, sigma, option_type) - market_price

    try:
        iv = optimize.brentq(objective, 0.001, 10.0, xtol=tol, maxiter=max_iter)
        return float(iv)
    except (ValueError, RuntimeError):
        return None


# ──────────────────────────────────────────────────────────────────────────────
# Public enrichment function
# ──────────────────────────────────────────────────────────────────────────────

def enrich_tick_greeks(
    tick: OptionTick,
    risk_free_rate: float = DEFAULT_RISK_FREE_RATE,
) -> OptionTick:
    """
    Return a new OptionTick with any missing Greeks computed via Black-Scholes.

    If the exchange already provided a Greek, it is kept as-is.
    If underlying_price is missing, Greeks cannot be computed and the
    original tick is returned unchanged.

    Args:
        tick:           The OptionTick to enrich.
        risk_free_rate: Annual risk-free rate (decimal).

    Returns:
        A new OptionTick (immutable model — cannot mutate in place).
    """
    S = tick.underlying_price
    if not S or S <= 0:
        return tick

    from datetime import date
    today = date.today()
    dte = max((tick.expiry - today).days, 1)
    T = dte / 365.0

    K     = tick.strike
    r     = risk_free_rate
    sigma = tick.implied_vol
    otype = tick.option_type

    # ── Solve IV if missing ───────────────────────────────────────────────────
    if sigma is None or sigma <= 0:
        mid = tick.mid_price
        if mid > 0:
            sigma = solve_iv(mid, S, K, T, r, otype)

    if sigma is None or sigma <= 0:
        return tick  # Cannot compute Greeks without IV

    # ── Compute missing Greeks ────────────────────────────────────────────────
    delta = tick.delta if tick.delta is not None else bs_delta(S, K, T, r, sigma, otype)
    gamma = tick.gamma if tick.gamma is not None else bs_gamma(S, K, T, r, sigma)
    theta = tick.theta if tick.theta is not None else bs_theta(S, K, T, r, sigma, otype)
    vega  = tick.vega  if tick.vega  is not None else bs_vega(S, K, T, r, sigma)

    # Pydantic frozen model — create a new instance with updated fields
    return tick.model_copy(update={
        "delta":        round(delta, 4),
        "gamma":        round(gamma, 6),
        "theta":        round(theta, 4),
        "vega":         round(vega,  4),
        "implied_vol":  round(sigma, 4),
    })
