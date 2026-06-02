"""
optionscreener/math/technicals.py

Computes lightweight technical indicators for the underlying asset.
Output feeds the AI prompt builder — it provides market context
so the LLM can reason about support/resistance proximity and trend.

Designed to work on a small rolling OHLCV DataFrame (e.g., 60 days of
daily bars).  For intraday VWAP, it also accepts an intraday ticks list.

All computation uses Pandas + NumPy (MKL-backed on Intel hardware).
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from optionscreener.utils.logging import get_logger
from optionscreener.utils.models import UnderlyingContext

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Support / Resistance via local swing-high / swing-low
# ---------------------------------------------------------------------------

def find_support_resistance(
    closes:        pd.Series,
    highs:         pd.Series,
    lows:          pd.Series,
    current_price: float,
    lookback:      int = 20,
    n_levels:      int = 3,
) -> tuple[Optional[float], Optional[float]]:
    """
    Identify the nearest support and resistance levels using a simple
    rolling pivot-point approach on recent daily OHLC data.

    Returns (nearest_support, nearest_resistance) relative to current_price.
    Both may be None if insufficient data.
    """
    if len(closes) < lookback:
        return None, None

    recent_highs = highs.tail(lookback)
    recent_lows  = lows.tail(lookback)

    # Cluster local swing highs as resistance, swing lows as support
    # Simple approach: sorted quantile levels of rolling max/min
    resistance_levels = np.sort(recent_highs.nlargest(n_levels).values)[::-1]
    support_levels    = np.sort(recent_lows.nsmallest(n_levels).values)

    # Filter: resistance must be above current_price, support below
    resistances_above = resistance_levels[resistance_levels > current_price]
    supports_below    = support_levels[support_levels < current_price]

    nearest_resistance = float(resistances_above[0]) if len(resistances_above) else None
    nearest_support    = float(supports_below[-1])   if len(supports_below)   else None

    return nearest_support, nearest_resistance


# ---------------------------------------------------------------------------
# RSI
# ---------------------------------------------------------------------------

def rsi(closes: pd.Series, period: int = 14) -> Optional[float]:
    """
    Compute RSI(14) using Wilder's smoothed moving average.
    Returns the most recent value, or None if insufficient data.
    """
    if len(closes) < period + 1:
        return None

    delta  = closes.diff().dropna()
    gains  = delta.where(delta > 0, 0.0)
    losses = (-delta).where(delta < 0, 0.0)

    avg_gain = gains.ewm(alpha=1 / period, adjust=False).mean()
    avg_loss = losses.ewm(alpha=1 / period, adjust=False).mean()

    last_loss = avg_loss.iloc[-1]
    if last_loss == 0:
        return 100.0

    rs = avg_gain.iloc[-1] / last_loss
    return float(round(100 - (100 / (1 + rs)), 2))


# ---------------------------------------------------------------------------
# VWAP (intraday, reset each session)
# ---------------------------------------------------------------------------

def vwap(
    highs:   pd.Series,
    lows:    pd.Series,
    closes:  pd.Series,
    volumes: pd.Series,
) -> Optional[float]:
    """
    Compute VWAP using (H+L+C)/3 * Volume.
    For daily context this gives approximate session VWAP.
    """
    if volumes.sum() == 0:
        return None
    typical_price = (highs + lows + closes) / 3
    return float(round((typical_price * volumes).sum() / volumes.sum(), 4))


# ---------------------------------------------------------------------------
# SMA
# ---------------------------------------------------------------------------

def sma(closes: pd.Series, period: int) -> Optional[float]:
    if len(closes) < period:
        return None
    return float(round(closes.tail(period).mean(), 4))


# ---------------------------------------------------------------------------
# Main entry point: build UnderlyingContext from OHLCV DataFrame
# ---------------------------------------------------------------------------

def build_underlying_context(
    symbol:        str,
    ohlcv:         pd.DataFrame,
    current_price: float,
) -> UnderlyingContext:
    """
    Build a full UnderlyingContext from a daily OHLCV DataFrame.

    Expected columns: open, high, low, close, volume
    Index: DatetimeIndex, ascending chronological order.

    Parameters
    ----------
    symbol:        Ticker symbol, e.g. "SPY".
    ohlcv:         DataFrame with columns [open, high, low, close, volume].
    current_price: Live current price (may differ from last close).

    Returns
    -------
    Populated UnderlyingContext model.
    """
    closes  = ohlcv["close"].astype(float)
    highs   = ohlcv["high"].astype(float)
    lows    = ohlcv["low"].astype(float)
    volumes = ohlcv["volume"].astype(float)

    # 1-day price change
    price_change_1d: Optional[float] = None
    if len(closes) >= 2:
        prev = closes.iloc[-2]
        price_change_1d = round((current_price - prev) / prev * 100, 3) if prev else None

    # Support / resistance
    support, resistance = find_support_resistance(
        closes, highs, lows, current_price
    )

    # RSI
    rsi_val = rsi(closes)

    # Volume ratio vs 20-day average
    vol_ratio: Optional[float] = None
    if len(volumes) >= 21:
        avg_vol   = volumes.iloc[-21:-1].mean()
        today_vol = volumes.iloc[-1]
        vol_ratio = round(today_vol / avg_vol, 2) if avg_vol else None

    # VWAP (last session only — last row)
    vwap_val: Optional[float] = None
    if len(closes) >= 1:
        last = ohlcv.tail(1)
        vwap_val = vwap(last["high"], last["low"], last["close"], last["volume"])

    # SMAs
    sma20 = sma(closes, 20)
    sma50 = sma(closes, 50)

    # Trend bias: price above both SMAs = bullish; below both = bearish
    trend_bias: Optional[str] = None
    if sma20 and sma50:
        if current_price > sma20 and current_price > sma50 and sma20 > sma50:
            trend_bias = "bullish"
        elif current_price < sma20 and current_price < sma50 and sma20 < sma50:
            trend_bias = "bearish"
        else:
            trend_bias = "neutral"

    # % above support
    pct_above_support: Optional[float] = None
    if support:
        pct_above_support = round((current_price - support) / support * 100, 2)

    ctx = UnderlyingContext(
        symbol              = symbol,
        price               = current_price,
        price_change_pct_1d = price_change_1d,
        rsi_14              = rsi_val,
        volume_ratio        = vol_ratio,
        nearest_support     = support,
        nearest_resistance  = resistance,
        pct_above_support   = pct_above_support,
        vwap                = vwap_val,
        above_vwap          = (current_price > vwap_val) if vwap_val else None,
        sma_20              = sma20,
        sma_50              = sma50,
        trend_bias          = trend_bias,
    )

    logger.debug(
        "technicals.built_context",
        symbol     = symbol,
        trend_bias = trend_bias,
        rsi        = rsi_val,
        support    = support,
        resistance = resistance,
    )
    return ctx
