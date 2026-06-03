"""
aeroquant/math/technicals.py
─────────────────────────────
Compute simple technical indicators for underlying assets using
recent OHLCV data fetched from Yahoo Finance.

Used to build the AI prompt context — e.g. "SPY is near 20-day support".
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import yfinance as yf

from aeroquant.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class UnderlyingContext:
    """Technical snapshot of an underlying asset."""
    symbol:          str
    current_price:   float
    sma_20:          Optional[float]
    sma_50:          Optional[float]
    rsi_14:          Optional[float]
    avg_volume_20d:  Optional[float]
    pct_from_sma20:  Optional[float]   # % distance from 20-day SMA
    trend:           str               # "above_sma20", "below_sma20", "at_sma20"
    volume_vs_avg:   str               # "high", "normal", "low"


def fetch_underlying_context(symbol: str, period: str = "3mo") -> Optional[UnderlyingContext]:
    """
    Fetch OHLCV history and compute key technical indicators.

    Args:
        symbol: Ticker symbol, e.g. "SPY"
        period: yfinance period string, e.g. "3mo" for 3 months of daily bars.

    Returns:
        UnderlyingContext or None on fetch failure.
    """
    try:
        ticker = yf.Ticker(symbol)
        hist   = ticker.history(period=period)

        if hist.empty or len(hist) < 20:
            logger.warning("technicals.insufficient_data", symbol=symbol, rows=len(hist))
            return None

        closes  = hist["Close"]
        volumes = hist["Volume"]

        current_price = float(closes.iloc[-1])

        sma_20 = float(closes.rolling(20).mean().iloc[-1])
        sma_50 = float(closes.rolling(50).mean().iloc[-1]) if len(closes) >= 50 else None

        rsi_14 = _compute_rsi(closes, period=14)

        avg_volume_20d = float(volumes.rolling(20).mean().iloc[-1])
        last_volume    = float(volumes.iloc[-1])

        pct_from_sma20 = round(((current_price - sma_20) / sma_20) * 100, 2) if sma_20 else None

        # Trend classification
        if pct_from_sma20 is not None:
            if pct_from_sma20 > 0.5:
                trend = "above_sma20"
            elif pct_from_sma20 < -0.5:
                trend = "below_sma20"
            else:
                trend = "at_sma20"
        else:
            trend = "unknown"

        # Volume classification
        vol_ratio = last_volume / avg_volume_20d if avg_volume_20d and avg_volume_20d > 0 else 1.0
        if vol_ratio > 1.5:
            volume_vs_avg = "high"
        elif vol_ratio < 0.7:
            volume_vs_avg = "low"
        else:
            volume_vs_avg = "normal"

        return UnderlyingContext(
            symbol=symbol,
            current_price=current_price,
            sma_20=round(sma_20, 2),
            sma_50=round(sma_50, 2) if sma_50 else None,
            rsi_14=round(rsi_14, 1) if rsi_14 else None,
            avg_volume_20d=round(avg_volume_20d, 0),
            pct_from_sma20=pct_from_sma20,
            trend=trend,
            volume_vs_avg=volume_vs_avg,
        )

    except Exception as exc:  # pylint: disable=broad-except
        logger.warning("technicals.fetch_error", symbol=symbol, error=str(exc))
        return None


def _compute_rsi(closes, period: int = 14) -> Optional[float]:
    """Wilder's RSI using exponential weighted mean."""
    try:
        delta = closes.diff().dropna()
        gain  = delta.clip(lower=0)
        loss  = (-delta).clip(lower=0)

        avg_gain = gain.ewm(com=period - 1, min_periods=period).mean().iloc[-1]
        avg_loss = loss.ewm(com=period - 1, min_periods=period).mean().iloc[-1]

        if avg_loss == 0:
            return 100.0
        rs  = avg_gain / avg_loss
        return float(100 - (100 / (1 + rs)))
    except Exception:
        return None


def build_underlying_context_map(symbols: list[str]) -> dict[str, Optional[UnderlyingContext]]:
    """Fetch context for multiple symbols and return as a dict."""
    return {symbol: fetch_underlying_context(symbol) for symbol in symbols}
