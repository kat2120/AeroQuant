"""
aeroquant/math/technicals.py
─────────────────────────────
Compute technical indicators for underlying assets using yfinance OHLCV data.

Indicators computed:
  - SMA 20/50
  - RSI 14
  - ATR 14  (average true range — volatility context for strike placement)
  - MACD signal (12/26/9)
  - Support / resistance levels (recent swing highs and lows)
  - Volume analysis

All of these feed the LLM prompt so it can make informed strike decisions.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import yfinance as yf
import pandas as pd

from aeroquant.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class UnderlyingContext:
    """Full technical snapshot of an underlying asset."""
    symbol:          str
    current_price:   float

    # Moving averages
    sma_20:          Optional[float]
    sma_50:          Optional[float]
    pct_from_sma20:  Optional[float]   # % distance from 20-day SMA
    trend:           str               # "above_sma20" | "below_sma20" | "at_sma20"

    # Momentum
    rsi_14:          Optional[float]
    macd_signal:     str               # "bullish_cross" | "bearish_cross" | "neutral"
    macd_histogram:  Optional[float]   # positive = bullish momentum

    # Volatility
    atr_14:          Optional[float]   # average true range (absolute $)
    atr_pct:         Optional[float]   # ATR as % of price — useful for strike distance

    # Volume
    avg_volume_20d:  Optional[float]
    volume_vs_avg:   str               # "high" | "normal" | "low"

    # Support / resistance (nearest levels)
    nearest_support:    Optional[float]   # nearest swing low below current price
    nearest_resistance: Optional[float]   # nearest swing high above current price
    pct_to_support:     Optional[float]   # % drop to support
    pct_to_resistance:  Optional[float]   # % rise to resistance


def fetch_underlying_context(symbol: str, period: str = "6mo") -> Optional[UnderlyingContext]:
    """
    Fetch OHLCV history and compute full technical snapshot.

    Args:
        symbol: Ticker symbol, e.g. "SPY"
        period: yfinance period — 6mo gives enough data for 50-day SMA + MACD

    Returns:
        UnderlyingContext or None on fetch failure.
    """
    try:
        ticker = yf.Ticker(symbol)
        hist   = ticker.history(period=period)

        if hist.empty or len(hist) < 26:
            logger.warning("technicals.insufficient_data", symbol=symbol, rows=len(hist))
            return None

        closes  = hist["Close"]
        highs   = hist["High"]
        lows    = hist["Low"]
        volumes = hist["Volume"]

        current_price = float(closes.iloc[-1])

        # ── Moving averages ───────────────────────────────────────────────────
        sma_20 = float(closes.rolling(20).mean().iloc[-1]) if len(closes) >= 20 else None
        sma_50 = float(closes.rolling(50).mean().iloc[-1]) if len(closes) >= 50 else None

        pct_from_sma20 = round(((current_price - sma_20) / sma_20) * 100, 2) if sma_20 else None

        if pct_from_sma20 is not None:
            if pct_from_sma20 > 0.5:
                trend = "above_sma20"
            elif pct_from_sma20 < -0.5:
                trend = "below_sma20"
            else:
                trend = "at_sma20"
        else:
            trend = "unknown"

        # ── RSI ───────────────────────────────────────────────────────────────
        rsi_14 = _compute_rsi(closes, period=14)

        # ── ATR ───────────────────────────────────────────────────────────────
        atr_14  = _compute_atr(highs, lows, closes, period=14)
        atr_pct = round((atr_14 / current_price) * 100, 2) if atr_14 else None

        # ── MACD ──────────────────────────────────────────────────────────────
        macd_signal, macd_histogram = _compute_macd(closes)

        # ── Volume ────────────────────────────────────────────────────────────
        avg_volume_20d = float(volumes.rolling(20).mean().iloc[-1])
        last_volume    = float(volumes.iloc[-1])
        vol_ratio = last_volume / avg_volume_20d if avg_volume_20d > 0 else 1.0
        if vol_ratio > 1.5:
            volume_vs_avg = "high"
        elif vol_ratio < 0.7:
            volume_vs_avg = "low"
        else:
            volume_vs_avg = "normal"

        # ── Support / Resistance ──────────────────────────────────────────────
        nearest_support, nearest_resistance = _find_support_resistance(
            highs, lows, closes, current_price
        )
        pct_to_support = (
            round(((nearest_support - current_price) / current_price) * 100, 2)
            if nearest_support else None
        )
        pct_to_resistance = (
            round(((nearest_resistance - current_price) / current_price) * 100, 2)
            if nearest_resistance else None
        )

        return UnderlyingContext(
            symbol=symbol,
            current_price=current_price,
            sma_20=round(sma_20, 2) if sma_20 else None,
            sma_50=round(sma_50, 2) if sma_50 else None,
            pct_from_sma20=pct_from_sma20,
            trend=trend,
            rsi_14=round(rsi_14, 1) if rsi_14 else None,
            macd_signal=macd_signal,
            macd_histogram=round(macd_histogram, 4) if macd_histogram is not None else None,
            atr_14=round(atr_14, 2) if atr_14 else None,
            atr_pct=atr_pct,
            avg_volume_20d=round(avg_volume_20d, 0),
            volume_vs_avg=volume_vs_avg,
            nearest_support=round(nearest_support, 2) if nearest_support else None,
            nearest_resistance=round(nearest_resistance, 2) if nearest_resistance else None,
            pct_to_support=pct_to_support,
            pct_to_resistance=pct_to_resistance,
        )

    except Exception as exc:
        logger.warning("technicals.fetch_error", symbol=symbol, error=str(exc))
        return None


# ──────────────────────────────────────────────────────────────────────────────
# Indicator helpers
# ──────────────────────────────────────────────────────────────────────────────

def _compute_rsi(closes: pd.Series, period: int = 14) -> Optional[float]:
    """Wilder's RSI using exponential weighted mean."""
    try:
        delta    = closes.diff().dropna()
        gain     = delta.clip(lower=0)
        loss     = (-delta).clip(lower=0)
        avg_gain = gain.ewm(com=period - 1, min_periods=period).mean().iloc[-1]
        avg_loss = loss.ewm(com=period - 1, min_periods=period).mean().iloc[-1]
        if avg_loss == 0:
            return 100.0
        return float(100 - (100 / (1 + avg_gain / avg_loss)))
    except Exception:
        return None


def _compute_atr(
    highs: pd.Series,
    lows: pd.Series,
    closes: pd.Series,
    period: int = 14,
) -> Optional[float]:
    """Average True Range — measures daily price movement in dollar terms."""
    try:
        prev_close = closes.shift(1)
        tr = pd.concat([
            highs - lows,
            (highs - prev_close).abs(),
            (lows  - prev_close).abs(),
        ], axis=1).max(axis=1)
        return float(tr.ewm(span=period, min_periods=period).mean().iloc[-1])
    except Exception:
        return None


def _compute_macd(closes: pd.Series) -> tuple[str, Optional[float]]:
    """
    MACD (12/26/9). Returns (signal_label, histogram_value).
    signal_label: "bullish_cross" | "bearish_cross" | "neutral"
    """
    try:
        ema12     = closes.ewm(span=12, min_periods=12).mean()
        ema26     = closes.ewm(span=26, min_periods=26).mean()
        macd_line = ema12 - ema26
        signal    = macd_line.ewm(span=9, min_periods=9).mean()
        histogram = macd_line - signal

        curr_hist = float(histogram.iloc[-1])
        prev_hist = float(histogram.iloc[-2]) if len(histogram) > 1 else 0.0

        if prev_hist <= 0 and curr_hist > 0:
            label = "bullish_cross"
        elif prev_hist >= 0 and curr_hist < 0:
            label = "bearish_cross"
        else:
            label = "bullish_momentum" if curr_hist > 0 else "bearish_momentum"

        return label, curr_hist
    except Exception:
        return "neutral", None


def _find_support_resistance(
    highs: pd.Series,
    lows: pd.Series,
    closes: pd.Series,
    current_price: float,
    lookback: int = 40,
    tolerance: float = 0.005,
) -> tuple[Optional[float], Optional[float]]:
    """
    Find nearest support (swing low below price) and resistance (swing high above price).
    Uses local min/max over a rolling window to identify price clusters.
    """
    try:
        recent_highs = highs.iloc[-lookback:]
        recent_lows  = lows.iloc[-lookback:]

        # Swing highs: local max with 3-bar window
        swing_highs = []
        swing_lows  = []

        for i in range(2, len(recent_highs) - 2):
            h = float(recent_highs.iloc[i])
            if h == float(recent_highs.iloc[i-2:i+3].max()):
                swing_highs.append(h)

            l = float(recent_lows.iloc[i])
            if l == float(recent_lows.iloc[i-2:i+3].min()):
                swing_lows.append(l)

        # Nearest resistance above current price
        resistances = [h for h in swing_highs if h > current_price * (1 + tolerance)]
        nearest_resistance = min(resistances) if resistances else None

        # Nearest support below current price
        supports = [l for l in swing_lows if l < current_price * (1 - tolerance)]
        nearest_support = max(supports) if supports else None

        return nearest_support, nearest_resistance

    except Exception:
        return None, None


def build_underlying_context_map(symbols: list[str]) -> dict[str, Optional[UnderlyingContext]]:
    """Fetch context for multiple symbols and return as a dict."""
    return {symbol: fetch_underlying_context(symbol) for symbol in symbols}
