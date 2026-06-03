"""
aeroquant/ingestion/yfinance_client.py
───────────────────────────────────────
Yahoo Finance data adapter using the yfinance library.

- No API key required.
- Fetches options chains via yfinance.Ticker.option_chain().
- Data is 15-minute delayed during market hours.
- Runs in asyncio via loop.run_in_executor() to avoid blocking the event loop.

Limitations vs a true WebSocket feed:
  - Polling only (not push), default 60s interval.
  - 15-minute delay (Yahoo's limitation).
  - Rate-limited if you poll too aggressively (60s is safe).

Usage:
    client = YFinanceClient(symbols=["SPY", "QQQ", "AAPL"])
    asyncio.run(client.run(poll_interval=60))
"""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime
from typing import List, Optional

import yfinance as yf

from aeroquant.ingestion.base import BaseDataClient
from aeroquant.utils.logging import get_logger
from aeroquant.utils.models import OptionTick, OptionType

logger = get_logger(__name__)

# Thread pool for blocking yfinance calls (keeps the asyncio loop responsive)
_executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="yf_fetch")


def _fetch_symbol_sync(symbol: str) -> List[OptionTick]:
    """
    Blocking function — runs in a thread pool.
    Fetches all available option expiries for one underlying symbol.
    """
    ticks: List[OptionTick] = []

    try:
        ticker = yf.Ticker(symbol)

        # Get current underlying price
        info = ticker.fast_info
        underlying_price: Optional[float] = getattr(info, "last_price", None)

        # Get available expiry dates
        expiries = ticker.options
        if not expiries:
            logger.warning("yfinance.no_expiries", symbol=symbol)
            return []

        for expiry_str in expiries:
            try:
                chain = ticker.option_chain(expiry_str)
                expiry_date = date.fromisoformat(expiry_str)

                for opt_type, df in (("call", chain.calls), ("put", chain.puts)):
                    for _, row in df.iterrows():
                        tick = _row_to_tick(
                            row=row,
                            symbol=symbol,
                            option_type=OptionType(opt_type),
                            expiry=expiry_date,
                            underlying_price=underlying_price,
                        )
                        if tick is not None:
                            ticks.append(tick)

            except Exception as exc:  # pylint: disable=broad-except
                logger.debug(
                    "yfinance.expiry_error",
                    symbol=symbol,
                    expiry=expiry_str,
                    error=str(exc),
                )

    except Exception as exc:  # pylint: disable=broad-except
        logger.warning("yfinance.symbol_error", symbol=symbol, error=str(exc))

    return ticks


def _row_to_tick(
    row,
    symbol: str,
    option_type: OptionType,
    expiry: date,
    underlying_price: Optional[float],
) -> Optional[OptionTick]:
    """
    Convert a single yfinance option row (pandas Series) into an OptionTick.
    Returns None if the row has invalid / missing data.
    """
    try:
        strike = float(row.get("strike", 0))
        if strike <= 0:
            return None

        # yfinance contract symbol format: SYMBOL + YYMMDD + C/P + 8-digit strike
        contract_symbol = str(row.get("contractSymbol", ""))

        bid        = float(row.get("bid",          0) or 0)
        ask        = float(row.get("ask",          0) or 0)
        last_price = float(row.get("lastPrice",    0) or 0)
        volume     = int(row.get("volume",         0) or 0)
        open_int   = int(row.get("openInterest",   0) or 0)

        # Greeks — yfinance provides these when available
        delta      = _safe_float(row.get("delta"))
        gamma      = _safe_float(row.get("gamma"))
        theta      = _safe_float(row.get("theta"))
        vega       = _safe_float(row.get("vega"))
        impl_vol   = _safe_float(row.get("impliedVolatility"))

        return OptionTick(
            symbol=symbol,
            option_type=option_type,
            strike=strike,
            expiry=expiry,
            contract_symbol=contract_symbol if contract_symbol else f"{symbol}_{expiry}_{option_type.value}_{strike}",
            bid=bid,
            ask=ask,
            last_price=last_price,
            volume=volume,
            open_interest=open_int,
            delta=delta,
            gamma=gamma,
            theta=theta,
            vega=vega,
            implied_vol=impl_vol,
            underlying_price=underlying_price,
            fetched_at=datetime.utcnow(),
        )

    except Exception as exc:  # pylint: disable=broad-except
        logger.debug("yfinance.row_parse_error", error=str(exc))
        return None


def _safe_float(val) -> Optional[float]:
    """Return float or None — never raises."""
    try:
        v = float(val)
        return v if v == v else None  # NaN check
    except (TypeError, ValueError):
        return None


# ──────────────────────────────────────────────────────────────────────────────
# Public client class
# ──────────────────────────────────────────────────────────────────────────────

class YFinanceClient(BaseDataClient):
    """
    Yahoo Finance polling adapter.

    Implements BaseDataClient.fetch_once() by running yfinance in a
    thread pool so the asyncio event loop is never blocked.

    Args:
        symbols:    Underlying tickers, e.g. ["SPY", "QQQ", "AAPL"]
        queue_size: Bounded buffer size (oldest dropped when full).
    """

    def __init__(self, symbols: List[str], queue_size: int = 2048) -> None:
        super().__init__(symbols=symbols, queue_size=queue_size)

    async def fetch_once(self) -> List[OptionTick]:
        """
        Fetch option chains for all symbols concurrently in the thread pool.
        Returns a flat list of OptionTick objects from all symbols.
        """
        loop = asyncio.get_event_loop()

        # Fire all symbol fetches concurrently
        futures = [
            loop.run_in_executor(_executor, _fetch_symbol_sync, symbol)
            for symbol in self.symbols
        ]

        results = await asyncio.gather(*futures, return_exceptions=True)

        ticks: List[OptionTick] = []
        for symbol, result in zip(self.symbols, results):
            if isinstance(result, Exception):
                logger.warning("yfinance.gather_error", symbol=symbol, error=str(result))
            elif isinstance(result, list):
                ticks.extend(result)

        logger.debug("yfinance.fetch_complete", total_ticks=len(ticks), symbols=self.symbols)
        return ticks
