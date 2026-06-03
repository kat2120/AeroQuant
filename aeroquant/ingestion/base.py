"""
aeroquant/ingestion/base.py
───────────────────────────
Abstract base class for all data provider adapters.

Any new provider (Alpaca, Deribit, etc.) must subclass BaseDataClient
and implement the four abstract methods. All queue management,
thread-safety, and lifecycle logic is handled here.
"""
from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from collections import deque
from datetime import datetime
from typing import Deque, List, Optional

from aeroquant.utils.logging import get_logger
from aeroquant.utils.models import OptionTick

logger = get_logger(__name__)


class BaseDataClient(ABC):
    """
    Thread-safe, bounded circular buffer data client.

    The queue uses a deque with maxlen — when full, the OLDEST tick is
    automatically dropped (not the newest). A 30-second-old quote is
    worthless to a live screener; a fresh one is not.

    Args:
        symbols:    List of underlying ticker symbols to subscribe to.
        queue_size: Max number of ticks to buffer. Oldest dropped when full.
    """

    def __init__(self, symbols: List[str], queue_size: int = 2048) -> None:
        self.symbols = [s.upper() for s in symbols]
        self._queue: Deque[OptionTick] = deque(maxlen=queue_size)
        self._lock = asyncio.Lock()
        self._running = False
        self._last_tick_at: Optional[datetime] = None

    # ── Abstract interface (implement these in each provider) ─────────────────

    @abstractmethod
    async def fetch_once(self) -> List[OptionTick]:
        """
        Fetch a fresh batch of option ticks from the provider.
        Called periodically by the run loop.
        Returns a list (may be empty on error; should not raise).
        """
        ...

    # ── Public API ────────────────────────────────────────────────────────────

    async def run(self, poll_interval: float = 60.0) -> None:
        """
        Main polling loop. Calls fetch_once() every poll_interval seconds.
        Runs until stop() is called.

        Args:
            poll_interval: Seconds between fetches. 60s is safe for Yahoo Finance.
        """
        self._running = True
        logger.info(
            "data_client.start",
            provider=self.__class__.__name__,
            symbols=self.symbols,
            poll_interval=poll_interval,
        )

        while self._running:
            try:
                ticks = await self.fetch_once()
                if ticks:
                    async with self._lock:
                        self._queue.extend(ticks)
                    self._last_tick_at = datetime.utcnow()
                    logger.info(
                        "data_client.fetched",
                        count=len(ticks),
                        queue_depth=len(self._queue),
                    )
            except Exception as exc:  # pylint: disable=broad-except
                logger.warning("data_client.fetch_error", error=str(exc))

            await asyncio.sleep(poll_interval)

    async def stop(self) -> None:
        """Signal the run loop to exit."""
        self._running = False
        logger.info("data_client.stop", provider=self.__class__.__name__)

    async def drain(self) -> List[OptionTick]:
        """
        Atomically drain all buffered ticks and return them as a list.
        The queue is empty after this call.
        """
        async with self._lock:
            ticks = list(self._queue)
            self._queue.clear()
        return ticks

    @property
    def queue_depth(self) -> int:
        return len(self._queue)

    @property
    def is_healthy(self) -> bool:
        """True if we've received data in the last 5 minutes."""
        if self._last_tick_at is None:
            return False
        age = (datetime.utcnow() - self._last_tick_at).total_seconds()
        return age < 300
