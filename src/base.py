"""
optionscreener/ingestion/base.py

Abstract base class defining the contract every market data provider
must fulfil.  Concrete adapters (Polygon, Alpaca, …) inherit from this
and override the abstract methods only — the reconnection loop, queue
management, and tick normalisation pipeline live here, not in adapters.

Design notes
------------
- Uses asyncio natively; uvloop is installed as the event-loop policy
  in main.py for a ~2-4x throughput multiplier on Linux.
- The internal `_raw_queue` is a bounded asyncio.Queue.  Bounding it
  means back-pressure is explicit: if the math-filter consumer falls
  behind, we log a warning and drop the *oldest* item rather than
  accumulating unbounded memory.
- A threading.Event (`_stop_event`) allows a synchronous signal (e.g.
  SIGINT handler) to stop the async loop cleanly.
"""
from __future__ import annotations

import abc
import asyncio
import threading
from typing import AsyncIterator, Optional

from optionscreener.utils.logging import get_logger
from optionscreener.utils.models import OptionTick

logger = get_logger(__name__)

# Maximum ticks held in the internal queue before oldest are dropped.
_QUEUE_MAXSIZE = 2_048


class BaseDataClient(abc.ABC):
    """
    Abstract async market-data client.

    Subclasses must implement:
        _connect()          → open the underlying transport
        _disconnect()       → close it cleanly
        _authenticate()     → perform any API handshake
        _subscribe(symbols) → send subscription frames
        _receive_raw()      → async generator yielding raw provider messages
        _normalise(raw)     → parse raw message → list[OptionTick] | []

    The public interface for consumers is:
        async for tick in client.stream(symbols): ...
    """

    def __init__(
        self,
        api_key:         str,
        *,
        reconnect_delay: float = 2.0,   # initial back-off seconds
        max_reconnect_delay: float = 60.0,
        queue_maxsize:   int   = _QUEUE_MAXSIZE,
    ) -> None:
        self._api_key            = api_key
        self._reconnect_delay    = reconnect_delay
        self._max_reconnect_delay = max_reconnect_delay
        self._queue: asyncio.Queue[OptionTick] = asyncio.Queue(maxsize=queue_maxsize)
        self._stop_event         = threading.Event()
        self._subscribed_symbols: list[str] = []
        self._connected          = False

    # ------------------------------------------------------------------
    # Abstract interface — adapters override these
    # ------------------------------------------------------------------

    @abc.abstractmethod
    async def _connect(self) -> None:
        """Open the WebSocket (or other transport) connection."""
        ...

    @abc.abstractmethod
    async def _disconnect(self) -> None:
        """Tear down the connection gracefully."""
        ...

    @abc.abstractmethod
    async def _authenticate(self) -> None:
        """Send authentication frames and await confirmation."""
        ...

    @abc.abstractmethod
    async def _subscribe(self, symbols: list[str]) -> None:
        """Send subscription frames for the given option symbols / tickers."""
        ...

    @abc.abstractmethod
    async def _receive_raw(self) -> AsyncIterator[bytes | str]:
        """
        Async generator that yields raw provider messages (bytes or str).
        Should raise `ConnectionClosed` or a provider-specific exception
        when the connection drops — the base class reconnection loop
        catches it.
        """
        ...

    @abc.abstractmethod
    def _normalise(self, raw_message: bytes | str) -> list[OptionTick]:
        """
        Parse a raw provider message and return zero or more OptionTick
        objects.  Returns [] for heartbeats, status frames, etc.
        """
        ...

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def stream(self, symbols: list[str]) -> AsyncIterator[OptionTick]:
        """
        Public async generator.  Handles connection, auth, subscription,
        reconnection, and yields normalised OptionTick objects.

        Usage::

            async for tick in client.stream(["O:AAPL.*", "O:SPY.*"]):
                await process(tick)
        """
        self._subscribed_symbols = symbols
        asyncio.ensure_future(self._ingest_loop(symbols))

        while not self._stop_event.is_set():
            try:
                tick = await asyncio.wait_for(self._queue.get(), timeout=1.0)
                yield tick
                self._queue.task_done()
            except asyncio.TimeoutError:
                continue   # allows stop_event check on each iteration

    def stop(self) -> None:
        """Signal the streaming loop to shut down (thread-safe)."""
        self._stop_event.set()
        logger.info("data_client.stop_requested")

    @property
    def queue_depth(self) -> int:
        """Current number of ticks waiting in the internal queue."""
        return self._queue.qsize()

    # ------------------------------------------------------------------
    # Internal reconnection loop
    # ------------------------------------------------------------------

    async def _ingest_loop(self, symbols: list[str]) -> None:
        """
        Core I/O loop with exponential back-off reconnection.

        Runs as a background task so the consumer coroutine (`stream`)
        stays purely pull-based.
        """
        delay = self._reconnect_delay

        while not self._stop_event.is_set():
            try:
                logger.info("data_client.connecting", provider=self.__class__.__name__)
                await self._connect()
                await self._authenticate()
                await self._subscribe(symbols)
                self._connected = True
                delay = self._reconnect_delay   # reset back-off on clean connect
                logger.info("data_client.connected", symbols_count=len(symbols))

                async for raw in self._receive_raw():
                    if self._stop_event.is_set():
                        break
                    ticks = self._normalise(raw)
                    for tick in ticks:
                        await self._enqueue(tick)

            except Exception as exc:   # noqa: BLE001
                self._connected = False
                logger.warning(
                    "data_client.connection_lost",
                    error=str(exc),
                    reconnect_in_secs=delay,
                )
                await asyncio.sleep(delay)
                delay = min(delay * 2, self._max_reconnect_delay)

            finally:
                try:
                    await self._disconnect()
                except Exception:  # noqa: BLE001
                    pass

        logger.info("data_client.stopped")

    async def _enqueue(self, tick: OptionTick) -> None:
        """
        Non-blocking enqueue.  If the queue is full, drop the *oldest*
        item and log a warning — we prefer losing stale data over
        accumulating unbounded backlog on slow consumers.
        """
        if self._queue.full():
            try:
                dropped = self._queue.get_nowait()
                logger.warning(
                    "data_client.queue_overflow",
                    dropped_symbol=dropped.symbol,
                    queue_depth=self._queue.qsize(),
                )
                self._queue.task_done()
            except asyncio.QueueEmpty:
                pass
        await self._queue.put(tick)
