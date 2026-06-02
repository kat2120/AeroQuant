"""
optionscreener/ingestion/polygon_client.py

Concrete Polygon.io WebSocket adapter.

Polygon options stream reference:
  wss://socket.polygon.io/options
  Channels:
    "T.*"   — options trades
    "Q.*"   — options quotes (NBBO)
    "AM.*"  — per-minute aggregate bars (provides IV, Greeks when available)

Authentication handshake:
  1. Server sends {"status":"connected"}
  2. Client sends {"action":"auth","params":"<API_KEY>"}
  3. Server sends {"status":"auth_success"} or {"status":"auth_failed"}
  4. Client sends {"action":"subscribe","params":"T.O:AAPL*,Q.O:AAPL*"}

Official docs: https://polygon.io/docs/options/ws_getting-started
"""
from __future__ import annotations

import json
from typing import AsyncIterator, Optional

import websockets
from websockets.exceptions import ConnectionClosed, WebSocketException

from optionscreener.ingestion.base import BaseDataClient
from optionscreener.utils.logging import get_logger
from optionscreener.utils.models import OptionTick, OptionType

logger = get_logger(__name__)

_DEFAULT_WS_URL = "wss://socket.polygon.io/options"


class PolygonOptionsClient(BaseDataClient):
    """
    Streams real-time options ticks from Polygon.io via WebSocket.

    Subscriptions use Polygon's channel prefix conventions:
        "T.O:{symbol}"  — trade channel for a specific contract
        "Q.O:{symbol}"  — quote channel
        "T.O:*"         — all options trades (high volume — use carefully)

    Parameters
    ----------
    api_key:        Your Polygon.io API key.
    ws_url:         Override default endpoint (useful for replay/staging).
    channel_prefix: "T" (trades), "Q" (quotes), or both comma-joined.
                    Defaults to quotes ("Q") for real-time NBBO pricing.
    """

    def __init__(
        self,
        api_key: str,
        ws_url:  str = _DEFAULT_WS_URL,
        channel_prefix: str = "Q",
        **kwargs,
    ) -> None:
        super().__init__(api_key, **kwargs)
        self._ws_url        = ws_url
        self._channel_prefix = channel_prefix
        self._ws: Optional[websockets.WebSocketClientProtocol] = None

    # ------------------------------------------------------------------
    # BaseDataClient interface implementation
    # ------------------------------------------------------------------

    async def _connect(self) -> None:
        self._ws = await websockets.connect(
            self._ws_url,
            ping_interval=20,       # keep-alive every 20 s
            ping_timeout=10,
            close_timeout=5,
            max_size=2 ** 23,       # 8 MB frame limit for large chain blasts
            compression=None,       # disable per-message deflate → lower CPU
        )
        # Consume the initial "connected" handshake frame
        raw = await self._ws.recv()
        msg = json.loads(raw)
        if isinstance(msg, list):
            msg = msg[0]
        if msg.get("status") != "connected":
            raise ConnectionError(f"Unexpected handshake frame: {msg}")
        logger.debug("polygon.connected_frame_received")

    async def _disconnect(self) -> None:
        if self._ws and not self._ws.closed:
            await self._ws.close()
            logger.debug("polygon.disconnected")

    async def _authenticate(self) -> None:
        assert self._ws is not None, "_authenticate called before _connect"
        await self._ws.send(json.dumps({"action": "auth", "params": self._api_key}))
        raw = await self._ws.recv()
        msgs = json.loads(raw)
        for msg in (msgs if isinstance(msgs, list) else [msgs]):
            status = msg.get("status", "")
            if status == "auth_success":
                logger.info("polygon.auth_success")
                return
            if status == "auth_failed":
                raise PermissionError(f"Polygon auth failed: {msg.get('message')}")
        raise ConnectionError(f"Unexpected auth response: {msgs}")

    async def _subscribe(self, symbols: list[str]) -> None:
        assert self._ws is not None
        # Build channel strings: "Q.O:AAPL240119P00150000,Q.O:SPY240119P00450000"
        channels = ",".join(
            f"{self._channel_prefix}.O:{sym}" if not sym.startswith("O:") else
            f"{self._channel_prefix}.{sym}"
            for sym in symbols
        )
        await self._ws.send(json.dumps({"action": "subscribe", "params": channels}))
        logger.info("polygon.subscribed", channels=channels[:120])  # truncate log

    async def _receive_raw(self) -> AsyncIterator[bytes | str]:
        assert self._ws is not None
        async for message in self._ws:
            yield message

    def _normalise(self, raw_message: bytes | str) -> list[OptionTick]:
        """
        Parse a Polygon message (always a JSON array of event objects).

        Quote event ("Q") schema (relevant fields):
          ev, sym, bx, bp, bs, ax, ap, as_, t, x, ...
          sym  : OCC symbol e.g. "O:AAPL240119P00150000"
          bp   : bid price
          ap   : ask price
          bs   : bid size
          as_  : ask size
          t    : timestamp (epoch ms)
          mid  : not provided; we compute it

        Trade event ("T") schema (relevant fields):
          ev, sym, p (price), s (size), t, c (conditions), ...
        """
        try:
            events = json.loads(raw_message)
        except json.JSONDecodeError:
            logger.warning("polygon.json_decode_error", raw=str(raw_message)[:120])
            return []

        if not isinstance(events, list):
            events = [events]

        ticks: list[OptionTick] = []
        for ev in events:
            try:
                ev_type = ev.get("ev", "")
                if ev_type not in ("Q", "T"):
                    continue   # status / subscribed / heartbeat frames

                raw_sym: str = ev.get("sym", "")
                # Polygon prefixes OCC symbol with "O:" — strip it
                occ_sym = raw_sym.lstrip("O:")

                parsed = _parse_occ_symbol(occ_sym)
                if parsed is None:
                    logger.debug("polygon.unparseable_symbol", sym=raw_sym)
                    continue

                underlying, expiry, opt_type, strike = parsed

                if ev_type == "Q":
                    tick = OptionTick(
                        symbol=occ_sym,
                        underlying=underlying,
                        option_type=opt_type,
                        strike=strike,
                        expiration=expiry,
                        bid=ev.get("bp"),
                        ask=ev.get("ap"),
                        volume=None,          # quotes don't carry daily volume
                        open_interest=None,   # not in quote stream; enriched later
                    )
                elif ev_type == "T":
                    tick = OptionTick(
                        symbol=occ_sym,
                        underlying=underlying,
                        option_type=opt_type,
                        strike=strike,
                        expiration=expiry,
                        last=ev.get("p"),
                        volume=ev.get("s"),
                    )
                else:
                    continue

                ticks.append(tick)

            except Exception as exc:  # noqa: BLE001
                logger.warning("polygon.normalise_error", error=str(exc), event=str(ev)[:200])

        return ticks


# ---------------------------------------------------------------------------
# OCC symbol parser
# ---------------------------------------------------------------------------

def _parse_occ_symbol(sym: str):
    """
    Parse an OCC option symbol into components.

    Format: {underlying}{YYMMDD}{C|P}{strike×1000 zero-padded to 8 digits}
    Example: AAPL240119P00150000
      underlying = AAPL
      expiry     = 2024-01-19
      type       = put
      strike     = 150.000

    Returns (underlying, date, OptionType, float_strike) or None on failure.
    """
    from datetime import date as _date
    import re

    # Greedy match: letters (underlying) + 6-digit date + C/P + 8-digit strike
    pattern = re.compile(r"^([A-Z]{1,6})(\d{6})([CP])(\d{8})$")
    m = pattern.match(sym.upper())
    if not m:
        return None

    underlying = m.group(1)
    date_str   = m.group(2)           # YYMMDD
    cp         = m.group(3)
    strike_raw = m.group(4)           # integer, strike × 1000

    try:
        expiry = _date(
            2000 + int(date_str[:2]),
            int(date_str[2:4]),
            int(date_str[4:6]),
        )
        strike = int(strike_raw) / 1000.0
        opt_type = OptionType.CALL if cp == "C" else OptionType.PUT
    except (ValueError, IndexError):
        return None

    return underlying, expiry, opt_type, strike
