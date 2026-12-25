"""Public Coinbase Advanced Trade market data: snapshots, updates, trades, sequence checks and reconnects.

No credentials, no account access, no orders. Receipt time is stamped locally because that is when a consumer
could first act on a message.
"""
from __future__ import annotations

import asyncio
import json
import random
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import websockets

URL = "wss://advanced-trade-ws.coinbase.com"


@dataclass
class Batch:
    """Events of one message for one product. kind: snapshot | update | trades | reset."""

    product: str
    kind: str
    receipt_us: int
    side: np.ndarray = field(default_factory=lambda: np.empty(0, np.uint8))
    price: np.ndarray = field(default_factory=lambda: np.empty(0))
    qty: np.ndarray = field(default_factory=lambda: np.empty(0))
    exchange_us: np.ndarray = field(default_factory=lambda: np.empty(0, np.int64))


class SequenceGap(Exception):
    pass


def _us(s: str) -> int:
    return int(np.datetime64(s.rstrip("Z")[:26], "us").astype(np.int64))


def parse(msg: dict[str, Any], receipt_us: int) -> list[Batch]:
    out = []
    if msg.get("channel") == "l2_data":
        for e in msg["events"]:
            u = e["updates"]
            out.append(Batch(e["product_id"], "snapshot" if e["type"] == "snapshot" else "update", receipt_us,
                             np.fromiter((x["side"] != "bid" for x in u), np.uint8, len(u)),
                             np.fromiter((float(x["price_level"]) for x in u), float, len(u)),
                             np.fromiter((float(x["new_quantity"]) for x in u), float, len(u)),
                             np.fromiter((_us(x["event_time"]) for x in u), np.int64, len(u))))
    elif msg.get("channel") == "market_trades":
        for e in msg["events"]:
            if e["type"] == "snapshot":
                continue  # trades from before we subscribed
            by: dict[str, list[dict[str, Any]]] = {}
            for t in e["trades"]:
                by.setdefault(t["product_id"], []).append(t)
            for prod, ts in by.items():
                ts = ts[::-1]  # newest first on the wire
                # Coinbase reports the MAKER side; the aggressor is the opposite (0 = buyer-initiated).
                out.append(Batch(prod, "trades", receipt_us, np.fromiter((t["side"] == "BUY" for t in ts), np.uint8, len(ts)),
                                 np.array([float(t["price"]) for t in ts]), np.array([float(t["size"]) for t in ts]),
                                 np.array([_us(t["time"]) for t in ts], np.int64)))
    return out


@dataclass
class FeedStatus:
    connected: bool = False
    messages: int = 0
    reconnects: int = 0
    gaps: int = 0
    last_message_us: int = 0
    last_heartbeat: int = 0
    last_error: str | None = None
    history: list[dict[str, Any]] = field(default_factory=list)

    def note(self, event: str, detail: str = "") -> None:
        self.history = [*self.history[-49:], {"ts": time.time(), "event": event, "detail": detail}]


async def stream(products: list[str], status: FeedStatus, *, idle_timeout: float = 15.0, url: str = URL,
                 max_backoff: float = 60.0) -> AsyncIterator[Batch]:
    """Yields batches forever. Any gap, timeout or error yields a `reset` per product, then reconnects with
    jittered exponential backoff; the exchange resends full snapshots on subscription."""
    backoff = 1.0
    while True:
        try:
            async with websockets.connect(url, max_size=None, open_timeout=15, max_queue=1024) as ws:
                for ch in ("level2", "market_trades", "heartbeats"):
                    await ws.send(json.dumps({"type": "subscribe", "product_ids": products, "channel": ch}))
                status.connected = True
                status.note("connected")
                expect: int | None = None
                while True:
                    m = json.loads(await asyncio.wait_for(ws.recv(), idle_timeout))
                    now = time.time_ns() // 1000
                    if m.get("type") == "error":
                        raise ConnectionError(str(m.get("message")))
                    seq = m.get("sequence_num")
                    if seq is not None:
                        if expect is not None and seq != expect:
                            status.gaps += 1
                            raise SequenceGap(f"expected {expect}, got {seq}")
                        expect = seq + 1
                    status.messages += 1
                    status.last_message_us = now
                    if m.get("channel") == "heartbeats":
                        status.last_heartbeat = now
                        backoff = 1.0
                    for b in parse(m, now):
                        yield b
        except (OSError, TimeoutError, websockets.WebSocketException, SequenceGap, ValueError, KeyError) as e:
            status.connected = False
            status.reconnects += 1
            status.last_error = f"{type(e).__name__}: {e}"
            status.note("disconnected", status.last_error)
            for p in products:
                yield Batch(p, "reset", time.time_ns() // 1000)
            await asyncio.sleep(backoff * random.uniform(0.5, 1.0))
            backoff = min(max_backoff, backoff * 2)
