"""In-process event bus for live plate updates.

The bus is a small fan-out over bounded per-subscriber queues.  Publishers are
allowed to be inference threads (or worker threads); ``publish`` never blocks on
a slow subscriber.  Subscriber queues are bounded so a stuck SSE client cannot
grow the process.  Plate payloads stay in process memory for the local UI; they
are never written to log records or metrics.
"""

from __future__ import annotations

import contextlib
import itertools
import queue
import threading
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


@dataclass(frozen=True, slots=True)
class PlateEvent:
    """One plate-list lifecycle event."""

    type: str
    plate_id: int
    payload: dict[str, Any] = field(default_factory=dict)
    seq: int = 0
    ts: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    @property
    def event_name(self) -> str:
        """SSE wire event name."""
        return "plate.updated" if self.type == "updated" else f"plate.{self.type}"


@dataclass(slots=True)
class PlateEventChannel:
    """One SSE client subscription."""

    queue: queue.Queue[PlateEvent | None]
    token: int
    _closed: bool = False
    lock: threading.Lock = field(default_factory=threading.Lock)

    @property
    def closed(self) -> bool:
        """Whether the channel has been closed by the subscriber."""
        with self.lock:
            return self._closed

    def close(self) -> None:
        """Close this subscriber channel."""
        with self.lock:
            self._closed = True
            self.queue.put_nowait(None)


class EventBus:
    """Bounded fan-out bus; the default max subscriber count is small."""

    def __init__(self, *, max_subscribers: int = 16, maxsize: int = 64) -> None:
        if max_subscribers <= 0 or maxsize <= 0:
            raise ValueError("max_subscribers and maxsize must be > 0")
        self._max_subscribers = max_subscribers
        self._maxsize = maxsize
        self._lock = threading.Lock()
        self._next_id = itertools.count(1)
        self._channels: dict[int, PlateEventChannel] = {}
        self._seq = 0
        self._publish_count = 0

    # ------------------------------------------------------------------ bus
    @property
    def publish_count(self) -> int:
        """How many events have been published since start."""
        with self._lock:
            return self._publish_count

    def publish(
        self, event_type: str, *, plate_id: int, payload: dict[str, Any] | None = None
    ) -> None:
        """Fan out one plate event to subscribers; never blocks."""
        seq = self._seq + 1
        event = PlateEvent(
            type=event_type,
            plate_id=plate_id,
            payload=payload or {},
            seq=seq,
            ts=event_ts(),
        )
        with self._lock:
            self._seq = seq
            self._publish_count += 1
            targets = list(self._channels.items())
        for _token, channel in targets:
            if channel.closed:
                continue
            try:
                channel.queue.put_nowait(event)
            except queue.Full:
                with contextlib.suppress(queue.Empty):
                    channel.queue.get_nowait()
                with contextlib.suppress(queue.Full):  # another publisher refilled it first
                    channel.queue.put_nowait(event)

    def subscribe(self) -> PlateEventChannel:
        """Register a new bounded subscriber channel."""
        with self._lock:
            if len(self._channels) >= self._max_subscribers:
                raise RuntimeError("event bus subscriber limit reached")
            token = next(self._next_id)
            channel = PlateEventChannel(queue=queue.Queue(maxsize=self._maxsize), token=token)
            self._channels[token] = channel
            return channel

    def unsubscribe(self, channel: PlateEventChannel) -> None:
        """Remove a subscriber channel."""
        with self._lock:
            self._channels.pop(channel.token, None)

    def close(self) -> None:
        """Close every subscriber channel."""
        with self._lock:
            channels = list(self._channels.values())
            self._channels.clear()
        for channel in channels:
            channel.close()

    def stream(self, *, poll_s: float = 1.0) -> Iterator[PlateEvent]:
        """Yield events to one subscriber, ending on close."""
        channel = self.subscribe()
        try:
            while True:
                event = channel.queue.get(timeout=poll_s)
                if event is None:
                    return
                yield event
        finally:
            self.unsubscribe(channel)
            channel.close()


def event_ts() -> datetime:
    """Timezone-aware UTC timestamp for a published event."""
    return datetime.now(timezone.utc)
