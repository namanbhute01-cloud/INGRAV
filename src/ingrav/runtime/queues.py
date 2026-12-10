"""Bounded queue primitives for the lossy and lossless lanes.

Live frames use a one-slot latest value: slow consumers drop old frames and the
drop count is visible.  Business events use a bounded queue and must not be
silently discarded by this module; callers decide how to spill/retry.
"""

from __future__ import annotations

import queue
import threading
from typing import Generic, TypeVar

T = TypeVar("T")


class LatestValue(Generic[T]):
    """Thread-safe one-slot buffer that keeps only the newest value."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._value: T | None = None
        self._has_value = False
        self._put_count = 0
        self._dropped = 0

    def put(self, value: T) -> int:
        """Store *value*, returning how many previous values were overwritten."""
        with self._lock:
            dropped = 1 if self._has_value else 0
            self._value = value
            self._has_value = True
            self._put_count += 1
            self._dropped += dropped
            return dropped

    def get(self) -> T | None:
        """Return the latest value, or ``None`` when nothing was published."""
        with self._lock:
            return self._value if self._has_value else None

    def clear(self) -> None:
        """Forget the current value without resetting counters."""
        with self._lock:
            self._value = None
            self._has_value = False

    @property
    def has_value(self) -> bool:
        with self._lock:
            return self._has_value

    @property
    def put_count(self) -> int:
        with self._lock:
            return self._put_count

    @property
    def dropped(self) -> int:
        with self._lock:
            return self._dropped


class DropOldestQueue(Generic[T]):
    """A bounded queue where a full put drops the oldest queued item."""

    def __init__(self, maxsize: int) -> None:
        if maxsize <= 0:
            raise ValueError("maxsize must be > 0")
        self._queue: queue.Queue[T] = queue.Queue(maxsize=maxsize)
        self._dropped = 0
        self._lock = threading.Lock()

    def put(self, value: T) -> bool:
        """Enqueue, dropping the oldest item when full; true when a drop occurred."""
        dropped = False
        while True:
            try:
                self._queue.put_nowait(value)
                break
            except queue.Full:
                try:
                    self._queue.get_nowait()
                    dropped = True
                except queue.Empty:
                    continue
        if dropped:
            with self._lock:
                self._dropped += 1
        return dropped

    def get(self, timeout: float | None = None) -> T:
        """Block for the next value, or raise ``queue.Empty`` on timeout."""
        return self._queue.get(timeout=timeout)

    def qsize(self) -> int:
        return self._queue.qsize()

    @property
    def dropped(self) -> int:
        with self._lock:
            return self._dropped


class LosslessQueue(Generic[T]):
    """Bounded queue whose put blocks instead of dropping business events."""

    def __init__(self, maxsize: int) -> None:
        if maxsize <= 0:
            raise ValueError("maxsize must be > 0")
        self._queue: queue.Queue[T] = queue.Queue(maxsize=maxsize)

    def put(self, value: T, timeout: float | None = None) -> None:
        """Enqueue or raise ``queue.Full`` after the timeout."""
        self._queue.put(value, timeout=timeout)

    def get(self, timeout: float | None = None) -> T:
        return self._queue.get(timeout=timeout)

    def qsize(self) -> int:
        return self._queue.qsize()


__all__ = ["DropOldestQueue", "LatestValue", "LosslessQueue"]
