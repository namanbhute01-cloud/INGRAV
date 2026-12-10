"""Reconnect back-off policy for live sources."""

from __future__ import annotations

from collections.abc import Sequence

DEFAULT_BACKOFF_S: tuple[float, ...] = (1.0, 2.0, 4.0, 8.0, 16.0, 30.0)


def backoff_delay(schedule: Sequence[float], attempt: int) -> float:
    """Return the delay for *attempt* (0-based), capped at the last entry."""
    if not schedule:
        raise ValueError("backoff schedule must not be empty")
    if attempt < 0:
        raise ValueError("attempt must be >= 0")
    return schedule[min(attempt, len(schedule) - 1)]


__all__ = ["DEFAULT_BACKOFF_S", "backoff_delay"]
