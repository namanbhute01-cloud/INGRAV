"""Retention policy helpers for evidence and detection rows."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone


@dataclass(frozen=True, slots=True)
class RetentionPolicy:
    """Keep data for at least *days* full days."""

    days: int

    def __post_init__(self) -> None:
        if self.days < 0:
            raise ValueError("retention days must be >= 0")

    @property
    def delta(self) -> timedelta:
        return timedelta(days=self.days)


def cutoff(now: datetime, policy: RetentionPolicy) -> datetime:
    """Return the UTC instant before which data is expired."""
    if now.tzinfo is None or now.utcoffset() is None:
        raise ValueError("now must be timezone-aware")
    return (now - policy.delta).astimezone(timezone.utc)


def is_expired(
    created_at: datetime,
    *,
    now: datetime,
    policy: RetentionPolicy,
) -> bool:
    """True when *created_at* is older than the policy window."""
    if created_at.tzinfo is None or created_at.utcoffset() is None:
        raise ValueError("created_at must be timezone-aware")
    return created_at < cutoff(now, policy)


__all__ = ["RetentionPolicy", "cutoff", "is_expired"]
