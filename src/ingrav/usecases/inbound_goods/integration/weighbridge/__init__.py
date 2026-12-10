"""Weighbridge source port.

No hardware driver is implemented here.  An adapter supplies one reading at a
time and the service applies the arithmetic rule (``net = gross - tare``); the
record keeps the weighbridge id as the observation source.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Protocol


@dataclass(frozen=True, slots=True)
class WeighbridgeReading:
    """One weighment observation, already parsed by the adapter."""

    weighbridge_id: str
    gross_kg: int | None = None
    tare_kg: int | None = None
    plate: str | None = None
    weighed_at: datetime | None = None


class WeighbridgeSource(Protocol):
    """Read the latest weight for a vehicle, if one is available."""

    def read(self, *, plate: str | None = None) -> WeighbridgeReading | None:
        """Return one reading, or ``None`` when nothing has been weighed."""
        ...


__all__ = ["WeighbridgeReading", "WeighbridgeSource"]
