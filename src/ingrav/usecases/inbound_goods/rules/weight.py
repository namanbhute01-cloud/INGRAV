"""Weight arithmetic and validation.

Net weight is computed, never entered: ``net = gross - tare``.  Negative
values and a tare above the gross are rejected rather than clamped.
"""

from __future__ import annotations


def net_weight(gross_kg: int | None, tare_kg: int | None) -> int | None:
    """Return gross minus tare, or ``None`` when either side is missing."""
    if gross_kg is not None and gross_kg < 0:
        raise ValueError("gross_kg must be >= 0")
    if tare_kg is not None and tare_kg < 0:
        raise ValueError("tare_kg must be >= 0")
    if gross_kg is None or tare_kg is None:
        return None
    net = gross_kg - tare_kg
    if net < 0:
        raise ValueError("tare_kg must not exceed gross_kg")
    return net


__all__ = ["net_weight"]
