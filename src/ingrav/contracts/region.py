"""Normalised and pixel regions, plus the target inference-region shape."""

from __future__ import annotations

import math
from dataclasses import dataclass

from ingrav.contracts.types import Box, NRect, PRect


@dataclass(frozen=True, slots=True)
class RegionSpec:
    """One named inference or trigger region in normalised coordinates."""

    region_id: str
    kind: str
    rect: NRect
    pad_pct: float = 0.0

    def __post_init__(self) -> None:
        if not self.region_id:
            raise ValueError("RegionSpec.region_id must not be empty")
        if not self.kind:
            raise ValueError("RegionSpec.kind must not be empty")
        if not math.isfinite(self.pad_pct) or not 0.0 <= self.pad_pct <= 1.0:
            raise ValueError("RegionSpec.pad_pct must be in [0, 1]")


__all__ = ["Box", "NRect", "PRect", "RegionSpec"]
