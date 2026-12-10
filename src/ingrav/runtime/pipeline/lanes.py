"""Lane policies: lossy live data versus lossless business events."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

LaneKind = Literal["lossy", "lossless"]


@dataclass(frozen=True, slots=True)
class LanePolicy:
    """Queue/back-pressure policy for one pipeline lane."""

    kind: LaneKind
    maxsize: int = 2

    def __post_init__(self) -> None:
        if self.maxsize <= 0:
            raise ValueError("lane maxsize must be > 0")

    @property
    def drops_oldest(self) -> bool:
        return self.kind == "lossy"

    @property
    def blocks_producer(self) -> bool:
        return self.kind == "lossless"


__all__ = ["LaneKind", "LanePolicy"]
