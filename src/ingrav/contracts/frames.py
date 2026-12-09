"""Frame value objects shared by video sources, detection and evaluation.

The image is a BGR ``uint8`` array owned by the producer.  Consumers must not
mutate it in place; drawing code copies first.  Keeping these types in the pure
contracts layer lets Module 01 deliver frames without importing Module 02.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import numpy as np
from numpy.typing import NDArray

FrameImage = NDArray[np.uint8]
MaskImage = NDArray[np.uint8]


@dataclass(frozen=True, slots=True)
class FramePacket:
    """One decoded frame and its position in the source.

    ``index`` and ``media_time_s`` are the original Module 01 fields and stay
    stable for compatibility.  ``camera_id``, ``captured_at`` and
    ``source_type`` are optional metadata filled by the live source manager.
    """

    index: int
    image: FrameImage
    media_time_s: float | None = None
    camera_id: str = ""
    captured_at: datetime | None = None
    source_type: str = ""
    dropped_before: int = 0

    @property
    def frame_id(self) -> int:
        """Stable alias used by newer pipeline contracts."""
        return self.index


__all__ = ["FrameImage", "FramePacket", "MaskImage"]
