"""Structural detector interface.

Module 01's existing ``DetectionBackend`` ABC is compatible with this protocol.
Keeping the protocol structural means contracts never import a module package.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray


@runtime_checkable
class Detector(Protocol):
    """A model that turns one BGR crop into detections in crop pixels."""

    name: str

    @property
    def loaded(self) -> bool:
        """True when the backend is ready to infer."""
        ...

    def load(self) -> None:
        """Load weights/runtime or raise a typed backend error."""
        ...

    def detect(
        self,
        image_bgr: NDArray[np.uint8],
        *,
        imgsz: int | None = None,
    ) -> Sequence[Any]:
        """Run inference on one BGR crop."""
        ...

    def unload(self) -> None:
        """Release model references."""
        ...


# Explicit alias used by the architecture document.  Implementations may keep
# their own ABC; conformance is structural.
DetectionBackend = Detector
