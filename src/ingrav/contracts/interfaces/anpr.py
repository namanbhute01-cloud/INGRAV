"""Plate detector and OCR interfaces for Module 02 (ANPR)."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
from numpy.typing import NDArray

from ..types import OcrResult, PlateDetection


class PlateDetector(ABC):
    """One-class plate detector operating on a BGR region crop."""

    name: str

    @property
    @abstractmethod
    def loaded(self) -> bool:
        """True when the detector is ready to infer."""

    @abstractmethod
    def load(self) -> None:
        """Load weights/runtime or raise a typed backend error."""

    @abstractmethod
    def detect(
        self,
        image_bgr: NDArray[np.uint8],
        *,
        imgsz: int | None = None,
    ) -> list[PlateDetection]:
        """Return plate boxes in the supplied region's pixel coordinates."""

    @abstractmethod
    def unload(self) -> None:
        """Release model references."""

    @property
    @abstractmethod
    def info(self) -> dict[str, object]:
        """Name, model, version and licence metadata for reproducibility."""


class PlateOcr(ABC):
    """Recognise text from one cropped plate image."""

    name: str

    @property
    @abstractmethod
    def loaded(self) -> bool:
        """True when the OCR engine is ready."""

    @abstractmethod
    def load(self) -> None:
        """Load the OCR runtime or raise a typed backend error."""

    @abstractmethod
    def recognize(self, plate_bgr: NDArray[np.uint8]) -> OcrResult:
        """Return normalised text, confidence and per-character confidence."""

    @abstractmethod
    def unload(self) -> None:
        """Release model references."""

    @property
    @abstractmethod
    def info(self) -> dict[str, object]:
        """Name, model, version and licence metadata for reproducibility."""
