"""Backend interface shared by Mirage, YOLO26n and scripted test doubles."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from ingrav.contracts.taxonomy import CLASS_ALIASES, canonical_class
from ingrav.foundation.detection.types import Detection, FrameImage


class BackendError(RuntimeError):
    """A detection backend failed to load or run."""


class BackendUnavailableError(BackendError):
    """The optional runtime for a backend is not installed."""


@dataclass(frozen=True, slots=True)
class BackendInfo:
    """Static metadata recorded in benchmark output and logs."""

    name: str
    model: str
    device: str
    classes: tuple[str, ...] = ()
    extra: dict[str, Any] = field(default_factory=dict)


class DetectionBackend(ABC):
    """Interface every detection engine implements.

    ``detect`` receives a BGR crop and returns boxes in **crop pixel**
    coordinates.  The pipeline translates them to full-frame coordinates.
    """

    name: str

    @abstractmethod
    def load(self) -> None:
        """Load weights/runtime or raise :class:`BackendError`."""

    @abstractmethod
    def detect(self, image_bgr: FrameImage, *, imgsz: int | None = None) -> list[Detection]:
        """Run inference on one BGR crop."""

    @abstractmethod
    def unload(self) -> None:
        """Release model references and free memory where possible."""

    @property
    @abstractmethod
    def loaded(self) -> bool:
        """True when the backend is ready to infer."""

    @property
    @abstractmethod
    def info(self) -> BackendInfo:
        """Backend name, model, device and configured classes."""

    def __enter__(self) -> DetectionBackend:
        self.load()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.unload()


__all__ = [
    "CLASS_ALIASES",
    "BackendError",
    "BackendInfo",
    "BackendUnavailableError",
    "DetectionBackend",
    "canonical_class",
]
