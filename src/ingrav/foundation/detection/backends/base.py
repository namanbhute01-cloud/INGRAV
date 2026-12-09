"""Backend interface shared by Mirage, YOLO26n and scripted test doubles."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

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


CLASS_ALIASES: dict[str, tuple[str, ...]] = {
    "truck": (
        "truck",
        "lorry",
        "semi",
        "semi truck",
        "trailer",
        "tipper",
        "tanker",
        "dump truck",
        "delivery truck",
        "fire truck",
    ),
    "bus": ("bus", "coach", "minibus"),
    "car": ("car", "suv", "sedan", "hatchback", "van", "pickup", "taxi"),
    "motorcycle": ("motorcycle", "motorbike", "bike", "scooter"),
}


def canonical_class(raw_name: str, classes: tuple[str, ...]) -> str | None:
    """Map an open-vocabulary or COCO label onto a configured class.

    Matching is case-insensitive and supports aliases such as ``lorry`` for
    ``truck`` and ``sports car`` for ``car``.  When ``classes`` is empty the
    raw label is returned unchanged, which keeps the backend useful for
    exploratory prompts without silently dropping objects.
    """
    name = raw_name.strip().lower()
    if not name:
        return None
    if not classes:
        return name
    for target in classes:
        key = target.strip().lower()
        aliases = CLASS_ALIASES.get(key, (key,))
        if name == key or any(alias in name for alias in aliases):
            return key
    return None
