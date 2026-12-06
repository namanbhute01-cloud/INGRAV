"""Plate detector backend registry.

The registry maps configuration names to classes but never imports a model
runtime itself: real backends import ONNX Runtime / Cactus lazily inside
``load``.  All real backends remain candidates until the Module 02 gate.
"""

from __future__ import annotations

from collections.abc import Callable

from anpr_core.detect.base import PlateDetector
from anpr_core.detect.fake import FakePlateDetector
from anpr_core.detect.fast_alpr import FastAlprPlateDetector
from anpr_core.detect.mirage_plate import MiragePlateDetector
from anpr_core.errors import UnknownBackendError

DetectorFactory = Callable[..., PlateDetector]

_FACTORIES: dict[str, DetectorFactory] = {
    "fake": FakePlateDetector,
    "fast_alpr": FastAlprPlateDetector,
    "mirage": MiragePlateDetector,
}


def available_plate_detectors() -> tuple[str, ...]:
    """Registered detector backend names, sorted for stable output."""
    return tuple(sorted(_FACTORIES))


def create_plate_detector(name: str, **options: object) -> PlateDetector:
    """Create a detector by name.

    Raises :class:`UnknownBackendError` with the registered names when the
    configuration references a backend that is not available.
    """
    factory = _FACTORIES.get(name)
    if factory is None:
        available = ", ".join(available_plate_detectors())
        raise UnknownBackendError(
            f"unknown plate detector backend {name!r}; available: {available}"
        )
    return factory(**options)
