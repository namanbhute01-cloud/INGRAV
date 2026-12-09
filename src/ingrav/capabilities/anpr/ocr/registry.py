"""Plate OCR backend registry."""

from __future__ import annotations

from collections.abc import Callable

from ingrav.capabilities.anpr.errors import UnknownBackendError
from ingrav.capabilities.anpr.ocr.base import PlateOcr
from ingrav.capabilities.anpr.ocr.fake import FakePlateOcr
from ingrav.capabilities.anpr.ocr.fast_plate import FastPlateOcr
from ingrav.capabilities.anpr.ocr.rapidocr import RapidOcrEngine

OcrFactory = Callable[..., PlateOcr]

_FACTORIES: dict[str, OcrFactory] = {
    "fake": FakePlateOcr,
    "fast_plate_ocr": FastPlateOcr,
    "rapidocr": RapidOcrEngine,
}


def available_plate_ocr() -> tuple[str, ...]:
    """Registered OCR backend names, sorted for stable output."""
    return tuple(sorted(_FACTORIES))


def create_plate_ocr(name: str, **options: object) -> PlateOcr:
    """Create an OCR engine by name, or raise :class:`UnknownBackendError`."""
    factory = _FACTORIES.get(name)
    if factory is None:
        available = ", ".join(available_plate_ocr())
        raise UnknownBackendError(f"unknown plate OCR backend {name!r}; available: {available}")
    return factory(**options)
