"""Build detector and OCR backends from a validated ANPR configuration.

The application and the standalone CLI share this module so a backend name
always resolves the same way.  Real runtimes are still imported lazily by the
backend classes; importing this module only touches the registries.
"""

from __future__ import annotations

from ingrav.capabilities.anpr.config import AnprConfig
from ingrav.capabilities.anpr.detect.base import PlateDetector
from ingrav.capabilities.anpr.detect.registry import create_plate_detector
from ingrav.capabilities.anpr.ocr.base import PlateOcr
from ingrav.capabilities.anpr.ocr.registry import create_plate_ocr


def create_detector_from_config(
    config: AnprConfig,
    *,
    model: str | None = None,
    conf: float | None = None,
) -> PlateDetector:
    """Create the configured plate detector."""
    name = config.detector.backend
    threshold = conf if conf is not None else config.detector.conf
    weights = model if model is not None else config.detector.model
    if name == "fast_alpr":
        return create_plate_detector(name, model=weights, conf_thresh=threshold)
    if name == "mirage":
        return create_plate_detector(name, weights=weights, conf=threshold)
    return create_plate_detector(name)


def create_ocr_from_config(
    config: AnprConfig,
    *,
    variant: str | None = None,
) -> PlateOcr:
    """Create the configured plate OCR backend."""
    name = config.ocr.backend
    if name == "fast_plate_ocr":
        return create_plate_ocr(name, variant=variant or config.ocr.variant, device="cpu")
    if name == "rapidocr":
        return create_plate_ocr(name, text_score=config.ocr.min_conf)
    return create_plate_ocr(name)
