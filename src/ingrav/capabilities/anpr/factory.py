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
from ingrav.capabilities.anpr.ocr.cascade import CascadePlateOcr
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


def _create_ocr(name: str, *, variant: str | None, min_conf: float) -> PlateOcr:
    if name == "fast_plate_ocr":
        return create_plate_ocr(name, variant=variant, device="cpu")
    if name == "rapidocr":
        return create_plate_ocr(name, text_score=min_conf)
    return create_plate_ocr(name)


def create_ocr_from_config(
    config: AnprConfig,
    *,
    variant: str | None = None,
) -> PlateOcr:
    """Create the configured plate OCR backend, optionally cascaded.

    The cascade is opt-in through ``ocr.fallback``.  It never merges two
    engines' text; it returns the stronger acceptable reading.
    """
    ocr = config.ocr
    primary = _create_ocr(
        ocr.backend,
        variant=variant or ocr.variant,
        min_conf=ocr.min_conf,
    )
    if ocr.fallback is None:
        return primary
    fallback = _create_ocr(
        ocr.fallback,
        variant=None,
        min_conf=ocr.fallback_min_conf,
    )
    return CascadePlateOcr(
        primary,
        fallback,
        trigger_below=ocr.fallback_below,
        fallback_min_conf=ocr.fallback_min_conf,
    )
