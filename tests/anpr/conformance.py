"""Shared A-10 contract checks used by fake and real backend tests."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from anpr_core.detect.base import PlateDetector
from anpr_core.ocr.base import OcrResult, PlateOcr
from ingrav_contracts.types import PlateDetection


def sample_image(width: int = 240, height: int = 80, *, seed: int = 7) -> NDArray[np.uint8]:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, (height, width, 3), dtype=np.uint8)


def check_detector_contract(detector: PlateDetector) -> None:
    """Run the A-10 detector invariants against *detector*."""
    detector.load()
    assert detector.loaded
    assert detector.info["name"] == detector.name

    image = sample_image()
    first = detector.detect(image, imgsz=320)
    second = detector.detect(image, imgsz=320)
    assert first == second, "detector must be deterministic"
    assert isinstance(first, list)
    for detection in first:
        assert isinstance(detection, PlateDetection)
        assert 0 <= detection.box.x0 < detection.box.x1 <= image.shape[1]
        assert 0 <= detection.box.y0 < detection.box.y1 <= image.shape[0]
        assert 0.0 <= detection.confidence <= 1.0

    # Black, tiny and non-square images must never raise.
    detector.detect(np.zeros((40, 120, 3), dtype=np.uint8))
    detector.detect(np.zeros((2, 2, 3), dtype=np.uint8))
    detector.detect(sample_image(300, 40))
    assert detector.detect(np.zeros((2, 2, 3), dtype=np.uint8)) == []

    detector.unload()
    assert not detector.loaded


def check_ocr_contract(ocr: PlateOcr, *, expected_text: str | None = None) -> None:
    """Run the A-10 OCR invariants against *ocr*.

    ``expected_text`` is supplied for deterministic fakes; real backends run
    the same shape/determinism/safety checks without a text expectation.
    """
    ocr.load()
    assert ocr.loaded
    assert ocr.info["name"] == ocr.name

    image = sample_image(160, 48)
    first = ocr.recognize(image)
    second = ocr.recognize(image)
    assert first == second, "OCR must be deterministic"
    assert isinstance(first, OcrResult)
    if expected_text is not None:
        assert first.text == expected_text
    assert 0.0 <= first.confidence <= 1.0
    assert all(0.0 <= value <= 1.0 for value in first.char_confidences)

    ocr.recognize(np.zeros((20, 60, 3), dtype=np.uint8))
    ocr.recognize(np.zeros((1, 1, 3), dtype=np.uint8))
    ocr.unload()
    assert not ocr.loaded
