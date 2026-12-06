"""Opt-in A-10 conformance run against the real detector and OCR backends.

The default suite skips these tests before any model is loaded.  Run them on a
machine with the weights/runtime installed:

    INGRAV_RUN_REAL_BACKENDS=1 .venv/bin/python -m pytest \
        tests/anpr/test_anpr_real_backends.py -q

A missing runtime or uncached/undownloadable weights skip with the backend's
error message; the suite never silently passes.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import pytest
from conformance import check_detector_contract, check_ocr_contract

from anpr_core.detect.base import PlateDetector
from anpr_core.detect.fast_alpr import FastAlprPlateDetector
from anpr_core.detect.mirage_plate import MiragePlateDetector
from anpr_core.errors import DetectorError, OcrError
from anpr_core.ocr.fast_plate import FastPlateOcr
from anpr_core.ocr.rapidocr import RapidOcrEngine
from ingrav_contracts.types import PRect

pytestmark = pytest.mark.slow

ENV = "INGRAV_RUN_REAL_BACKENDS"
OWNER_CROP = Path("data/detectedstuff/CAM_01/bus_10_10603.jpg")
# Produced by FastAlprPlateDetector on OWNER_CROP; fixed here so the OCR test
# does not depend on the detector candidate.
PLATE_BOX = PRect(137, 298, 214, 320)

FACTORIES: dict[str, Callable[[], PlateDetector]] = {
    "fast_alpr": lambda: FastAlprPlateDetector(conf_thresh=0.25),
    "mirage": lambda: MiragePlateDetector(conf=0.10, max_objects=20),
}

OCR_FACTORIES: dict[str, Callable[[], Any]] = {
    "fast_plate_ocr": lambda: FastPlateOcr(variant="cct-xs-v2-global-model", device="cpu"),
    "rapidocr": lambda: RapidOcrEngine(text_score=0.30),
}


def _opt_in(backend: Any) -> None:
    if os.environ.get(ENV) != "1":
        pytest.skip(f"real backends are opt-in; set {ENV}=1 to run {backend.name}")
    try:
        backend.load()
    except (DetectorError, OcrError) as exc:
        pytest.skip(f"{backend.name} runtime/weights unavailable: {exc}")


def _owner_crop() -> Any:
    if not OWNER_CROP.is_file():
        pytest.skip(f"owner sample crop is absent: {OWNER_CROP}")
    image = cv2.imread(str(OWNER_CROP))
    if image is None:
        pytest.skip(f"could not read owner sample crop: {OWNER_CROP}")
    return image


def _owner_plate_crop() -> Any:
    image = _owner_crop()
    crop = image[PLATE_BOX.y0 : PLATE_BOX.y1, PLATE_BOX.x0 : PLATE_BOX.x1]
    assert crop.size > 0
    return crop


@pytest.mark.parametrize("name", sorted(FACTORIES))
def test_real_detector_passes_a10(name: str) -> None:
    detector = FACTORIES[name]()
    _opt_in(detector)
    detector.unload()
    check_detector_contract(detector)


@pytest.mark.parametrize("name", sorted(FACTORIES))
def test_real_detector_finds_a_plate_on_an_owner_crop(name: str) -> None:
    detector = FACTORIES[name]()
    _opt_in(detector)
    image = _owner_crop()
    detections = detector.detect(image)
    assert detections, f"{name} returned no plate on {OWNER_CROP}"

    height, width = image.shape[:2]
    best = max(detections, key=lambda detection: detection.confidence)
    assert 0 <= best.box.x0 < best.box.x1 <= width
    assert 0 <= best.box.y0 < best.box.y1 <= height
    aspect = best.box.w / best.box.h
    assert 1.2 <= aspect <= 8.0, f"implausible plate aspect: {aspect:.2f}"
    assert best.confidence >= 0.10

    # Repeated inference is deterministic for both candidates on this crop.
    assert detector.detect(image) == detections
    detector.unload()


@pytest.mark.parametrize("name", sorted(OCR_FACTORIES))
def test_real_ocr_passes_a10(name: str) -> None:
    ocr = OCR_FACTORIES[name]()
    _opt_in(ocr)
    ocr.unload()
    check_ocr_contract(ocr)


@pytest.mark.parametrize("name", sorted(OCR_FACTORIES))
def test_real_ocr_reads_an_owner_plate_crop(name: str) -> None:
    ocr = OCR_FACTORIES[name]()
    _opt_in(ocr)
    crop = _owner_plate_crop()
    result = ocr.recognize(crop)
    assert result.text.strip(), f"{name} returned no text on the owner plate crop"
    assert 4 <= len(result.text) <= 12
    assert 0.30 <= result.confidence <= 1.0
    assert ocr.recognize(crop) == result
    ocr.unload()
