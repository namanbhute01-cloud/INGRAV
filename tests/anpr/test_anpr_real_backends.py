"""Opt-in A-10 conformance run against the real plate detector backends.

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

import cv2
import pytest
from conformance import check_detector_contract

from anpr_core.detect.base import PlateDetector
from anpr_core.detect.fast_alpr import FastAlprPlateDetector
from anpr_core.detect.mirage_plate import MiragePlateDetector
from anpr_core.errors import DetectorError

pytestmark = pytest.mark.slow

ENV = "INGRAV_RUN_REAL_BACKENDS"
OWNER_CROP = Path("data/detectedstuff/CAM_01/bus_10_10603.jpg")

FACTORIES: dict[str, Callable[[], PlateDetector]] = {
    "fast_alpr": lambda: FastAlprPlateDetector(conf_thresh=0.25),
    "mirage": lambda: MiragePlateDetector(conf=0.10, max_objects=20),
}


def _opt_in(detector: PlateDetector) -> None:
    if os.environ.get(ENV) != "1":
        pytest.skip(f"real backends are opt-in; set {ENV}=1 to run {detector.name}")
    try:
        detector.load()
    except DetectorError as exc:
        pytest.skip(f"{detector.name} runtime/weights unavailable: {exc}")


def _owner_crop() -> object:
    if not OWNER_CROP.is_file():
        pytest.skip(f"owner sample crop is absent: {OWNER_CROP}")
    image = cv2.imread(str(OWNER_CROP))
    if image is None:
        pytest.skip(f"could not read owner sample crop: {OWNER_CROP}")
    return image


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
    detections = detector.detect(image)  # type: ignore[arg-type]
    assert detections, f"{name} returned no plate on {OWNER_CROP}"

    height, width = image.shape[:2]  # type: ignore[attr-defined]
    best = max(detections, key=lambda detection: detection.confidence)
    assert 0 <= best.box.x0 < best.box.x1 <= width
    assert 0 <= best.box.y0 < best.box.y1 <= height
    aspect = best.box.w / best.box.h
    assert 1.2 <= aspect <= 8.0, f"implausible plate aspect: {aspect:.2f}"
    assert best.confidence >= 0.10

    # Repeated inference is deterministic for both candidates on this crop.
    assert detector.detect(image) == detections  # type: ignore[arg-type]
    detector.unload()
