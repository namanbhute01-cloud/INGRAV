"""A-10: plate detector and OCR contract conformance on the fakes."""

from __future__ import annotations

import numpy as np
import pytest
from conformance import check_detector_contract, check_ocr_contract, sample_image

from anpr_core.detect.fake import FakePlateDetector
from anpr_core.detect.registry import (
    available_plate_detectors,
    create_plate_detector,
)
from anpr_core.errors import AnprError, DetectorError, OcrError, UnknownBackendError
from anpr_core.ocr.fake import FakePlateOcr
from anpr_core.ocr.registry import available_plate_ocr, create_plate_ocr
from ingrav_contracts.types import PRect


def _image(width: int = 240, height: int = 80) -> np.ndarray:
    return sample_image(width, height)


def test_fake_detector_conformance() -> None:
    check_detector_contract(FakePlateDetector())


def test_fake_detector_scripted_boxes_and_empty_mode() -> None:
    detector = FakePlateDetector(
        boxes=[(0.1, 0.2, 0.4, 0.5), (0.6, 0.7, 0.9, 0.9)],
        confidence=0.42,
    )
    image = _image(400, 200)
    detections = detector.detect(image)
    assert len(detections) == 2
    assert all(detection.confidence == pytest.approx(0.42) for detection in detections)
    assert detections[0].box == PRect(40, 40, 160, 100)

    assert FakePlateDetector(empty=True).detect(image) == []


def test_fake_detector_validation() -> None:
    with pytest.raises(ValueError, match="confidence"):
        FakePlateDetector(confidence=1.1)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        FakePlateDetector(boxes=[(-0.1, 0.2, 0.4, 0.5)])
    with pytest.raises(ValueError, match="x0 < x1"):
        FakePlateDetector(boxes=[(0.5, 0.2, 0.4, 0.5)])
    with pytest.raises(ValueError, match="y0 < y1"):
        FakePlateDetector(boxes=[(0.2, 0.5, 0.4, 0.5)])

    detector = FakePlateDetector()
    with pytest.raises(ValueError, match="H, W, 3"):
        detector.detect(np.zeros((10, 10), dtype=np.uint8))
    with pytest.raises(ValueError, match="uint8"):
        detector.detect(np.zeros((10, 10, 3), dtype=np.float32))


def test_fake_ocr_conformance() -> None:
    check_ocr_contract(FakePlateOcr(text="KA01AB1234"), expected_text="KA01AB1234")


def test_fake_ocr_character_confidences_and_failure() -> None:
    ocr = FakePlateOcr(
        text="MH12AB1234",
        confidence=0.75,
        char_confidences=(0.9,) * 10,
    )
    result = ocr.recognize(_image())
    assert result.confidence == pytest.approx(0.75)
    assert len(result.char_confidences) == 10

    failing = FakePlateOcr(fail=True)
    with pytest.raises(OcrError):
        failing.load()
    with pytest.raises(OcrError, match="configured to fail"):
        failing.recognize(_image())


def test_fake_ocr_validation() -> None:
    with pytest.raises(ValueError, match="confidence"):
        FakePlateOcr(confidence=-0.1)
    with pytest.raises(ValueError, match="character confidences"):
        FakePlateOcr(char_confidences=(1.1,))
    ocr = FakePlateOcr()
    with pytest.raises(ValueError, match="H, W, 3"):
        ocr.recognize(np.zeros((10, 10), dtype=np.uint8))
    with pytest.raises(ValueError, match="uint8"):
        ocr.recognize(np.zeros((10, 10, 3), dtype=np.float64))


def test_registries_and_typed_errors() -> None:
    detectors = available_plate_detectors()
    assert {"fake", "fast_alpr", "mirage"} <= set(detectors)
    assert {"fake", "fast_plate_ocr", "rapidocr"} <= set(available_plate_ocr())
    assert isinstance(create_plate_detector("fake"), FakePlateDetector)
    assert isinstance(create_plate_ocr("fake", text="DL1CAB1234"), FakePlateOcr)

    with pytest.raises(UnknownBackendError, match="available: fake, fast_alpr, mirage"):
        create_plate_detector("missing")
    with pytest.raises(UnknownBackendError, match="available: fake, fast_plate_ocr, rapidocr"):
        create_plate_ocr("missing")

    assert issubclass(DetectorError, AnprError)
    assert issubclass(OcrError, AnprError)
