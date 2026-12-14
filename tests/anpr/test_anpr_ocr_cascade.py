"""Confidence-gated OCR cascade: selection rules and failure handling."""

from __future__ import annotations

import numpy as np
import pytest
from numpy.typing import NDArray

from ingrav.capabilities.anpr.config import AnprConfig
from ingrav.capabilities.anpr.errors import OcrError
from ingrav.capabilities.anpr.factory import create_ocr_from_config
from ingrav.capabilities.anpr.ocr.cascade import CascadePlateOcr
from ingrav.capabilities.anpr.ocr.fake import FakePlateOcr
from ingrav.contracts.types import OcrResult

_IMAGE = np.full((40, 120, 3), 128, dtype=np.uint8)


class _CountingOcr(FakePlateOcr):
    """Fake OCR that records how often the fallback was consulted."""

    calls = 0

    def recognize(self, plate_bgr: NDArray[np.uint8]) -> OcrResult:
        self.calls += 1
        return super().recognize(plate_bgr)


class _RecognizeFails(FakePlateOcr):
    """Fake OCR that loads but fails at inference time."""

    def recognize(self, plate_bgr: NDArray[np.uint8]) -> OcrResult:
        raise OcrError("recognizer exploded")


def _cascade(
    primary: FakePlateOcr,
    fallback: FakePlateOcr,
    *,
    trigger: float = 0.55,
    fallback_min: float = 0.30,
) -> CascadePlateOcr:
    engine = CascadePlateOcr(
        primary,
        fallback,
        trigger_below=trigger,
        fallback_min_conf=fallback_min,
    )
    engine.load()
    return engine


def test_confident_primary_is_returned_without_calling_the_fallback() -> None:
    fallback = _CountingOcr(text="KA01XY9999", confidence=0.99)
    engine = _cascade(FakePlateOcr(text="MH12AB1234", confidence=0.80), fallback)
    result = engine.recognize(_IMAGE)
    assert result.text == "MH12AB1234"
    assert result.confidence == pytest.approx(0.80)
    assert fallback.calls == 0


def test_low_confidence_primary_is_replaced_by_a_better_fallback() -> None:
    engine = _cascade(
        FakePlateOcr(text="MH12AB1234", confidence=0.40),
        FakePlateOcr(text="MH12AB1234", confidence=0.80),
    )
    result = engine.recognize(_IMAGE)
    assert result.text == "MH12AB1234"
    assert result.confidence == pytest.approx(0.80)


def test_empty_primary_uses_the_fallback() -> None:
    engine = _cascade(
        FakePlateOcr(text="", confidence=0.0),
        FakePlateOcr(text="DL01CD4321", confidence=0.70),
    )
    assert engine.recognize(_IMAGE).text == "DL01CD4321"


def test_weaker_fallback_is_rejected() -> None:
    engine = _cascade(
        FakePlateOcr(text="MH12AB1234", confidence=0.40),
        FakePlateOcr(text="MH12AB9999", confidence=0.35),
    )
    result = engine.recognize(_IMAGE)
    assert result.text == "MH12AB1234"
    assert result.confidence == pytest.approx(0.40)


def test_fallback_below_its_acceptance_floor_is_rejected() -> None:
    engine = _cascade(
        FakePlateOcr(text="", confidence=0.0),
        FakePlateOcr(text="DL01CD4321", confidence=0.20),
        fallback_min=0.30,
    )
    assert engine.recognize(_IMAGE).text == ""


def test_primary_failure_can_be_recovered_by_the_fallback() -> None:
    engine = _cascade(
        _RecognizeFails(text="", confidence=0.0),
        FakePlateOcr(text="TN09EF8765", confidence=0.75),
    )
    assert engine.recognize(_IMAGE).text == "TN09EF8765"


def test_both_failures_raise_the_primary_error() -> None:
    engine = _cascade(
        _RecognizeFails(text="", confidence=0.0),
        _RecognizeFails(text="", confidence=0.0),
    )
    with pytest.raises(OcrError, match="exploded"):
        engine.recognize(_IMAGE)


def test_missing_fallback_does_not_stop_the_primary() -> None:
    engine = _cascade(
        FakePlateOcr(text="MH12AB1234", confidence=0.40),
        FakePlateOcr(text="MH12AB9999", confidence=0.90, fail=True),
    )
    result = engine.recognize(_IMAGE)
    assert result.text == "MH12AB1234"
    assert engine.info["fallback_ready"] is False


def test_texts_are_never_merged() -> None:
    engine = _cascade(
        FakePlateOcr(text="MH12AB1234", confidence=0.40),
        FakePlateOcr(text="KA01XY9999", confidence=0.90),
    )
    assert engine.recognize(_IMAGE).text == "KA01XY9999"


def test_cascade_thresholds_are_validated() -> None:
    with pytest.raises(ValueError, match="thresholds"):
        CascadePlateOcr(
            FakePlateOcr(),
            FakePlateOcr(),
            trigger_below=0.3,
            fallback_min_conf=0.5,
        )


def test_factory_builds_a_cascade_only_when_configured() -> None:
    config = AnprConfig.model_validate(
        {
            "detector": {"backend": "fake"},
            "ocr": {
                "backend": "fast_plate_ocr",
                "fallback": "rapidocr",
                "fallback_below": 0.6,
                "fallback_min_conf": 0.25,
            },
        }
    )
    engine = create_ocr_from_config(config)
    assert isinstance(engine, CascadePlateOcr)
    assert engine.trigger_below == pytest.approx(0.6)
    assert engine.info["merges_text"] is False
