"""Unit tests for the real OCR adapters, with the runtimes stubbed out."""

from __future__ import annotations

import sys
import types
from typing import Any

import numpy as np
import pytest

from anpr_core.errors import OcrError
from anpr_core.ocr.fast_plate import DEFAULT_VARIANT, FastPlateOcr
from anpr_core.ocr.rapidocr import RapidOcrEngine
from anpr_core.ocr.registry import create_plate_ocr


class _Prediction:
    def __init__(self, plate: str, probs: object | None) -> None:
        self.plate = plate
        self.char_probs = probs


class _FakeRecognizer:
    def __init__(self, prediction: _Prediction | None = None) -> None:
        self.prediction = prediction or _Prediction("MH12AB1234", [0.99] * 10)
        self.calls = 0
        self.rgb: np.ndarray | None = None
        self.error: Exception | None = None

    def run_one(self, image: object, *, return_confidence: bool = False) -> _Prediction:
        self.calls += 1
        self.rgb = np.asarray(image)
        assert return_confidence is True
        if self.error is not None:
            raise self.error
        return self.prediction


def _install_fast_ocr(
    monkeypatch: pytest.MonkeyPatch,
    recognizer: _FakeRecognizer,
    *,
    load_error: Exception | None = None,
) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []

    def factory(**kwargs: Any) -> _FakeRecognizer:
        calls.append(kwargs)
        if load_error is not None:
            raise load_error
        return recognizer

    module = types.ModuleType("fast_plate_ocr")
    module.LicensePlateRecognizer = factory  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "fast_plate_ocr", module)
    return calls


def _image(width: int = 80, height: int = 24) -> np.ndarray:
    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[:, :] = (10, 20, 30)  # BGR
    return image


def test_fast_plate_ocr_loads_converts_and_averages(monkeypatch: pytest.MonkeyPatch) -> None:
    recognizer = _FakeRecognizer(_Prediction("MH12AB1234", np.array([0.9] * 10, dtype=np.float32)))
    calls = _install_fast_ocr(monkeypatch, recognizer)
    ocr = FastPlateOcr(variant="cct-xs-v2-global-model", providers=("CPUExecutionProvider",))

    ocr.load()
    ocr.load()
    assert ocr.loaded
    assert calls == [
        {
            "hub_ocr_model": "cct-xs-v2-global-model",
            "device": "cpu",
            "providers": ("CPUExecutionProvider",),
        }
    ]
    assert ocr.info["name"] == "fast_plate_ocr"
    assert ocr.info["model"] == "cct-xs-v2-global-model"
    assert ocr.info["runtime"] == "fast-plate-ocr"
    assert ocr.info["input"] == {"height": 64, "width": 128, "colour": "RGB"}

    result = ocr.recognize(_image())
    assert result.text == "MH12AB1234"
    assert result.confidence == pytest.approx(0.9)
    assert result.char_confidences == pytest.approx((0.9,) * 10)
    assert recognizer.rgb is not None
    assert tuple(recognizer.rgb[0, 0]) == (30, 20, 10)

    ocr.unload()
    assert not ocr.loaded
    with pytest.raises(OcrError, match="not loaded"):
        ocr.recognize(_image())


def test_fast_plate_ocr_empty_and_short_confidence(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_fast_ocr(monkeypatch, _FakeRecognizer(_Prediction("", np.array([0.9]))))
    ocr = FastPlateOcr()
    ocr.load()
    empty = ocr.recognize(_image())
    assert empty.text == ""
    assert empty.confidence == 0.0
    assert empty.char_confidences == ()

    _install_fast_ocr(monkeypatch, _FakeRecognizer(_Prediction("MH12AB1234", np.array([0.9]))))
    short = FastPlateOcr()
    short.load()
    result = short.recognize(_image())
    assert result.text == "MH12AB1234"
    assert result.confidence == 0.0
    assert result.char_confidences == ()


def test_fast_plate_ocr_short_circuits_tiny_images(monkeypatch: pytest.MonkeyPatch) -> None:
    recognizer = _FakeRecognizer()
    _install_fast_ocr(monkeypatch, recognizer)
    ocr = FastPlateOcr()
    ocr.load()

    assert ocr.recognize(np.zeros((2, 2, 3), dtype=np.uint8)).text == ""
    assert recognizer.calls == 0


def test_fast_plate_ocr_failures_and_custom_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    recognizer = _FakeRecognizer()
    _install_fast_ocr(monkeypatch, recognizer)
    ocr = FastPlateOcr()
    ocr.load()
    recognizer.error = RuntimeError("onnx exploded")
    with pytest.raises(OcrError, match="inference failed: onnx exploded"):
        ocr.recognize(_image())

    _install_fast_ocr(monkeypatch, recognizer, load_error=RuntimeError("bad model"))
    broken = FastPlateOcr()
    with pytest.raises(OcrError, match="cannot load fast-plate-ocr"):
        broken.load()

    monkeypatch.setitem(sys.modules, "fast_plate_ocr", None)
    missing = FastPlateOcr()
    with pytest.raises(OcrError, match="anpr-fast"):
        missing.load()

    calls = _install_fast_ocr(monkeypatch, recognizer)
    custom = FastPlateOcr(
        onnx_model_path="plate.onnx",
        plate_config_path="plate.yaml",
        device="cpu",
    )
    custom.load()
    assert calls[0]["onnx_model_path"] == "plate.onnx"
    assert calls[0]["plate_config_path"] == "plate.yaml"


def test_fast_plate_ocr_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError, match="variant"):
        FastPlateOcr(variant=" ")
    with pytest.raises(ValueError, match="both onnx_model_path"):
        FastPlateOcr(onnx_model_path="plate.onnx")
    with pytest.raises(ValueError, match="both onnx_model_path"):
        FastPlateOcr(plate_config_path="plate.yaml")
    with pytest.raises(ValueError, match="device"):
        FastPlateOcr(device="tpu")  # type: ignore[arg-type]

    ocr = FastPlateOcr()
    with pytest.raises(ValueError, match="H, W, 3"):
        ocr.recognize(np.zeros((10, 10), dtype=np.uint8))
    with pytest.raises(ValueError, match="uint8"):
        ocr.recognize(np.zeros((10, 10, 3), dtype=np.float32))


class _FakeRapid:
    def __init__(self, result: object | None = None) -> None:
        self.result = result if result is not None else ([["MH12AB1234", 0.889]], [0.7])
        self.calls = 0
        self.kwargs: dict[str, object] | None = None
        self.error: Exception | None = None

    def __call__(self, image: object, **kwargs: object) -> object:
        self.calls += 1
        self.kwargs = kwargs
        if self.error is not None:
            raise self.error
        return self.result


def _install_rapidocr(
    monkeypatch: pytest.MonkeyPatch,
    engine: _FakeRapid,
    *,
    load_error: Exception | None = None,
) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []

    def factory(**kwargs: Any) -> _FakeRapid:
        calls.append(kwargs)
        if load_error is not None:
            raise load_error
        return engine

    module = types.ModuleType("rapidocr_onnxruntime")
    module.RapidOCR = factory  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "rapidocr_onnxruntime", module)
    return calls


def test_rapidocr_loads_and_reads(monkeypatch: pytest.MonkeyPatch) -> None:
    engine = _FakeRapid()
    calls = _install_rapidocr(monkeypatch, engine)
    ocr = RapidOcrEngine(text_score=0.30)

    ocr.load()
    ocr.load()
    assert ocr.loaded
    assert calls == [{}]
    assert ocr.info["name"] == "rapidocr"
    assert ocr.info["licence"] == "Apache-2.0"

    result = ocr.recognize(_image())
    assert result.text == "MH12AB1234"
    assert result.confidence == pytest.approx(0.889)
    assert result.char_confidences == ()
    assert engine.kwargs == {"use_det": False, "use_cls": False, "use_rec": True}

    ocr.unload()
    assert not ocr.loaded
    with pytest.raises(OcrError, match="not loaded"):
        ocr.recognize(_image())


def test_rapidocr_picks_best_result_and_filters(monkeypatch: pytest.MonkeyPatch) -> None:
    engine = _FakeRapid(
        (
            [
                ["LOW", 0.1],
                ["BEST", 0.8],
                ["WORSE", 0.5],
                ["BAD", "not-a-score"],
                "malformed",
                ["", 0.9],
            ],
            [0.1],
        )
    )
    _install_rapidocr(monkeypatch, engine)
    ocr = RapidOcrEngine(text_score=0.30)
    ocr.load()
    result = ocr.recognize(_image())
    assert result.text == "BEST"
    assert result.confidence == pytest.approx(0.8)

    engine.result = (None, None)
    empty = ocr.recognize(_image())
    assert empty.text == ""
    assert empty.confidence == 0.0


def test_rapidocr_short_circuits_tiny_images(monkeypatch: pytest.MonkeyPatch) -> None:
    engine = _FakeRapid()
    _install_rapidocr(monkeypatch, engine)
    ocr = RapidOcrEngine()
    ocr.load()

    assert ocr.recognize(np.zeros((2, 2, 3), dtype=np.uint8)).text == ""
    assert engine.calls == 0


def test_rapidocr_failures(monkeypatch: pytest.MonkeyPatch) -> None:
    engine = _FakeRapid()
    _install_rapidocr(monkeypatch, engine)
    ocr = RapidOcrEngine()
    ocr.load()
    engine.error = RuntimeError("rec exploded")
    with pytest.raises(OcrError, match="inference failed: rec exploded"):
        ocr.recognize(_image())

    _install_rapidocr(monkeypatch, engine, load_error=RuntimeError("bad models"))
    broken = RapidOcrEngine()
    with pytest.raises(OcrError, match="cannot load RapidOCR"):
        broken.load()

    monkeypatch.setitem(sys.modules, "rapidocr_onnxruntime", None)
    missing = RapidOcrEngine()
    with pytest.raises(OcrError, match="anpr-rapid"):
        missing.load()


def test_rapidocr_validation_and_registry() -> None:
    with pytest.raises(ValueError, match="text_score"):
        RapidOcrEngine(text_score=1.5)
    ocr = RapidOcrEngine()
    with pytest.raises(ValueError, match="H, W, 3"):
        ocr.recognize(np.zeros((10, 10), dtype=np.uint8))
    with pytest.raises(ValueError, match="uint8"):
        ocr.recognize(np.zeros((10, 10, 3), dtype=np.float64))

    assert isinstance(create_plate_ocr("fast_plate_ocr"), FastPlateOcr)
    assert isinstance(create_plate_ocr("rapidocr"), RapidOcrEngine)
    assert create_plate_ocr("fast_plate_ocr").info["model"] == DEFAULT_VARIANT
