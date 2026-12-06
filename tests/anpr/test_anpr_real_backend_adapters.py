"""Unit tests for the real detector adapters, with the runtimes stubbed out.

These tests never download weights or import ONNX Runtime/Cactus: the optional
runtime module is injected into ``sys.modules``.  The opt-in A-10 run against
the real runtimes lives in ``test_anpr_real_backends.py``.
"""

from __future__ import annotations

import sys
import types
from typing import Any, NamedTuple

import numpy as np
import pytest

from anpr_core.detect.fast_alpr import (
    DEFAULT_MODEL,
    FastAlprPlateDetector,
    map_detection_box,
)
from anpr_core.detect.mirage_plate import (
    MiragePlateDetector,
    is_plate_label,
    map_mirage_bbox,
)
from anpr_core.detect.registry import create_plate_detector
from anpr_core.errors import DetectorError
from ingrav_contracts.types import PRect


class _Box(NamedTuple):
    x1: float
    y1: float
    x2: float
    y2: float


class _Result:
    def __init__(
        self,
        box: object | None,
        confidence: object = 0.9,
        label: object = "license_plate",
    ) -> None:
        self.bounding_box = box
        self.confidence = confidence
        self.label = label


class _FakeModel:
    def __init__(self, results: list[object] | None = None) -> None:
        self.results = results or []
        self.calls = 0
        self.error: Exception | None = None

    def predict(self, image: object) -> list[object]:
        self.calls += 1
        if self.error is not None:
            raise self.error
        return self.results


def _install_open_image_models(
    monkeypatch: pytest.MonkeyPatch,
    model: _FakeModel,
    *,
    load_error: Exception | None = None,
) -> list[tuple[str, dict[str, Any]]]:
    calls: list[tuple[str, dict[str, Any]]] = []

    def create_detector(name: str, **options: Any) -> _FakeModel:
        calls.append((name, options))
        if load_error is not None:
            raise load_error
        return model

    module = types.ModuleType("open_image_models")
    module.create_detector = create_detector  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "open_image_models", module)
    return calls


def _image(width: int = 200, height: int = 100) -> np.ndarray:
    return np.zeros((height, width, 3), dtype=np.uint8)


def test_fast_alpr_loads_maps_and_clamps(monkeypatch: pytest.MonkeyPatch) -> None:
    model = _FakeModel(
        [
            _Result(_Box(10, 20, 60, 40), 0.92, "license_plate"),
            _Result(_Box(-10, -10, 260, 120), 0.8),  # clamped to the image
            _Result(_Box(80, 70, 70, 80)),  # degenerate
            _Result(_Box(10, 10, 20, 20), 1.5),  # invalid confidence
            _Result(None),  # malformed box
        ]
    )
    calls = _install_open_image_models(monkeypatch, model)
    detector = FastAlprPlateDetector(
        conf_thresh=0.25,
        providers=("CPUExecutionProvider",),
    )

    detector.load()
    detector.load()  # idempotent
    assert detector.loaded
    assert len(calls) == 1
    name, options = calls[0]
    assert name == DEFAULT_MODEL
    assert options["conf_thresh"] == 0.25
    assert options["providers"] == ("CPUExecutionProvider",)
    assert detector.info["name"] == "fast_alpr"
    assert detector.info["model"] == DEFAULT_MODEL
    assert detector.info["runtime"] == "open-image-models"
    assert detector.info["weights_committed"] is False

    detections = detector.detect(_image())
    assert [detection.box for detection in detections] == [
        PRect(10, 20, 60, 40),
        PRect(0, 0, 200, 100),
    ]
    assert detections[0].confidence == pytest.approx(0.92)
    assert detections[0].label == "license_plate"

    detector.unload()
    assert not detector.loaded
    with pytest.raises(DetectorError, match="not loaded"):
        detector.detect(_image())


def test_fast_alpr_short_circuits_tiny_images(monkeypatch: pytest.MonkeyPatch) -> None:
    model = _FakeModel([_Result(_Box(1, 1, 2, 2))])
    _install_open_image_models(monkeypatch, model)
    detector = FastAlprPlateDetector()
    detector.load()

    assert detector.detect(np.zeros((2, 2, 3), dtype=np.uint8)) == []
    assert model.calls == 0


def test_fast_alpr_inference_and_load_failures(monkeypatch: pytest.MonkeyPatch) -> None:
    model = _FakeModel()
    _install_open_image_models(monkeypatch, model)
    detector = FastAlprPlateDetector()
    detector.load()
    model.error = RuntimeError("onnx exploded")
    with pytest.raises(DetectorError, match="inference failed: onnx exploded"):
        detector.detect(_image())

    _install_open_image_models(monkeypatch, model, load_error=RuntimeError("bad weights"))
    broken = FastAlprPlateDetector()
    with pytest.raises(DetectorError, match="cannot load fast-alpr plate detector"):
        broken.load()

    monkeypatch.setitem(sys.modules, "open_image_models", None)
    missing = FastAlprPlateDetector()
    with pytest.raises(DetectorError, match=r"anpr-fast"):
        missing.load()


def test_fast_alpr_validation_and_pure_helpers() -> None:
    with pytest.raises(ValueError, match="conf_thresh"):
        FastAlprPlateDetector(conf_thresh=1.5)
    with pytest.raises(ValueError, match="model"):
        FastAlprPlateDetector(model="  ")

    detector = FastAlprPlateDetector()
    with pytest.raises(ValueError, match="H, W, 3"):
        detector.detect(np.zeros((10, 10), dtype=np.uint8))
    with pytest.raises(ValueError, match="uint8"):
        detector.detect(np.zeros((10, 10, 3), dtype=np.float32))

    assert map_detection_box(_Box(1, 2, 30, 40), 100, 100) == PRect(1, 2, 30, 40)
    assert map_detection_box(_Box(-5, -5, 500, 500), 100, 100) == PRect(0, 0, 100, 100)
    assert map_detection_box(_Box(30, 20, 20, 30), 100, 100) is None
    assert map_detection_box(_Box(float("nan"), 0, 10, 10), 100, 100) is None
    assert map_detection_box(None, 100, 100) is None
    assert map_detection_box(_Box(0, 0, 10, 10), 0, 100) is None


class _FakeVision:
    def __init__(self, result: object | None = None) -> None:
        self.result = result or {"objects": []}
        self.calls = 0
        self.options: dict[str, object] | None = None
        self.error: Exception | None = None

    def describe(self, image: object, *, options: dict[str, object] | None = None) -> object:
        self.calls += 1
        self.options = options
        if self.error is not None:
            raise self.error
        return self.result


def _install_cactus(
    monkeypatch: pytest.MonkeyPatch,
    vision: _FakeVision,
    *,
    load_error: Exception | None = None,
) -> list[str | None]:
    weights_seen: list[str | None] = []

    def factory(weights: str | None = None) -> _FakeVision:
        weights_seen.append(weights)
        if load_error is not None:
            raise load_error
        return vision

    module = types.ModuleType("cactus")
    module.__version__ = "9.9.9"  # type: ignore[attr-defined]
    module.Mirage = factory  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "cactus", module)
    return weights_seen


def test_mirage_filters_plate_labels_and_maps_boxes(monkeypatch: pytest.MonkeyPatch) -> None:
    vision = _FakeVision(
        {
            "objects": [
                {"name": "license plate", "bbox": [550, 928, 814, 990], "score": 0.669},
                {"name": "number_plate", "bbox": [0, 0, 500, 1000], "score": 0.5},
                {"name": "car", "bbox": [0, 0, 1000, 1000], "score": 0.9},
                {"name": "bumper", "bbox": [0, 0, 1000, 1000], "score": 0.9},
                {"name": "plate", "bbox": [10, 10, 5, 20], "score": 0.9},
                {"name": "license plate", "bbox": [0, 0, 100, 100], "score": 2.0},
                {"name": "license plate", "bbox": [float("nan"), 0, 10, 10], "score": 0.5},
                {"name": "license plate", "bbox": [1, 2, 3]},
                "not-a-dict",
            ]
        }
    )
    weights_seen = _install_cactus(monkeypatch, vision)
    detector = MiragePlateDetector(conf=0.2, max_objects=12, weights="mirage.cact")

    detector.load()
    detector.load()
    assert detector.loaded
    assert weights_seen == ["mirage.cact"]
    assert detector.info["name"] == "mirage"
    assert detector.info["runtime_version"] == "9.9.9"

    detections = detector.detect(_image(300, 100))
    assert [detection.box for detection in detections] == [
        PRect(165, 93, 244, 99),
        PRect(0, 0, 150, 100),
    ]
    assert detections[0].confidence == pytest.approx(0.669)
    assert detections[0].label == "plate"
    assert vision.options == {
        "sections": ["objects"],
        "fields": ["bbox", "score"],
        "conf": 0.2,
        "max_objects": 12,
    }

    detector.unload()
    assert not detector.loaded
    with pytest.raises(DetectorError, match="not loaded"):
        detector.detect(_image())


def test_mirage_short_circuits_tiny_images(monkeypatch: pytest.MonkeyPatch) -> None:
    vision = _FakeVision({"objects": []})
    _install_cactus(monkeypatch, vision)
    detector = MiragePlateDetector()
    detector.load()

    assert detector.detect(np.zeros((2, 2, 3), dtype=np.uint8)) == []
    assert vision.calls == 0


def test_mirage_inference_and_load_failures(monkeypatch: pytest.MonkeyPatch) -> None:
    vision = _FakeVision()
    _install_cactus(monkeypatch, vision)
    detector = MiragePlateDetector()
    detector.load()
    vision.error = RuntimeError("cactus exploded")
    with pytest.raises(DetectorError, match="inference failed: cactus exploded"):
        detector.detect(_image())

    _install_cactus(monkeypatch, vision, load_error=RuntimeError("bad archive"))
    broken = MiragePlateDetector()
    with pytest.raises(DetectorError, match="cannot load Mirage plate detector"):
        broken.load()

    monkeypatch.setitem(sys.modules, "cactus", None)
    missing = MiragePlateDetector()
    with pytest.raises(DetectorError, match="mirage"):
        missing.load()


def test_mirage_validation_and_pure_helpers() -> None:
    with pytest.raises(ValueError, match="conf"):
        MiragePlateDetector(conf=-0.1)
    with pytest.raises(ValueError, match="max_objects"):
        MiragePlateDetector(max_objects=0)
    with pytest.raises(ValueError, match="weights"):
        MiragePlateDetector(weights=" ")

    detector = MiragePlateDetector()
    with pytest.raises(ValueError, match="H, W, 3"):
        detector.detect(np.zeros((10, 10), dtype=np.uint8))
    with pytest.raises(ValueError, match="uint8"):
        detector.detect(np.zeros((10, 10, 3), dtype=np.float64))

    for label in ("license plate", "License_Plate", "NUMBER-PLATE", " plate "):
        assert is_plate_label(label)
    for label in ("car", "bumper", "", None, "license plates"):
        assert not is_plate_label(label)

    assert map_mirage_bbox([0, 0, 1000, 1000], 30, 20) == PRect(0, 0, 30, 20)
    assert map_mirage_bbox([-10, -10, 2000, 2000], 30, 20) == PRect(0, 0, 30, 20)
    assert map_mirage_bbox([500, 500, 400, 600], 30, 20) is None
    assert map_mirage_bbox([0, 0, 10], 30, 20) is None
    assert map_mirage_bbox("bad", 30, 20) is None
    assert map_mirage_bbox([0, 0, 0, 0], 30, 20) is None
    assert map_mirage_bbox([0, 0, 10, 10], 0, 20) is None


def test_registry_builds_real_candidates_without_loading_runtime() -> None:
    detector = create_plate_detector("fast_alpr", conf_thresh=0.5)
    assert isinstance(detector, FastAlprPlateDetector)
    assert not detector.loaded
    assert detector.info["conf_thresh"] == 0.5

    mirage = create_plate_detector("mirage", conf=0.25, max_objects=5)
    assert isinstance(mirage, MiragePlateDetector)
    assert not mirage.loaded
    assert mirage.info["conf"] == 0.25
