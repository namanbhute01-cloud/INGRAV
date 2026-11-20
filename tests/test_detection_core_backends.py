"""Backend factory, validation and optional real-model smoke tests."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import numpy as np
import pytest

from detection_core.detection import (
    BackendError,
    BackendUnavailableError,
    FakeBackend,
    MirageBackend,
    YoloBackend,
    create_backend,
)
from detection_core.detection.base import canonical_class
from detection_core.pipeline import DetectionPipeline, PipelineConfig
from detection_core.types import FrameImage, ROIConfig
from industrial_vision.core.types import PRect


def _truck_like_frame(width: int = 640, height: int = 480) -> FrameImage:
    frame = np.full((height, width, 3), 90, dtype=np.uint8)
    frame[120:400, 160:480] = (40, 120, 210)
    frame[160:220, 200:280] = (210, 230, 240)
    return frame


def test_create_backend_types_and_validation() -> None:
    assert isinstance(create_backend("fake"), FakeBackend)
    assert isinstance(create_backend("yolo"), YoloBackend)
    assert isinstance(create_backend("mirage"), MirageBackend)
    with pytest.raises(BackendError):
        create_backend("nope")


def test_fake_backend_load_unload_and_script() -> None:
    backend = FakeBackend(detections=[])
    assert not backend.loaded
    with pytest.raises(BackendError):
        backend.detect(_truck_like_frame())
    backend.load()
    assert backend.loaded
    assert backend.detect(_truck_like_frame()) == []
    backend.unload()
    assert not backend.loaded
    assert backend.info.model == "scripted"


def test_yolo_constructor_validation() -> None:
    with pytest.raises(ValueError):
        YoloBackend(classes=())
    with pytest.raises(ValueError):
        YoloBackend(conf=0.0)
    with pytest.raises(ValueError):
        YoloBackend(imgsz=650)
    backend = YoloBackend()
    assert backend.name == "yolo"
    assert backend.info.classes == ("truck", "bus", "car")


def test_mirage_constructor_validation() -> None:
    with pytest.raises(ValueError):
        MirageBackend(conf=1.5)
    with pytest.raises(ValueError):
        MirageBackend(max_objects=0)
    with pytest.raises(ValueError):
        MirageBackend(max_objects=501)
    backend = MirageBackend()
    assert backend.name == "mirage"
    assert backend.info.extra["conf"] == 0.10


def test_canonical_class_aliases() -> None:
    assert canonical_class("lorry", ("truck", "bus")) == "truck"
    assert canonical_class("semi truck", ("truck",)) == "truck"
    assert canonical_class("coach", ("bus",)) == "bus"
    assert canonical_class("sports car", ("car",)) == "car"
    assert canonical_class("person", ("truck", "bus")) is None
    assert canonical_class("forklift", ()) == "forklift"
    assert canonical_class("   ", ("truck",)) is None


@pytest.mark.slow
def test_yolo_real_inference_on_crop() -> None:
    weights = Path("yolo26n.pt")
    if not weights.is_file():
        pytest.skip("yolo26n.pt is not present")
    backend = YoloBackend(weights, classes=("truck", "bus", "car"), conf=0.05)
    pipeline = DetectionPipeline(backend, PipelineConfig(roi=ROIConfig()))
    frame = _truck_like_frame()
    try:
        result = pipeline.detect_frame(frame)
    finally:
        backend.unload()
    assert result.backend == "yolo"
    assert result.latency_ms > 0
    for detection in result.detections:
        assert 0 <= detection.box.x0 < detection.box.x1 <= frame.shape[1]
        assert 0 <= detection.box.y0 < detection.box.y1 <= frame.shape[0]


@pytest.mark.slow
def test_mirage_real_inference_on_crop(monkeypatch: pytest.MonkeyPatch) -> None:
    if importlib.util.find_spec("cactus") is None:
        pytest.skip("cactus-compute is not installed")
    monkeypatch.setenv("CACTUS_TELEMETRY", "0")
    backend = MirageBackend(classes=(), conf=0.1, max_objects=5)
    frame = _truck_like_frame()
    try:
        backend.load()
        detections = backend.detect(frame, imgsz=640)
    finally:
        backend.unload()
    assert isinstance(detections, list)
    for detection in detections:
        assert isinstance(detection.box, PRect)
        assert detection.box.x0 >= 0
        assert detection.box.y1 <= frame.shape[0]


@pytest.mark.slow
def test_mirage_missing_runtime_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = MirageBackend()
    real_import = __import__

    def fail_import(name: str, *args: object, **kwargs: object):
        if name == "cactus":
            raise ImportError("simulated missing cactus")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr("builtins.__import__", fail_import)
    try:
        with pytest.raises(BackendUnavailableError):
            backend.load()
    finally:
        os.environ.pop("CACTUS_TELEMETRY", None)
