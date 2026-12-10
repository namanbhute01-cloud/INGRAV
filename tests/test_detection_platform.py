"""Tests for the Module 02 target layout: preprocess, postprocess, gate and service."""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest

from ingrav.contracts.types import PRect
from ingrav.foundation.detection.backends.fake import FakeBackend
from ingrav.foundation.detection.gate import FrameGate, GatePolicy
from ingrav.foundation.detection.loader import backend_for_entry
from ingrav.foundation.detection.postprocess.filters import filter_detections
from ingrav.foundation.detection.preprocess.resize import adaptive_imgsz
from ingrav.foundation.detection.registry import ModelEntry
from ingrav.foundation.detection.service import DetectionService, DetectionServiceBusy
from ingrav.foundation.detection.types import Detection, FrameImage

BLACK = np.zeros((64, 64, 3), dtype=np.uint8)
WHITE = np.full((64, 64, 3), 255, dtype=np.uint8)


def test_adaptive_imgsz_tracks_crop_scale() -> None:
    assert adaptive_imgsz(100, 80) == 320
    assert adaptive_imgsz(700, 500) == 704
    assert adaptive_imgsz(2000, 1000) == 960
    with pytest.raises(ValueError):
        adaptive_imgsz(0, 10)


def test_postprocess_filters_by_class_confidence_and_size() -> None:
    detections = [
        Detection(PRect(0, 0, 20, 20), 0.9, "truck"),
        Detection(PRect(0, 0, 20, 20), 0.4, "truck"),
        Detection(PRect(0, 0, 4, 4), 0.9, "car"),
        Detection(PRect(0, 0, 20, 20), 0.9, "bus"),
    ]
    kept = filter_detections(detections, classes=["truck"], min_conf=0.5, min_box_px=8)
    assert [(item.class_name, item.conf) for item in kept] == [("truck", 0.9)]
    with pytest.raises(ValueError):
        filter_detections(detections, min_conf=1.2)


def test_gate_samples_motion_and_keepalive() -> None:
    gate = FrameGate(GatePolicy(every_n=2, motion_min_pct=0.0, keepalive_s=100.0))
    assert gate.update(BLACK, now_s=0.0).reason == "first"
    assert gate.update(BLACK, now_s=0.1).process is False
    assert gate.update(BLACK, now_s=0.2).reason == "sampled"

    motion_gate = FrameGate(GatePolicy(motion_min_pct=0.5, keepalive_s=100.0))
    assert motion_gate.update(BLACK, now_s=0.0).reason == "first"
    assert motion_gate.update(BLACK, now_s=0.1).process is False
    assert motion_gate.update(WHITE, now_s=0.2).reason == "motion"

    keepalive_gate = FrameGate(GatePolicy(motion_min_pct=0.5, keepalive_s=0.0))
    assert keepalive_gate.update(BLACK, now_s=0.0).reason == "first"
    assert keepalive_gate.update(BLACK, now_s=0.1).reason == "keepalive"

    busy_gate = FrameGate(GatePolicy(motion_min_pct=0.5, keepalive_s=100.0))
    busy_gate.update(BLACK, now_s=0.0)
    assert busy_gate.update(BLACK, now_s=0.1, busy=True).process is True


def test_loader_builds_the_registered_backend() -> None:
    entry = ModelEntry(model_id="scripted", backend="fake", classes=("truck",))
    backend = backend_for_entry(entry)
    assert backend.name == "fake"


def test_detection_service_returns_results_and_counts() -> None:
    detection = Detection(PRect(0, 0, 10, 10), 0.9, "truck")
    service = DetectionService(FakeBackend(detections=[detection]), max_queue=2)
    service.start()
    futures = [service.submit(BLACK) for _ in range(2)]
    results = [future.result(timeout=2.0) for future in futures]
    assert all(result.count == 1 for result in results)
    service.stop()
    stats = service.stats()
    assert stats.submitted == 2
    assert stats.completed == 2
    assert stats.failed == 0
    assert stats.running is False


def test_detection_service_rejects_when_queue_is_full() -> None:
    started = threading.Event()
    release = threading.Event()

    def script(_image: FrameImage, _calls: int) -> list[Detection]:
        started.set()
        release.wait(2.0)
        return []

    backend = FakeBackend(script=script)
    service = DetectionService(backend, max_queue=1)
    service.start()
    first = service.submit(BLACK)
    assert started.wait(2.0)
    second = service.submit(BLACK)
    with pytest.raises(DetectionServiceBusy):
        service.submit(BLACK)
    release.set()
    assert first.result(timeout=2.0).count == 0
    assert second.result(timeout=2.0).count == 0
    service.stop()
    assert service.stats().rejected == 1


def test_detection_service_fails_futures_on_backend_error() -> None:
    service = DetectionService(FakeBackend(fail_on_detect=True), max_queue=1)
    service.start()
    with pytest.raises(RuntimeError):
        service.submit(BLACK).result(timeout=2.0)
    time.sleep(0.05)
    service.stop()
    assert service.stats().failed == 1
