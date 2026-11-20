"""Crop → detect → map pipeline with scripted backends."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from detection_core.detection import BackendError, FakeBackend
from detection_core.pipeline import DetectionPipeline, PipelineConfig
from detection_core.types import Detection, FrameImage, ROIConfig
from detection_core.video import VideoFileSource
from industrial_vision.core.types import PRect


def _frame(width: int = 100, height: int = 100) -> FrameImage:
    return np.full((height, width, 3), 30, dtype=np.uint8)


def test_pipeline_maps_crop_detection_to_full_frame() -> None:
    backend = FakeBackend(
        name="scripted",
        detections=[Detection(box=PRect(5, 5, 25, 25), conf=0.9, class_name="truck")],
    )
    pipeline = DetectionPipeline(
        backend,
        PipelineConfig(roi=ROIConfig(x=0.25, y=0.25, w=0.5, h=0.5)),
    )
    result = pipeline.detect_frame(_frame())
    assert backend.loaded
    assert result.backend == "scripted"
    assert result.crop_box == PRect(25, 25, 75, 75)
    assert result.imgsz == 320
    assert len(result.detections) == 1
    assert result.detections[0].box == PRect(30, 30, 50, 50)
    assert result.latency_ms >= 0.0


def test_pipeline_never_sends_the_full_frame_to_the_backend() -> None:
    received: list[tuple[int, ...]] = []

    def script(image: FrameImage, _call: int) -> list[Detection]:
        received.append(image.shape)
        return []

    pipeline = DetectionPipeline(
        FakeBackend(script=script),
        PipelineConfig(roi=ROIConfig(x=0.4, y=0.4, w=0.2, h=0.2)),
    )
    pipeline.detect_frame(_frame(200, 200))
    assert received == [(40, 40, 3)]


def test_pipeline_uses_imgsz_from_crop_side() -> None:
    pipeline = DetectionPipeline(
        FakeBackend(),
        PipelineConfig(roi=ROIConfig(), imgsz_min=320, imgsz_max=960),
    )
    result = pipeline.detect_frame(_frame(1280, 720))
    assert result.imgsz == 960
    assert result.crop_box == PRect(0, 0, 1280, 720)


def test_pipeline_propagates_load_failure() -> None:
    pipeline = DetectionPipeline(FakeBackend(fail_on_load=True))
    with pytest.raises(BackendError):
        pipeline.detect_frame(_frame())


def test_pipeline_propagates_inference_failure() -> None:
    pipeline = DetectionPipeline(FakeBackend(fail_on_detect=True))
    with pytest.raises(BackendError):
        pipeline.detect_frame(_frame())


def test_pipeline_run_source_stops_at_max_frames(sample_clip: Path) -> None:
    pipeline = DetectionPipeline(FakeBackend())
    with VideoFileSource(sample_clip) as source:
        pairs = list(pipeline.run_source(source, max_frames=3))
    assert [packet.index for packet, _result in pairs] == [0, 1, 2]


def test_pipeline_run_source_drains_a_file(sample_clip: Path) -> None:
    pipeline = DetectionPipeline(FakeBackend())
    with VideoFileSource(sample_clip) as source:
        pairs = list(pipeline.run_source(source))
    assert len(pairs) == 30
    assert pairs[-1][0].index == 29
