"""Module 01 adapters: image folders, push sources and factory selection."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from ingrav.foundation.video_source import (
    FrameSourceError,
    ImageDirectoryFrameSource,
    OpenCVFrameSource,
    PushFrameSource,
    create_source,
)
from ingrav.foundation.video_source.adapters import file as file_adapter
from ingrav.foundation.video_source.adapters import rtsp as rtsp_adapter
from ingrav.foundation.video_source.adapters import url as url_adapter
from ingrav.foundation.video_source.adapters import webcam as webcam_adapter
from ingrav.foundation.video_source.engines.opencv import OpenCVEngineSource
from ingrav.foundation.video_source.reconnect import DEFAULT_BACKOFF_S, backoff_delay
from ingrav.runtime.config import CameraConfig, SourceConfig


def _image(path: Path, value: int) -> None:
    image = np.full((8, 12, 3), value, dtype=np.uint8)
    assert cv2.imwrite(str(path), image)


def _camera(source: SourceConfig) -> CameraConfig:
    return CameraConfig(
        id="CAM_01",
        name="Main gate",
        source=source,
        default_roi={"x": 0.1, "y": 0.1, "w": 0.5, "h": 0.5},
    )


def test_image_directory_reads_natural_order(tmp_path: Path) -> None:
    for name, value in (("frame10.png", 10), ("frame2.png", 2), ("frame1.png", 1)):
        _image(tmp_path / name, value)
    (tmp_path / "notes.txt").write_text("ignore me")

    source = ImageDirectoryFrameSource(
        SourceConfig(type="image_dir", url=str(tmp_path), loop=False)
    )
    source.open()
    assert source.frame_count == 3
    assert source.is_live is False

    frames = []
    while source.grab():
        image = source.retrieve()
        assert image is not None
        frames.append(int(image[0, 0, 0]))
    assert frames == [1, 2, 10]
    assert source.retrieve() is None
    source.close()


def test_image_directory_loops_when_configured(tmp_path: Path) -> None:
    _image(tmp_path / "one.png", 5)
    source = ImageDirectoryFrameSource(SourceConfig(type="image_dir", url=str(tmp_path)))
    source.open()
    assert source.grab() is True
    assert source.retrieve() is not None
    assert source.grab() is True
    assert source.retrieve() is not None
    assert source.media_time_s is None
    source.close()


def test_image_directory_errors(tmp_path: Path) -> None:
    missing = ImageDirectoryFrameSource(
        SourceConfig(type="image_dir", url=str(tmp_path / "missing"))
    )
    with pytest.raises(FrameSourceError, match="does not exist"):
        missing.open()

    empty = ImageDirectoryFrameSource(SourceConfig(type="image_dir", url=str(tmp_path)))
    with pytest.raises(FrameSourceError, match="contains no images"):
        empty.open()


def test_push_source_keeps_only_the_newest_frame() -> None:
    source = PushFrameSource()
    source.open()
    assert source.grab() is False
    source.push(np.zeros((6, 9, 3), dtype=np.uint8))
    source.push(np.ones((6, 9, 3), dtype=np.uint8))
    assert source.grab() is True
    latest = source.retrieve()
    assert latest is not None
    assert int(latest[0, 0, 0]) == 1
    assert source.frame_size == (9, 6)
    assert source.retrieve() is None
    source.close()
    source.push(np.zeros((2, 2, 3), dtype=np.uint8))
    assert source.grab() is False


def test_factory_selects_the_adapter(tmp_path: Path) -> None:
    image_source = create_source(_camera(SourceConfig(type="image_dir", url=str(tmp_path))))
    assert isinstance(image_source, ImageDirectoryFrameSource)

    push_source = create_source(_camera(SourceConfig(type="push")))
    assert isinstance(push_source, PushFrameSource)

    webcam = create_source(_camera(SourceConfig(type="webcam", url=0)))
    assert isinstance(webcam, OpenCVFrameSource)

    url_source = create_source(
        _camera(SourceConfig(type="url", url="http://camera.local:8080/video"))
    )
    assert isinstance(url_source, OpenCVFrameSource)
    assert url_source.is_live is True
    assert image_source.is_live is False


def test_url_source_passes_non_http_schemes_through() -> None:
    source = OpenCVFrameSource(SourceConfig(type="url", url="rtmp://camera.local/live/stream"))
    assert source._resolve_target() == "rtmp://camera.local/live/stream"


@pytest.mark.parametrize(
    "source",
    [
        {"type": "image_dir"},
        {"type": "image_dir", "url": "  "},
        {"type": "url", "url": "not-a-url"},
        {"type": "push", "url": "unused"},
    ],
)
def test_source_requirements_reject_invalid_values(source: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        SourceConfig(**source)


def test_reconnect_backoff_is_bounded_and_monotonic() -> None:
    assert backoff_delay(DEFAULT_BACKOFF_S, 0) == 1.0
    assert backoff_delay(DEFAULT_BACKOFF_S, 3) == 8.0
    assert backoff_delay(DEFAULT_BACKOFF_S, 99) == 30.0
    with pytest.raises(ValueError):
        backoff_delay((), 0)
    with pytest.raises(ValueError):
        backoff_delay(DEFAULT_BACKOFF_S, -1)


def test_target_adapter_modules_name_the_shared_opencv_source() -> None:
    assert rtsp_adapter.RTSPFrameSource is OpenCVFrameSource
    assert url_adapter.URLFrameSource is OpenCVFrameSource
    assert file_adapter.FileFrameSource is OpenCVFrameSource
    assert webcam_adapter.WebcamFrameSource is OpenCVFrameSource
    assert OpenCVEngineSource is OpenCVFrameSource
