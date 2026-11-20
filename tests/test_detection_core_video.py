"""Video sources, credential masking and benchmark frame sampling."""

from __future__ import annotations

from pathlib import Path

import pytest

from detection_core.benchmark.runner import load_video_samples
from detection_core.video import (
    OpenCVVideoSource,
    RTSPSource,
    VideoFileSource,
    VideoSourceError,
    WebcamSource,
    mask_source,
    open_source,
)


def test_video_file_reads_frames(sample_clip: Path) -> None:
    with VideoFileSource(sample_clip) as source:
        assert source.is_open
        assert not source.is_live
        assert source.fps == pytest.approx(10.0)
        assert source.frame_count == 30
        assert source.frame_size == (320, 240)
        packet = source.read()
        assert packet is not None
        assert packet.index == 0
        assert packet.image.shape == (240, 320, 3)
        assert packet.media_time_s is not None


def test_video_file_loops_when_requested(sample_clip: Path) -> None:
    with VideoFileSource(sample_clip, loop=True) as source:
        packets = [source.read() for _ in range(31)]
    assert all(packet is not None for packet in packets)
    assert packets[-1] is not None
    assert packets[-1].index == 30


def test_video_file_loop_is_ignored_for_live_sources(sample_clip: Path) -> None:
    source = VideoFileSource(sample_clip)
    assert source.is_live is False


def test_video_file_rejects_missing_path(tmp_path: Path) -> None:
    with pytest.raises(VideoSourceError, match="video file not found"):
        VideoFileSource(tmp_path / "missing.mp4")


def test_open_source_autodetects_a_file(sample_clip: Path) -> None:
    source = open_source(str(sample_clip))
    try:
        assert source.read() is not None
    finally:
        source.close()


def test_open_source_accepts_an_open_instance(sample_clip: Path) -> None:
    source = open_source(str(sample_clip))
    with source:
        assert source.read() is not None
    assert not source.is_open


def test_webcam_source_description() -> None:
    source = WebcamSource(0)
    assert source.is_live
    assert source.description == "webcam:0"


def test_rtsp_source_validates_url() -> None:
    with pytest.raises(ValueError):
        RTSPSource("http://example.com/stream")
    with pytest.raises(ValueError):
        RTSPSource("rtsp://")
    with pytest.raises(ValueError):
        RTSPSource("rtsp://host/stream", transport="carrier-pigeon")  # type: ignore[arg-type]


def test_rtsp_credentials_are_masked() -> None:
    source = RTSPSource("rtsp://operator:secret@10.0.0.5:554/live/main")
    assert "secret" not in source.description
    assert "operator" not in source.description
    assert source.description == "rtsp://10.0.0.5:554/live/main"


def test_mask_source_handles_plain_paths() -> None:
    assert mask_source("data/samples/sample.mp4") == "data/samples/sample.mp4"
    assert mask_source(2) == "webcam:2"


def test_load_video_samples_uses_evenly_spaced_frames(sample_clip: Path) -> None:
    samples = load_video_samples(str(sample_clip), count=5, scenario="clip")
    assert len(samples) == 5
    assert all(sample.scenario == "clip" for sample in samples)
    assert len({sample.label for sample in samples}) == 5
    assert all(sample.image.shape == (240, 320, 3) for sample in samples)


def test_load_video_samples_rejects_zero_count(sample_clip: Path) -> None:
    with pytest.raises(ValueError):
        load_video_samples(str(sample_clip), count=0)


def test_load_video_samples_reports_unreadable_source(tmp_path: Path) -> None:
    broken = tmp_path / "broken.mp4"
    broken.write_bytes(b"not a video")
    with pytest.raises(VideoSourceError):
        load_video_samples(str(broken), count=2)


def test_opencv_source_context_manager_does_not_reopen(sample_clip: Path) -> None:
    source = OpenCVVideoSource(str(sample_clip))
    with source:
        first = source.read()
        assert first is not None
        assert first.index == 0
        with source:
            second = source.read()
            assert second is not None
            assert second.index == 1
