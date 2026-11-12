"""Camera reader tests, including T-10 reconnect and T-11 reader lag."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from industrial_vision.camera.frame_reader import FrameReader, ReaderState
from industrial_vision.camera.stream import (
    FrameImage,
    FrameSource,
    FrameSourceError,
    OpenCVFrameSource,
)
from industrial_vision.config import SourceConfig


class FakeSource(FrameSource):
    """Scripted source used to exercise the reader without OpenCV threads."""

    def __init__(
        self,
        *,
        live: bool = True,
        frame_limit: int | None = None,
        fps: float = 100.0,
        frame_size: tuple[int, int] = (64, 48),
        grab_sleep_s: float = 0.0005,
        open_error: Exception | None = None,
    ) -> None:
        self.live = live
        self.frame_limit = frame_limit
        self.reported_fps = fps
        self.size = frame_size
        self.grab_sleep_s = grab_sleep_s
        self.open_error = open_error
        self.opened = False
        self.closed = False
        self.grabbed = 0
        self.block_next = threading.Event()
        self.release_block = threading.Event()
        self.blocked = threading.Event()
        self._frame = np.zeros((frame_size[1], frame_size[0], 3), dtype=np.uint8)

    def open(self) -> None:
        if self.open_error is not None:
            raise self.open_error
        self.opened = True

    def grab(self) -> bool:
        if not self.opened:
            return False
        if self.frame_limit is not None and self.grabbed >= self.frame_limit:
            return False
        if self.grab_sleep_s:
            time.sleep(self.grab_sleep_s)
        if self.block_next.is_set():
            self.blocked.set()
            self.release_block.wait(5.0)
            self.block_next.clear()
            if not self.opened:
                return False
        self.grabbed += 1
        self._frame = np.full(
            (self.size[1], self.size[0], 3),
            self.grabbed % 255,
            dtype=np.uint8,
        )
        return True

    def retrieve(self) -> FrameImage | None:
        if not self.opened:
            return None
        return self._frame.copy()

    def close(self) -> None:
        self.opened = False
        self.closed = True

    @property
    def description(self) -> str:
        return "fake-source"

    @property
    def is_live(self) -> bool:
        return self.live

    @property
    def fps(self) -> float:
        return self.reported_fps

    @property
    def frame_size(self) -> tuple[int, int] | None:
        return self.size

    @property
    def frame_count(self) -> int:
        return 0

    @property
    def media_time_s(self) -> float | None:
        return 0.0


def wait_for(predicate: Callable[[], bool], timeout_s: float = 3.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.005)
    return False


def live_capture_threads() -> list[threading.Thread]:
    return [thread for thread in threading.enumerate() if thread.name.startswith("capture-")]


def test_t10_reader_reconnects_after_source_failure() -> None:
    sources: list[FakeSource] = []

    def factory() -> FakeSource:
        source = FakeSource(frame_limit=3 if not sources else None)
        sources.append(source)
        return source

    reader = FrameReader(
        factory,
        source_name="fake",
        backoff_schedule=(0.01, 0.02),
        capture_interval_s=0.001,
    )
    reader.start()
    try:
        assert wait_for(lambda: len(sources) >= 2 and reader.health().frames_captured >= 6), (
            "reader did not recover after the scripted source failure"
        )
        health = reader.health()
        assert health.state is ReaderState.CONNECTED
        assert health.reconnect_attempts >= 1
        assert sources[0].closed is True
        packet = reader.latest_frame()
        assert packet is not None
        assert packet.seq >= 6
    finally:
        reader.stop()

    assert live_capture_threads() == []


def test_t11_latest_frame_stays_fresh_with_slow_consumer() -> None:
    source = FakeSource(grab_sleep_s=0.0002)
    reader = FrameReader(
        lambda: source,
        source_name="fake-fast",
        backoff_schedule=(0.01,),
        capture_interval_s=0.001,
    )
    reader.start()
    try:
        assert reader.wait_until_connected(2.0)
        time.sleep(0.20)

        packet = reader.latest_frame()
        assert packet is not None
        assert packet.seq > 10
        # A queueing reader would be ~200 ms behind here.
        assert packet.age_s < 0.10

        last_seq = packet.seq
        for _ in range(4):
            time.sleep(0.05)
            newer = reader.latest_frame()
            assert newer is not None
            assert newer.seq > last_seq
            assert newer.age_s < 0.10
            last_seq = newer.seq

        health = reader.health()
        assert health.frames_dropped > 0
        assert health.frames_captured > health.frames_decoded
    finally:
        reader.stop()


def test_cached_frame_and_health_do_not_block_on_stalled_grab() -> None:
    source = FakeSource(grab_sleep_s=0.001)
    reader = FrameReader(
        lambda: source,
        source_name="fake-stalled",
        backoff_schedule=(0.01,),
    )
    reader.start()
    try:
        assert reader.wait_until_connected(2.0)
        packet = reader.latest_frame()
        assert packet is not None

        source.block_next.set()
        assert source.blocked.wait(2.0), "fake source did not enter its blocking grab"

        started = time.monotonic()
        cached = reader.latest_frame()
        cached_elapsed = time.monotonic() - started
        assert cached is not None
        assert cached.seq == packet.seq
        assert cached_elapsed < 0.1

        started = time.monotonic()
        health = reader.health()
        health_elapsed = time.monotonic() - started
        assert health.state is ReaderState.CONNECTED
        assert health_elapsed < 0.1
    finally:
        source.release_block.set()
        reader.stop()


def test_file_source_loops_without_reconnect_backoff() -> None:
    sources: list[FakeSource] = []

    def factory() -> FakeSource:
        source = FakeSource(live=False, frame_limit=4, fps=1000.0, grab_sleep_s=0.0001)
        sources.append(source)
        return source

    reader = FrameReader(
        factory,
        source_name="fake-file",
        loop=True,
        pace="max",
        backoff_schedule=(0.01,),
        capture_interval_s=0.0005,
    )
    reader.start()
    try:
        assert wait_for(lambda: len(sources) >= 3 and reader.health().frames_captured >= 8)
        assert reader.health().reconnect_attempts == 0
        assert reader.health().state is ReaderState.CONNECTED
    finally:
        reader.stop()


def test_file_source_reports_end_of_stream_when_loop_disabled() -> None:
    source = FakeSource(live=False, frame_limit=3, grab_sleep_s=0.0001)
    reader = FrameReader(
        lambda: source,
        source_name="fake-eof",
        loop=False,
        pace="max",
        backoff_schedule=(0.01,),
        capture_interval_s=0.0005,
    )
    reader.start()
    try:
        assert wait_for(lambda: reader.health().state is ReaderState.DOWN)
        health = reader.health()
        assert health.last_error == "end of stream"
        assert health.frames_captured == 3
    finally:
        reader.stop()


def test_open_failure_is_retried_and_reported() -> None:
    reader = FrameReader(
        lambda: (_ for _ in ()).throw(FrameSourceError("camera offline")),
        source_name="fake-down",
        backoff_schedule=(0.005,),
    )
    reader.start()
    try:
        assert wait_for(lambda: reader.health().reconnect_attempts >= 2)
        health = reader.health()
        assert health.state is ReaderState.RECONNECTING
        assert health.connected is False
        assert health.last_error is not None
        assert "camera offline" in health.last_error
    finally:
        reader.stop()


def test_stop_interrupts_reconnect_backoff_promptly() -> None:
    reader = FrameReader(
        lambda: (_ for _ in ()).throw(FrameSourceError("offline")),
        source_name="fake-backoff",
        backoff_schedule=(5.0,),
    )
    reader.start()
    time.sleep(0.05)
    started = time.monotonic()
    reader.stop(timeout_s=1.0)
    assert time.monotonic() - started < 1.0
    assert live_capture_threads() == []


def test_start_is_idempotent_and_stop_joins_thread() -> None:
    source = FakeSource()
    reader = FrameReader(lambda: source, source_name="fake-idempotent")
    reader.start()
    reader.start()
    assert reader.wait_until_connected(2.0)
    reader.stop(timeout_s=2.0)
    reader.stop(timeout_s=2.0)
    assert live_capture_threads() == []


def test_reader_rejects_invalid_settings() -> None:
    source = FakeSource()
    with pytest.raises(ValueError):
        FrameReader(lambda: source, source_name="x", stall_timeout_s=0)
    with pytest.raises(ValueError):
        FrameReader(lambda: source, source_name="x", capture_interval_s=0)
    with pytest.raises(ValueError):
        FrameReader(lambda: source, source_name="x", backoff_schedule=())


def test_opencv_source_reads_file(sample_clip: Path) -> None:
    source = OpenCVFrameSource(
        SourceConfig(type="file", url=str(sample_clip), loop=True, pace="realtime")
    )
    source.open()
    try:
        assert source.is_live is False
        assert source.fps == pytest.approx(10.0)
        assert source.frame_size == (320, 240)
        assert source.grab() is True
        frame = source.retrieve()
        assert frame is not None
        assert frame.shape == (240, 320, 3)
        assert source.media_time_s is not None
        assert source.media_time_s >= 0.0
    finally:
        source.close()
    assert source.grab() is False


def test_opencv_source_reports_missing_file(tmp_path: Path) -> None:
    source = OpenCVFrameSource(SourceConfig(type="file", url=str(tmp_path / "missing.mp4")))
    with pytest.raises(FrameSourceError, match="not found"):
        source.open()
