"""Async live-tracklet recorder: bounded queue, closing, fail-soft writes."""

from __future__ import annotations

import time
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from ingrav.apps.tracklet_storage import TrackletRecorder
from ingrav.capabilities.tracking import TrackedDetection, TrackletJournal
from ingrav.contracts.types import PRect
from ingrav.foundation.detection.types import Detection
from ingrav.foundation.storage.database import RecordStore
from ingrav.foundation.video_source.manager import FramePacket

BASE = datetime(2026, 12, 14, 14, 0, tzinfo=timezone.utc)


def _packet(at: datetime, seq: int = 1) -> FramePacket:
    return FramePacket(
        seq=seq,
        frame=np.zeros((40, 40, 3), dtype=np.uint8),
        captured_monotonic=time.monotonic(),
        captured_wall=at,
        frame_index=seq,
        media_time_s=None,
    )


def _tracked(track_id: int = 1) -> TrackedDetection:
    return TrackedDetection(
        track_id=track_id,
        detection=Detection(
            box=PRect(5, 5, 25, 25),
            conf=0.9,
            class_name="truck",
        ),
    )


def _recorder(tmp_path, **kwargs: object) -> tuple[RecordStore, TrackletRecorder]:
    store = RecordStore(tmp_path / "industrial_vision.db")
    recorder = TrackletRecorder(TrackletJournal(store), **kwargs)  # type: ignore[arg-type]
    recorder.register_camera("C01", close_after_s=2.0)
    return store, recorder


def test_closed_tracklet_is_persisted_asynchronously(tmp_path) -> None:
    store, recorder = _recorder(tmp_path)
    try:
        recorder.accept("C01", _packet(BASE), [_tracked()])
        recorder.accept("C01", _packet(BASE + timedelta(seconds=1)), [_tracked()])
        assert recorder.wait_idle()
        assert recorder.health()["open_tracks"] == 1

        recorder.accept("C01", _packet(BASE + timedelta(seconds=3)), [])
        assert recorder.wait_idle()
        assert recorder.health()["written"] == 1
        history = TrackletJournal(store).history()
        assert len(history) == 1
        assert history[0].camera_id == "C01"
        assert history[0].first_seen == BASE
        assert history[0].last_seen == BASE + timedelta(seconds=1)
    finally:
        recorder.finish()
        store.close()


def test_reset_camera_closes_open_tracklets_before_the_next_segment(tmp_path) -> None:
    store, recorder = _recorder(tmp_path)
    try:
        recorder.accept("C01", _packet(BASE), [_tracked(track_id=1)])
        recorder.reset_camera("C01")
        # A tracker reset can reuse local id 1; the new segment must be a new
        # tracklet rather than an extension of the old one.
        recorder.accept("C01", _packet(BASE + timedelta(seconds=2)), [_tracked(track_id=1)])
        recorder.finish()
        history = TrackletJournal(store).history()
        assert len(history) == 2
        assert history[0].tracklet_id != history[1].tracklet_id
        assert all(item.local_track_id == 1 for item in history)
    finally:
        store.close()


def test_finish_flushes_every_open_camera(tmp_path) -> None:
    store, recorder = _recorder(tmp_path)
    recorder.register_camera("C03", close_after_s=1.0)
    try:
        recorder.accept("C01", _packet(BASE), [_tracked(track_id=1)])
        recorder.accept("C03", _packet(BASE), [_tracked(track_id=1)])
        recorder.finish()
        assert TrackletJournal(store).count() == 2
    finally:
        store.close()


def test_storage_failure_is_counted_and_does_not_raise(tmp_path) -> None:
    class _FailingJournal:
        def record(self, _tracklets: object) -> int:
            raise RuntimeError("disk unavailable")

        def count(self) -> int:
            return 0

    failures: list[tuple[object, ...]] = []
    recorder = TrackletRecorder(
        _FailingJournal(),  # type: ignore[arg-type]
        on_closed=failures.append,  # type: ignore[arg-type]
    )
    recorder.register_camera("C01", close_after_s=1.0)
    try:
        recorder.accept("C01", _packet(BASE), [_tracked()])
        recorder.accept("C01", _packet(BASE + timedelta(seconds=2)), [])
        assert recorder.wait_idle()
        health = recorder.health()
        assert health["failed"] == 1
        assert health["written"] == 0
        assert failures == []
    finally:
        recorder.finish()


def test_registration_validates_inputs(tmp_path) -> None:
    store = RecordStore(tmp_path / "industrial_vision.db")
    recorder = TrackletRecorder(TrackletJournal(store))
    try:
        with pytest.raises(ValueError, match="camera_id"):
            recorder.register_camera(" ")
        with pytest.raises(ValueError, match="close_after_s"):
            recorder.register_camera("C01", close_after_s=0)
    finally:
        recorder.finish()
        store.close()
