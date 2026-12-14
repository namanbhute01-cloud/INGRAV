"""Tracklet persistence: additive migration, bounded reads and retention."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta, timezone

import pytest

from ingrav.foundation.storage.database import RecordStore, TrackletRepository
from ingrav.foundation.storage.database.migrations import apply_migrations
from ingrav.foundation.storage.database.schema import CORE_MIGRATIONS
from ingrav.foundation.storage.database.sqlite import connect_database

BASE = datetime(2026, 12, 14, 12, 0, tzinfo=timezone.utc)


def _store(tmp_path) -> RecordStore:
    return RecordStore(tmp_path / "industrial_vision.db")


def _append(repository: TrackletRepository, name: str, **kwargs: object):
    values = {
        "camera_id": "C01",
        "local_track_id": 1,
        "vehicle_class": "truck",
        "first_seen": BASE,
        "last_seen": BASE + timedelta(seconds=4),
        "class_confidence": 0.9,
    }
    values.update(kwargs)
    return repository.append(tracklet_id=name, **values)  # type: ignore[arg-type]


def test_migration_upgrades_a_v2_database_in_place(tmp_path) -> None:
    path = tmp_path / "industrial_vision.db"
    connection = connect_database(path)
    try:
        apply_migrations(connection, CORE_MIGRATIONS[:2], namespace="core")
        connection.execute(
            """
            INSERT INTO detections (camera_id, captured_at, class_name, confidence)
            VALUES ('C01', '2026-12-14T12:00:00Z', 'truck', 0.9)
            """
        )
        assert apply_migrations(connection, CORE_MIGRATIONS, namespace="core") == (
            3,
            4,
            5,
        )
        assert connection.execute("SELECT COUNT(*) FROM detections").fetchone()[0] == 1
        columns = {
            str(row["name"])
            for row in connection.execute("PRAGMA table_info(tracklets)").fetchall()
        }
        assert {
            "tracklet_id",
            "camera_id",
            "local_track_id",
            "vehicle_class",
            "class_confidence",
            "first_seen",
            "last_seen",
            "zone_id",
            "direction",
            "plate_text",
            "plate_confidence",
            "created_at",
        } <= columns
    finally:
        connection.close()


def test_append_round_trips_a_closed_tracklet(tmp_path) -> None:
    with _store(tmp_path) as store:
        repository = TrackletRepository(store)
        stored = _append(
            repository,
            "TRK-000000000001",
            camera_id="C07",
            local_track_id=11,
            zone_id="rear_lane",
            direction="inbound",
            plate_text="MH12AB1234",
            plate_confidence=0.82,
        )
        assert stored.tracklet_id == "TRK-000000000001"
        assert stored.camera_id == "C07"
        assert stored.local_track_id == 11
        assert stored.first_seen == BASE
        assert stored.last_seen == BASE + timedelta(seconds=4)
        assert stored.class_confidence == pytest.approx(0.9)
        assert stored.plate_text == "MH12AB1234"
        assert stored.created_at is not None
        assert repository.get("TRK-000000000001") == stored
        assert repository.get("TRK-missing") is None


def test_duplicate_append_keeps_the_first_stored_values(tmp_path) -> None:
    with _store(tmp_path) as store:
        repository = TrackletRepository(store)
        first = _append(repository, "TRK-1", vehicle_class="truck")
        second = _append(repository, "TRK-1", vehicle_class="bus", class_confidence=0.2)
        assert second == first
        assert repository.count() == 1


def test_recent_is_bounded_ordered_and_camera_filterable(tmp_path) -> None:
    with _store(tmp_path) as store:
        repository = TrackletRepository(store)
        for index in range(5):
            _append(
                repository,
                f"TRK-{index}",
                camera_id="C01" if index % 2 == 0 else "C03",
                last_seen=BASE + timedelta(seconds=index),
            )
        newest = repository.recent(limit=3)
        assert [row.tracklet_id for row in newest] == ["TRK-4", "TRK-3", "TRK-2"]
        only_c01 = repository.recent(camera_id="C01")
        assert [row.tracklet_id for row in only_c01] == ["TRK-4", "TRK-2", "TRK-0"]
        assert repository.count(camera_id="C03") == 2
        with pytest.raises(ValueError, match="limit"):
            repository.recent(limit=0)


def test_prune_keep_latest_is_explicit_and_bounded(tmp_path) -> None:
    with _store(tmp_path) as store:
        repository = TrackletRepository(store)
        for index in range(5):
            _append(
                repository,
                f"TRK-{index}",
                last_seen=BASE + timedelta(seconds=index),
            )
        assert repository.prune_keep_latest(2) == 3
        assert [row.tracklet_id for row in repository.recent()] == ["TRK-4", "TRK-3"]
        assert repository.prune_keep_latest(10) == 0
        with pytest.raises(ValueError, match="keep"):
            repository.prune_keep_latest(-1)


def test_invalid_tracklets_are_rejected_before_write(tmp_path) -> None:
    with _store(tmp_path) as store:
        repository = TrackletRepository(store)
        with pytest.raises(ValueError, match="tracklet_id"):
            _append(repository, " ")
        with pytest.raises(ValueError, match="camera_id"):
            _append(repository, "TRK-1", camera_id=" ")
        with pytest.raises(ValueError, match="local_track_id"):
            _append(repository, "TRK-1", local_track_id=-1)
        with pytest.raises(ValueError, match="vehicle_class"):
            _append(repository, "TRK-1", vehicle_class=" ")
        with pytest.raises(ValueError, match="timezone-aware"):
            _append(repository, "TRK-1", first_seen=datetime(2026, 12, 14, 12, 0))
        with pytest.raises(ValueError, match="last_seen"):
            _append(repository, "TRK-1", last_seen=BASE - timedelta(seconds=1))
        with pytest.raises(ValueError, match="plate_confidence"):
            _append(repository, "TRK-1", plate_confidence=1.1)
        empty_plate = _append(
            repository,
            "TRK-2",
            plate_text="   ",
            plate_confidence=0.9,
        )
        assert empty_plate.plate_text is None
        assert empty_plate.plate_confidence is None
        assert repository.count() == 1


def test_repository_uses_the_shared_connection_and_migrates_once(tmp_path) -> None:
    path = tmp_path / "industrial_vision.db"
    with RecordStore(path) as store:
        TrackletRepository(store).append(
            tracklet_id="TRK-1",
            camera_id="C09",
            local_track_id=3,
            vehicle_class="truck",
            first_seen=BASE,
            last_seen=BASE,
        )
    connection = sqlite3.connect(path)
    try:
        assert connection.execute("SELECT COUNT(*) FROM tracklets").fetchone()[0] == 1
    finally:
        connection.close()
