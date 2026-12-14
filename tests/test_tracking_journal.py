"""Tracklet journal: closed values persist and come back as association input."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from ingrav.capabilities.tracking import (
    AssociationPolicy,
    AssociationService,
    CameraTopology,
    CameraTransition,
    TrackletJournal,
    VehicleTracklet,
)
from ingrav.foundation.storage.database import RecordStore

BASE = datetime(2026, 12, 14, 13, 0, tzinfo=timezone.utc)


def _tracklet(
    name: str,
    camera: str,
    *,
    start: float = 0.0,
    duration: float = 4.0,
    plate: str | None = None,
    plate_confidence: float | None = None,
) -> VehicleTracklet:
    return VehicleTracklet(
        tracklet_id=name,
        camera_id=camera,
        local_track_id=7,
        vehicle_class="truck",
        first_seen=BASE + timedelta(seconds=start),
        last_seen=BASE + timedelta(seconds=start + duration),
        plate_text=plate,
        plate_confidence=plate_confidence,
        class_confidence=0.88,
        zone_id="gate_lane",
        direction="inbound",
    )


def test_record_persists_every_observed_field(tmp_path) -> None:
    with RecordStore(tmp_path / "industrial_vision.db") as store:
        journal = TrackletJournal(store)
        closed = _tracklet("TRK-1", "C01", plate="MH12AB1234", plate_confidence=0.91)
        assert journal.record([closed]) == 1
        assert journal.count() == 1
        (stored,) = journal.history()
        assert stored == closed


def test_record_is_idempotent_and_counts_only_new_rows(tmp_path) -> None:
    with RecordStore(tmp_path / "industrial_vision.db") as store:
        journal = TrackletJournal(store)
        closed = _tracklet("TRK-1", "C01")
        assert journal.record([closed]) == 1
        assert journal.record([closed]) == 0
        assert journal.count() == 1


def test_history_is_newest_first_bounded_and_excludable(tmp_path) -> None:
    with RecordStore(tmp_path / "industrial_vision.db") as store:
        journal = TrackletJournal(store)
        journal.record([_tracklet(f"TRK-{index}", "C01", start=index) for index in range(4)])
        assert [item.tracklet_id for item in journal.history(limit=2)] == [
            "TRK-3",
            "TRK-2",
        ]
        assert [item.tracklet_id for item in journal.history(exclude_tracklet_id="TRK-3")] == [
            "TRK-2",
            "TRK-1",
            "TRK-0",
        ]
        assert journal.history(limit=0)[0].tracklet_id == "TRK-3"
        assert journal.history_for([_tracklet("TRK-3", "C07")])["TRK-3"] == (
            journal.history(exclude_tracklet_id="TRK-3")
        )


def test_persisted_tracklets_drive_association(tmp_path) -> None:
    topology = CameraTopology(
        transitions=(CameraTransition("C01", "C03", 5, 60),),
    )
    service = AssociationService(topology, AssociationPolicy())
    with RecordStore(tmp_path / "industrial_vision.db") as store:
        journal = TrackletJournal(store)
        prior = _tracklet("TRK-1", "C01", plate="MH12AB1234", plate_confidence=0.95)
        journal.record([prior])
        new = _tracklet(
            "TRK-2",
            "C03",
            start=30,
            plate="MH12AB1234",
            plate_confidence=0.95,
        )
        history = journal.history(exclude_tracklet_id=new.tracklet_id)
        (candidate,) = service.suggest(new, history)
        assert candidate.prior == prior
        assert candidate.auto_linked is False


def test_prune_is_explicit(tmp_path) -> None:
    with RecordStore(tmp_path / "industrial_vision.db") as store:
        journal = TrackletJournal(store)
        journal.record([_tracklet(f"TRK-{index}", "C01", start=index) for index in range(3)])
        assert journal.prune_keep_latest(1) == 2
        assert [item.tracklet_id for item in journal.history()] == ["TRK-2"]
        with pytest.raises(ValueError, match="keep"):
            journal.prune_keep_latest(-1)
