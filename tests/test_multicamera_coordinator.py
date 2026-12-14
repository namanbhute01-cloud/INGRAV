"""One visit, one transaction: gate entry, suggestions and explicit accept."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any

import pytest

from ingrav.capabilities.tracking import (
    AssociationMode,
    AssociationPolicy,
    AssociationService,
    CameraTopology,
    CameraTransition,
    TrackletJournal,
    VehicleTracklet,
)
from ingrav.foundation.storage.database import (
    AssociationCandidateRepository,
    RecordStore,
    VisitRepository,
)
from ingrav.usecases.inbound_goods.multicamera import MultiCameraCoordinator

BASE = datetime(2026, 12, 14, 17, 0, tzinfo=timezone.utc)
ROLES = {"C01": "gate_entry", "C03": "side_view", "C07": "rear_view", "C09": "weighbridge"}


class _Inbound:
    """Records calls without touching evidence or the real use case."""

    def __init__(self) -> None:
        self.created: list[dict[str, Any]] = []
        self.cameras: list[tuple[str, dict[str, Any]]] = []
        self.closed: list[tuple[str, str | None]] = []
        self._sequence = 0

    def create(self, **kwargs: Any) -> SimpleNamespace:
        self._sequence += 1
        self.created.append(kwargs)
        return SimpleNamespace(record_id=f"INV-2026-{self._sequence:05d}")

    def set_camera(self, record_id: str, **kwargs: Any) -> None:
        self.cameras.append((record_id, kwargs))

    def close(self, record_id: str, *, actor: str | None = None) -> SimpleNamespace:
        self.closed.append((record_id, actor))
        return SimpleNamespace(record_id=record_id)


def _tracklet(
    name: str,
    camera: str,
    *,
    start: float = 0.0,
    duration: float = 4.0,
    plate: str | None = None,
    plate_conf: float | None = None,
    vehicle_class: str = "truck",
) -> VehicleTracklet:
    return VehicleTracklet(
        tracklet_id=name,
        camera_id=camera,
        local_track_id=1,
        vehicle_class=vehicle_class,
        first_seen=BASE + timedelta(seconds=start),
        last_seen=BASE + timedelta(seconds=start + duration),
        plate_text=plate,
        plate_confidence=plate_conf,
        class_confidence=0.9,
    )


def _coordinator(
    tmp_path,
    *,
    mode: AssociationMode = AssociationMode.REVIEW_ONLY,
    visit_close_after_s: float = 0.0,
) -> tuple[
    RecordStore,
    MultiCameraCoordinator,
    TrackletJournal,
    VisitRepository,
    AssociationCandidateRepository,
    _Inbound,
]:
    store = RecordStore(tmp_path / "industrial_vision.db")
    journal = TrackletJournal(store)
    visits = VisitRepository(store)
    candidates = AssociationCandidateRepository(store)
    inbound = _Inbound()
    topology = CameraTopology(
        transitions=(CameraTransition("C01", "C03", 10, 60),),
    )
    coordinator = MultiCameraCoordinator(
        visits=visits,
        candidates=candidates,
        journal=journal,
        association=AssociationService(topology, AssociationPolicy(mode=mode)),
        inbound=inbound,  # type: ignore[arg-type]
        camera_roles=ROLES,
        visit_close_after_s=visit_close_after_s,
    )
    return store, coordinator, journal, visits, candidates, inbound


def test_gate_entry_creates_exactly_one_visit_and_record(tmp_path) -> None:
    store, coordinator, journal, visits, _, inbound = _coordinator(tmp_path)
    try:
        gate = _tracklet("TRK-1", "C01")
        journal.record([gate])
        (visit,) = coordinator.on_closed([gate])
        assert visit.record_id == "INV-2026-00001"
        assert visit.entry_tracklet_id == "TRK-1"
        assert visits.for_tracklet("TRK-1") == visit
        assert len(inbound.created) == 1
        assert inbound.created[0]["cameras"] == {"gate_entry": "C01"}
        assert inbound.created[0]["vehicle_class"] == "truck"

        assert coordinator.on_closed([gate]) == ()
        assert len(inbound.created) == 1
    finally:
        store.close()


def test_non_truck_gate_observation_creates_no_transaction(tmp_path) -> None:
    store, coordinator, journal, visits, candidates, inbound = _coordinator(tmp_path)
    try:
        bus = _tracklet("TRK-1", "C01", vehicle_class="bus")
        journal.record([bus])
        assert coordinator.on_closed([bus]) == ()
        assert inbound.created == []
        assert visits.count() == 0
        assert candidates.count() == 0
    finally:
        store.close()


def test_lorry_alias_is_a_truck_for_visit_creation(tmp_path) -> None:
    store, coordinator, journal, visits, _, inbound = _coordinator(tmp_path)
    try:
        lorry = _tracklet("TRK-1", "C01", vehicle_class="lorry")
        journal.record([lorry])
        (visit,) = coordinator.on_closed([lorry])
        assert visits.for_tracklet("TRK-1") == visit
        assert len(inbound.created) == 1
        assert inbound.created[0]["vehicle_class"] == "lorry"
    finally:
        store.close()


def test_later_camera_only_suggests_and_does_not_create_a_second_record(tmp_path) -> None:
    store, coordinator, journal, visits, candidates, inbound = _coordinator(tmp_path)
    try:
        gate = _tracklet("TRK-1", "C01")
        side = _tracklet("TRK-2", "C03", start=30)
        journal.record([gate, side])
        (visit,) = coordinator.on_closed([gate])
        assert coordinator.on_closed([side]) == ()
        assert len(inbound.created) == 1
        assert visits.for_tracklet("TRK-2") is None
        (candidate,) = candidates.for_tracklet("TRK-2")
        assert candidate.status == "pending"
        assert candidate.prior_visit_id == visit.visit_id
        assert candidate.auto_linked is False
    finally:
        store.close()


def test_accept_links_the_same_visit_and_updates_the_same_record(tmp_path) -> None:
    store, coordinator, journal, visits, candidates, inbound = _coordinator(tmp_path)
    try:
        gate = _tracklet("TRK-1", "C01")
        side = _tracklet("TRK-2", "C03", start=30)
        journal.record([gate, side])
        (visit,) = coordinator.on_closed([gate])
        coordinator.on_closed([side])
        (candidate,) = candidates.for_tracklet("TRK-2")
        updated = coordinator.accept_candidate(candidate.candidate_id, actor="operator")
        assert updated.visit_id == visit.visit_id
        assert updated.record_id == visit.record_id
        assert visits.for_tracklet("TRK-2") is not None
        assert len(inbound.created) == 1
        assert inbound.cameras == [
            (
                visit.record_id,
                {"role": "side_view", "camera_id": "C03", "captured_at": side.first_seen},
            )
        ]
        assert candidates.get(candidate.candidate_id).status == "accepted"
    finally:
        store.close()


def test_accept_rejects_competing_candidates_for_the_same_tracklet(tmp_path) -> None:
    store, coordinator, journal, visits, candidates, _ = _coordinator(tmp_path)
    try:
        gate = _tracklet("TRK-1", "C01")
        other_gate = _tracklet("TRK-9", "C01", start=5)
        side = _tracklet("TRK-2", "C03", start=30)
        journal.record([gate, other_gate, side])
        coordinator.on_closed([gate])
        coordinator.on_closed([other_gate])
        coordinator.on_closed([side])
        ranked = candidates.for_tracklet("TRK-2")
        assert len(ranked) == 2
        winner = ranked[0]
        coordinator.accept_candidate(winner.candidate_id)
        assert candidates.get(winner.candidate_id).status == "accepted"
        assert all(candidates.get(item.candidate_id).status == "rejected" for item in ranked[1:])
        winner_visit = visits.get(winner.prior_visit_id)
        assert winner_visit is not None
        assert len(visits.tracklets(winner_visit.visit_id)) == 2
    finally:
        store.close()


def test_candidate_before_gate_entry_cannot_be_accepted(tmp_path) -> None:
    store, coordinator, journal, visits, candidates, inbound = _coordinator(tmp_path)
    try:
        gate = _tracklet("TRK-1", "C01")
        side = _tracklet("TRK-2", "C03", start=30)
        journal.record([gate, side])
        # Simulate a gate tracklet whose visit was never created (process
        # restart or a failed orchestration): the suggestion exists, but it
        # may not invent a transaction.
        assert coordinator.on_closed([side]) == ()
        (candidate,) = candidates.for_tracklet("TRK-2")
        assert candidate.prior_visit_id is None
        with pytest.raises(ValueError, match="no visit"):
            coordinator.accept_candidate(candidate.candidate_id)
        assert inbound.created == []
        assert visits.count() == 0
    finally:
        store.close()


def test_gate_is_processed_first_when_the_batch_is_reversed(tmp_path) -> None:
    store, coordinator, journal, visits, candidates, _ = _coordinator(tmp_path)
    try:
        gate = _tracklet("TRK-1", "C01")
        side = _tracklet("TRK-2", "C03", start=30)
        journal.record([gate, side])
        (visit,) = coordinator.on_closed([side, gate])
        assert visits.for_tracklet("TRK-1") == visit
        (candidate,) = candidates.for_tracklet("TRK-2")
        assert candidate.prior_visit_id == visit.visit_id
        assert visits.for_tracklet("TRK-2") is None
    finally:
        store.close()


def test_auto_strict_links_an_exact_confident_plate_without_operator(tmp_path) -> None:
    store, coordinator, journal, visits, candidates, inbound = _coordinator(
        tmp_path, mode=AssociationMode.AUTO_STRICT
    )
    try:
        gate = _tracklet("TRK-1", "C01", plate="MH12AB1234", plate_conf=0.95)
        side = _tracklet("TRK-2", "C03", start=30, plate="mh-12ab 1234", plate_conf=0.95)
        journal.record([gate, side])
        (visit,) = coordinator.on_closed([gate])
        (updated,) = coordinator.on_closed([side])
        assert updated.visit_id == visit.visit_id
        assert visits.for_tracklet("TRK-2") is not None
        (candidate,) = candidates.for_tracklet("TRK-2")
        assert candidate.status == "auto"
        assert candidate.auto_linked is True
        assert len(inbound.created) == 1
        assert inbound.cameras[0][0] == visit.record_id
    finally:
        store.close()


def test_auto_strict_does_not_link_an_ambiguous_plate(tmp_path) -> None:
    store, coordinator, journal, visits, candidates, _ = _coordinator(
        tmp_path, mode=AssociationMode.AUTO_STRICT
    )
    try:
        gate = _tracklet("TRK-1", "C01", plate="MH12AB1234", plate_conf=0.95)
        side = _tracklet("TRK-2", "C03", start=30, plate="MH12AB1235", plate_conf=0.95)
        journal.record([gate, side])
        coordinator.on_closed([gate])
        assert coordinator.on_closed([side]) == ()
        assert visits.for_tracklet("TRK-2") is None
        (candidate,) = candidates.for_tracklet("TRK-2")
        assert candidate.status == "pending"
        assert candidate.ambiguous is True
    finally:
        store.close()


def test_a_linked_tracklet_cannot_be_linked_to_another_visit(tmp_path) -> None:
    store, coordinator, journal, visits, candidates, _ = _coordinator(tmp_path)
    try:
        gate = _tracklet("TRK-1", "C01")
        other = _tracklet("TRK-9", "C01", start=5)
        side = _tracklet("TRK-2", "C03", start=30)
        journal.record([gate, other, side])
        coordinator.on_closed([gate])
        coordinator.on_closed([other])
        coordinator.on_closed([side])
        first, second = candidates.for_tracklet("TRK-2")
        coordinator.accept_candidate(first.candidate_id)
        with pytest.raises(ValueError, match="not pending"):
            coordinator.accept_candidate(second.candidate_id)
        assert visits.count() == 2
    finally:
        store.close()


def test_unknown_camera_role_is_skipped_not_guessed(tmp_path) -> None:
    store, coordinator, journal, visits, _, inbound = _coordinator(tmp_path)
    try:
        stranger = _tracklet("TRK-2", "C99")
        journal.record([stranger])
        assert coordinator.on_closed([stranger]) == ()
        assert inbound.created == []
        assert visits.count() == 0
    finally:
        store.close()


def test_accept_requires_a_pending_candidate(tmp_path) -> None:
    store, coordinator, journal, _visits, candidates, _ = _coordinator(tmp_path)
    try:
        gate = _tracklet("TRK-1", "C01")
        side = _tracklet("TRK-2", "C03", start=30)
        journal.record([gate, side])
        coordinator.on_closed([gate])
        coordinator.on_closed([side])
        (candidate,) = candidates.for_tracklet("TRK-2")
        coordinator.reject_candidate(candidate.candidate_id, actor="operator")
        with pytest.raises(ValueError, match="not pending"):
            coordinator.accept_candidate(candidate.candidate_id)
        with pytest.raises(KeyError):
            coordinator.accept_candidate(99999)
    finally:
        store.close()


def test_close_stale_closes_only_timed_out_visits(tmp_path) -> None:
    store, coordinator, journal, visits, _, inbound = _coordinator(
        tmp_path, visit_close_after_s=60.0
    )
    try:
        old = _tracklet("TRK-OLD", "C01", start=-3600)
        recent = _tracklet("TRK-NEW", "C01", start=0)
        journal.record([old, recent])
        old_visit = coordinator.on_closed([old])[0]
        recent_visit = coordinator.on_closed([recent])[0]

        closed = coordinator.close_stale(now=BASE + timedelta(seconds=30))

        assert [visit.visit_id for visit in closed] == [old_visit.visit_id]
        assert visits.get(old_visit.visit_id).status == "closed"  # type: ignore[union-attr]
        assert visits.get(recent_visit.visit_id).status == "open"  # type: ignore[union-attr]
        assert inbound.closed == [(old_visit.record_id, "auto_timeout")]
        assert coordinator.close_stale(now=BASE + timedelta(seconds=30)) == ()
        assert coordinator.health()["visits_closed_auto"] == 1
    finally:
        store.close()


def test_close_stale_is_disabled_by_default(tmp_path) -> None:
    store, coordinator, journal, visits, _, inbound = _coordinator(tmp_path)
    try:
        old = _tracklet("TRK-OLD", "C01", start=-3600)
        journal.record([old])
        visit = coordinator.on_closed([old])[0]
        assert coordinator.visit_close_after_s == 0.0
        assert coordinator.close_stale(now=BASE + timedelta(days=1)) == ()
        assert visits.get(visit.visit_id).status == "open"  # type: ignore[union-attr]
        assert inbound.closed == []
    finally:
        store.close()
