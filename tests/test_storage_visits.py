"""Visit identity and candidate persistence for multi-camera association."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from ingrav.foundation.storage.database import (
    AssociationCandidateRepository,
    RecordStore,
    StorageError,
    VisitRepository,
)
from ingrav.foundation.storage.database.migrations import apply_migrations
from ingrav.foundation.storage.database.schema import CORE_MIGRATIONS
from ingrav.foundation.storage.database.sqlite import connect_database

BASE = datetime(2026, 12, 14, 16, 0, tzinfo=timezone.utc)


def _store(tmp_path) -> RecordStore:
    return RecordStore(tmp_path / "industrial_vision.db")


def _visit(visits: VisitRepository, name: str = "VIS-1", **kwargs: object):
    values = {
        "record_id": "INV-2026-00001",
        "entry_tracklet_id": "TRK-1",
        "gate_camera_id": "C01",
        "entry_at": BASE,
    }
    values.update(kwargs)
    return visits.create(visit_id=name, **values)  # type: ignore[arg-type]


def _candidate(candidates: AssociationCandidateRepository, **kwargs: object):
    values = {
        "new_tracklet_id": "TRK-2",
        "prior_tracklet_id": "TRK-1",
        "score": 0.8,
        "reasons": ("travel_window", "plate_exact"),
        "prior_visit_id": "VIS-1",
    }
    values.update(kwargs)
    return candidates.append(**values)  # type: ignore[arg-type]


def test_v4_migration_upgrades_a_v3_database_in_place(tmp_path) -> None:
    path = tmp_path / "industrial_vision.db"
    connection = connect_database(path)
    try:
        apply_migrations(connection, CORE_MIGRATIONS[:3], namespace="core")
        connection.execute(
            """
            INSERT INTO tracklets (
              tracklet_id, camera_id, local_track_id, vehicle_class,
              first_seen, last_seen, created_at
            ) VALUES ('TRK-1', 'C01', 1, 'truck',
                      '2026-12-14T16:00:00Z', '2026-12-14T16:00:04Z',
                      '2026-12-14T16:00:05Z')
            """
        )
        assert apply_migrations(connection, CORE_MIGRATIONS, namespace="core") == (4, 5)
        assert connection.execute("SELECT COUNT(*) FROM tracklets").fetchone()[0] == 1
        tables = {
            str(row["name"])
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        }
        assert {"vehicle_visits", "visit_tracklets", "association_candidates"} <= tables
        assert "archive_outbox" in tables
    finally:
        connection.close()


def test_create_visit_links_the_gate_tracklet(tmp_path) -> None:
    with _store(tmp_path) as store:
        visits = VisitRepository(store)
        visit = _visit(visits)
        assert visit.visit_id == "VIS-1"
        assert visit.record_id == "INV-2026-00001"
        assert visit.status == "open"
        assert visits.get("VIS-1") == visit
        assert visits.for_record("INV-2026-00001") == visit
        assert visits.for_tracklet("TRK-1") == visit
        (link,) = visits.tracklets("VIS-1")
        assert link.tracklet_id == "TRK-1"
        assert link.link_status == "entry"
        assert link.camera_id == "C01"


def test_a_record_and_an_entry_tracklet_are_unique(tmp_path) -> None:
    with _store(tmp_path) as store:
        visits = VisitRepository(store)
        _visit(visits)
        with pytest.raises(StorageError, match="visit already exists"):
            _visit(visits, "VIS-2")
        with pytest.raises(StorageError, match="visit already exists"):
            _visit(visits, "VIS-3", record_id="INV-2026-00002", entry_tracklet_id="TRK-1")


def test_later_camera_tracklet_links_to_the_same_visit_once(tmp_path) -> None:
    with _store(tmp_path) as store:
        visits = VisitRepository(store)
        _visit(visits)
        link = visits.add_tracklet(
            "VIS-1", "TRK-2", "C03", link_status="accepted", linked_at=BASE + timedelta(seconds=30)
        )
        assert link.link_status == "accepted"
        assert visits.add_tracklet("VIS-1", "TRK-2", "C03", link_status="auto") == link
        with pytest.raises(ValueError, match="link_status"):
            visits.add_tracklet("VIS-1", "TRK-3", "C07", link_status="guessed")
        assert [row.tracklet_id for row in visits.tracklets("VIS-1")] == ["TRK-1", "TRK-2"]


def test_a_tracklet_cannot_belong_to_two_visits(tmp_path) -> None:
    with _store(tmp_path) as store:
        visits = VisitRepository(store)
        _visit(visits)
        _visit(visits, "VIS-2", record_id="INV-2026-00002", entry_tracklet_id="TRK-9")
        visits.add_tracklet("VIS-1", "TRK-2", "C03", link_status="accepted")
        with pytest.raises(StorageError, match="another visit"):
            visits.add_tracklet("VIS-2", "TRK-2", "C03", link_status="accepted")


def test_touch_advances_last_seen_but_not_entry_time(tmp_path) -> None:
    with _store(tmp_path) as store:
        visits = VisitRepository(store)
        visit = _visit(visits)
        touched = visits.touch("VIS-1", BASE + timedelta(seconds=45))
        assert touched.entry_at == visit.entry_at
        assert touched.last_seen == BASE + timedelta(seconds=45)
        assert visits.open_visits()[0].visit_id == "VIS-1"
        with pytest.raises(StorageError, match="not found"):
            visits.touch("VIS-missing", BASE)


def test_candidate_append_is_idempotent_and_ranked(tmp_path) -> None:
    with _store(tmp_path) as store:
        candidates = AssociationCandidateRepository(store)
        first = _candidate(candidates, new_tracklet_id="TRK-2", prior_tracklet_id="TRK-1")
        assert first.status == "pending"
        assert first.reasons == ("travel_window", "plate_exact")
        again = _candidate(
            candidates,
            new_tracklet_id="TRK-2",
            prior_tracklet_id="TRK-1",
            score=0.1,
        )
        assert again == first
        _candidate(candidates, new_tracklet_id="TRK-2", prior_tracklet_id="TRK-5", score=0.9)
        ranked = candidates.for_tracklet("TRK-2")
        assert [row.score for row in ranked] == [0.9, 0.8]
        assert candidates.count(status="pending") == 2


def test_candidate_decisions_are_explicit_and_one_winner_remains(tmp_path) -> None:
    with _store(tmp_path) as store:
        candidates = AssociationCandidateRepository(store)
        winner = _candidate(candidates, prior_tracklet_id="TRK-1")
        other = _candidate(candidates, prior_tracklet_id="TRK-5", score=0.7)
        decided = candidates.decide(winner.candidate_id, "accepted", actor="operator")
        assert decided.status == "accepted"
        assert decided.decided_by == "operator"
        assert (
            candidates.reject_others(
                "TRK-2", keep_candidate_id=winner.candidate_id, actor="operator"
            )
            == 1
        )
        assert candidates.get(other.candidate_id).status == "rejected"
        with pytest.raises(StorageError, match="not pending"):
            candidates.decide(winner.candidate_id, "rejected")
        with pytest.raises(ValueError, match="decision status"):
            candidates.decide(other.candidate_id, "pending")


def test_auto_candidate_requires_an_unambiguous_auto_status(tmp_path) -> None:
    with _store(tmp_path) as store:
        candidates = AssociationCandidateRepository(store)
        with pytest.raises(ValueError, match="auto-linked"):
            _candidate(candidates, auto_linked=True, status="pending")
        with pytest.raises(ValueError, match="auto-linked"):
            _candidate(candidates, auto_linked=True, status="auto", ambiguous=True)
        stored = _candidate(candidates, auto_linked=True, status="auto")
        assert stored.auto_linked is True
        assert stored.status == "auto"


def test_repository_inputs_are_validated(tmp_path) -> None:
    with _store(tmp_path) as store:
        visits = VisitRepository(store)
        with pytest.raises(ValueError, match="record_id"):
            _visit(visits, record_id=" ")
        with pytest.raises(ValueError, match="timezone-aware"):
            _visit(visits, entry_at=datetime(2026, 12, 14, 16, 0))
        with pytest.raises(ValueError, match="limit"):
            visits.open_visits(limit=0)
        candidates = AssociationCandidateRepository(store)
        with pytest.raises(ValueError, match="score"):
            _candidate(candidates, score=1.5)
        with pytest.raises(ValueError, match="status"):
            _candidate(candidates, status="maybe")
