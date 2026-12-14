"""One visit, one transaction: multi-camera orchestration.

The gate-entry camera opens the visit and its `INV-` record exactly once.
Later cameras never create another transaction: they produce ranked
association candidates, and only an explicit accept — or a validated
``auto_strict`` policy — links one camera-local tracklet to the existing visit
and updates that record's camera slot.

This is intentionally conservative:

* the gate-entry tracklet is the only automatic transaction trigger;
* ``review_only`` persists candidates and does not link anything;
* an ambiguous, weak or near-tied candidate has ``auto_linked=False`` from the
  pure association service and is never accepted implicitly;
* if the prior tracklet has no visit yet, a candidate stays pending instead of
  inventing a transaction for it;
* a tracklet can belong to one visit only.

A tracker split can still create two gate-entry tracklets and therefore two
visits.  That is surfaced as duplicate-camera evidence for review; it is never
silently merged.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta

from ingrav.capabilities.tracking.association import (
    AssociationMode,
    AssociationService,
    VehicleTracklet,
)
from ingrav.capabilities.tracking.journal import TrackletJournal
from ingrav.contracts.records import require_aware
from ingrav.contracts.taxonomy import class_directory_name
from ingrav.foundation.storage.database.records import StorageError, utc_now
from ingrav.foundation.storage.database.visits import (
    AssociationCandidateRepository,
    AssociationCandidateRow,
    VisitRepository,
    VisitRow,
)
from ingrav.usecases.inbound_goods.transaction.service import InboundGoodsService

LOGGER = logging.getLogger(__name__)

# Only a truck is a goods vehicle for this use case.  A car or bus at the gate
# is tracked and stored as a detection, but it must not become an inbound
# transaction through a bus→truck guess.
GATE_ENTRY_CLASS = "truck"


class MultiCameraCoordinator:
    """Link camera-local tracklets into one visit-scoped transaction."""

    def __init__(
        self,
        *,
        visits: VisitRepository,
        candidates: AssociationCandidateRepository,
        journal: TrackletJournal,
        association: AssociationService,
        inbound: InboundGoodsService,
        camera_roles: Mapping[str, str],
        gate_role: str = "gate_entry",
        visit_close_after_s: float = 0.0,
    ) -> None:
        if visit_close_after_s < 0:
            raise ValueError("visit_close_after_s must be >= 0")
        self._visits = visits
        self._candidates = candidates
        self._journal = journal
        self._association = association
        self._inbound = inbound
        self._camera_roles = dict(camera_roles)
        self._gate_role = gate_role
        self._visit_close_after_s = float(visit_close_after_s)
        self._closed_auto = 0
        # Serialise visit creation/linking with timeout closure so a stale
        # snapshot cannot close a visit that just received another camera.
        self._lifecycle_lock = threading.Lock()

    @property
    def gate_role(self) -> str:
        return self._gate_role

    @property
    def visit_close_after_s(self) -> float:
        return self._visit_close_after_s

    def camera_role(self, camera_id: str) -> str | None:
        return self._camera_roles.get(camera_id)

    def on_closed(
        self,
        tracklets: Sequence[VehicleTracklet],
        *,
        now: datetime | None = None,
    ) -> tuple[VisitRow, ...]:
        """Process closed tracklets; return visits created or updated.

        Gate tracklets are handled first so a later camera closed in the same
        batch can see the visit immediately.
        """
        with self._lifecycle_lock:
            ordered = sorted(
                tracklets,
                key=lambda item: (
                    0 if self._camera_roles.get(item.camera_id) == self._gate_role else 1
                ),
            )
            touched: list[VisitRow] = []
            for tracklet in ordered:
                if self._visits.for_tracklet(tracklet.tracklet_id) is not None:
                    continue
                role = self._camera_roles.get(tracklet.camera_id)
                if role is None:
                    LOGGER.warning(
                        "Tracklet has no configured camera role; it stays unlinked: camera=%s",
                        tracklet.camera_id,
                    )
                    continue
                if role == self._gate_role:
                    if class_directory_name(tracklet.vehicle_class) != GATE_ENTRY_CLASS:
                        LOGGER.info(
                            "Gate tracklet is not an inbound goods class; no transaction: "
                            "camera=%s class=%s",
                            tracklet.camera_id,
                            tracklet.vehicle_class,
                        )
                        continue
                    touched.append(self._create_visit(tracklet))
                else:
                    visit = self._suggest(tracklet, role=role)
                    if visit is not None:
                        touched.append(visit)
            return tuple(touched)

    def close_stale(self, *, now: datetime | None = None) -> tuple[VisitRow, ...]:
        """Close open visits idle for ``visit_close_after_s``.

        Closure is administrative, not a verification: the record is closed
        with its checklist-derived status and its exit time stays unknown.
        Disabled when ``visit_close_after_s`` is zero.
        """
        if self._visit_close_after_s <= 0:
            return ()
        when = now or utc_now()
        require_aware(when, "MultiCameraCoordinator.close_stale(now)")
        cutoff = when - timedelta(seconds=self._visit_close_after_s)
        closed: list[VisitRow] = []
        with self._lifecycle_lock:
            for visit in self._visits.open_visits(limit=1_000):
                if visit.last_seen > cutoff:
                    continue
                try:
                    self._inbound.close(visit.record_id, actor="auto_timeout")
                    row = self._visits.close(visit.visit_id, now=when)
                except Exception as exc:
                    LOGGER.warning(
                        "Visit timeout close failed: visit=%s error=%s",
                        visit.visit_id,
                        type(exc).__name__,
                    )
                    continue
                closed.append(row)
                self._closed_auto += 1
                LOGGER.info(
                    "Visit closed after idle timeout: visit=%s record=%s",
                    row.visit_id,
                    row.record_id,
                )
        return tuple(closed)

    def accept_candidate(self, candidate_id: int, *, actor: str | None = None) -> VisitRow:
        """Operator decision: link the new tracklet to the candidate's visit."""
        with self._lifecycle_lock:
            candidate = self._candidates.get(candidate_id)
            if candidate is None:
                raise KeyError(candidate_id)
            if candidate.status != "pending":
                raise ValueError(f"candidate is not pending: {candidate_id}")
            tracklet = self._tracklet(candidate.new_tracklet_id)
            role = self._camera_roles.get(tracklet.camera_id)
            if role is None:
                raise ValueError(f"camera has no configured role: {tracklet.camera_id}")
            prior_visit = self._visit_for_prior(candidate)
            if prior_visit is None:
                raise ValueError("prior tracklet has no visit; the candidate cannot be accepted")

            existing = self._visits.for_tracklet(tracklet.tracklet_id)
            if existing is not None and existing.visit_id != prior_visit.visit_id:
                raise StorageError("new tracklet is already linked to another visit")

            linked = self._visits.add_tracklet(
                prior_visit.visit_id,
                tracklet.tracklet_id,
                tracklet.camera_id,
                link_status="accepted",
                linked_at=tracklet.last_seen,
            )
            if linked.visit_id != prior_visit.visit_id:  # pragma: no cover - repository guard
                raise StorageError("tracklet linked to an unexpected visit")
            self._candidates.decide(candidate_id, "accepted", actor=actor)
            self._candidates.reject_others(
                tracklet.tracklet_id,
                keep_candidate_id=candidate_id,
                actor=actor,
            )
            self._inbound.set_camera(
                prior_visit.record_id,
                role=role,
                camera_id=tracklet.camera_id,
                captured_at=tracklet.first_seen,
            )
            visit = self._visits.touch(prior_visit.visit_id, tracklet.last_seen)
        LOGGER.info(
            "Candidate accepted: visit=%s camera=%s tracklet=%s",
            visit.visit_id,
            tracklet.camera_id,
            tracklet.tracklet_id,
        )
        return visit

    def reject_candidate(self, candidate_id: int, *, actor: str | None = None) -> None:
        """Operator decision: keep the new tracklet unlinked."""
        self._candidates.decide(candidate_id, "rejected", actor=actor)

    # -- gate entry ----------------------------------------------------
    def _create_visit(self, tracklet: VehicleTracklet) -> VisitRow:
        record = self._inbound.create(
            entry_time=tracklet.first_seen,
            cameras={self._gate_role: tracklet.camera_id},
            vehicle_class=tracklet.vehicle_class,
        )
        visit = self._visits.create(
            record_id=record.record_id,
            entry_tracklet_id=tracklet.tracklet_id,
            gate_camera_id=tracklet.camera_id,
            entry_at=tracklet.first_seen,
        )
        LOGGER.info(
            "Visit created: visit=%s record=%s camera=%s tracklet=%s",
            visit.visit_id,
            visit.record_id,
            tracklet.camera_id,
            tracklet.tracklet_id,
        )
        return visit

    # -- later cameras -------------------------------------------------
    def _suggest(self, tracklet: VehicleTracklet, *, role: str) -> VisitRow | None:
        history = self._journal.history(exclude_tracklet_id=tracklet.tracklet_id)
        suggestions = self._association.suggest(tracklet, history)
        created_or_updated: VisitRow | None = None
        for suggestion in suggestions:
            prior_visit = self._visits.for_tracklet(suggestion.prior.tracklet_id)
            auto = (
                suggestion.auto_linked
                and prior_visit is not None
                and self._association.policy.mode is AssociationMode.AUTO_STRICT
            )
            stored = self._candidates.append(
                new_tracklet_id=tracklet.tracklet_id,
                prior_tracklet_id=suggestion.prior.tracklet_id,
                prior_visit_id=prior_visit.visit_id if prior_visit else None,
                score=suggestion.score,
                travel_s=suggestion.travel_s,
                reasons=suggestion.reasons,
                ambiguous=suggestion.ambiguous,
                auto_linked=auto,
                status="auto" if auto else "pending",
            )
            if not auto or prior_visit is None:
                continue
            self._visits.add_tracklet(
                prior_visit.visit_id,
                tracklet.tracklet_id,
                tracklet.camera_id,
                link_status="auto",
                linked_at=tracklet.last_seen,
            )
            self._candidates.reject_others(
                tracklet.tracklet_id,
                keep_candidate_id=stored.candidate_id,
                actor="auto_strict",
            )
            self._inbound.set_camera(
                prior_visit.record_id,
                role=role,
                camera_id=tracklet.camera_id,
                captured_at=tracklet.first_seen,
            )
            created_or_updated = self._visits.touch(prior_visit.visit_id, tracklet.last_seen)
            LOGGER.info(
                "Candidate auto-linked: visit=%s camera=%s tracklet=%s",
                created_or_updated.visit_id,
                tracklet.camera_id,
                tracklet.tracklet_id,
            )
        return created_or_updated

    # -- lookups -------------------------------------------------------
    def _tracklet(self, tracklet_id: str) -> VehicleTracklet:
        row = self._journal.repository.get(tracklet_id)
        if row is None:
            raise KeyError(tracklet_id)
        return VehicleTracklet(
            tracklet_id=row.tracklet_id,
            camera_id=row.camera_id,
            local_track_id=row.local_track_id,
            vehicle_class=row.vehicle_class,
            first_seen=row.first_seen,
            last_seen=row.last_seen,
            plate_text=row.plate_text,
            plate_confidence=row.plate_confidence,
            class_confidence=row.class_confidence,
            zone_id=row.zone_id,
            direction=row.direction,
        )

    def _visit_for_prior(self, candidate: AssociationCandidateRow) -> VisitRow | None:
        visit = self._visits.for_tracklet(candidate.prior_tracklet_id)
        if visit is not None:
            return visit
        if candidate.prior_visit_id is None:
            return None
        return self._visits.get(candidate.prior_visit_id)

    def pending_candidates(self, tracklet_id: str) -> tuple[AssociationCandidateRow, ...]:
        """Expose suggestions for an operator; nothing is hidden or merged."""
        return self._candidates.for_tracklet(tracklet_id, status="pending")

    def health(self) -> dict[str, object]:
        """Counts only; no plate text or identity values."""
        return {
            "association_mode": self._association.policy.mode.value,
            "visits_open": self._visits.count(status="open"),
            "visits_total": self._visits.count(),
            "candidates_pending": self._candidates.count(status="pending"),
            "candidates_auto": self._candidates.count(status="auto"),
            "visits_closed_auto": self._closed_auto,
            "visit_close_after_s": self._visit_close_after_s,
        }


__all__ = ["MultiCameraCoordinator"]
