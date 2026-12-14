"""Cross-camera association of camera-local vehicle tracklets.

The live tracker produces one id per camera.  The same physical truck is a
different id in `C01` and `C07`, so the association layer turns a new tracklet
into *suggestions* against tracklets already seen on other cameras.

Safety rules, deliberate and testable:

* same-camera tracklets are never associated here (the local merge window owns
  that case);
* only a configured directed transition or an overlapping view may produce a
  candidate;
* travel time must fall inside the configured window;
* a known class mismatch rejects the pair (no bus -> truck heuristic);
* a conflicting plate read rejects the pair;
* an edit-distance-one plate is flagged ambiguous and never auto-linked;
* simultaneous overlapping views have no travel-time evidence and never
  auto-link;
* ``auto_strict`` may auto-link only an exact plate match with both reads above
  the policy floor and one clearly best candidate;
* a plate shared by more than one prior tracklet blocks auto-linking;
* the default mode is ``review_only``: everything is a suggestion.

``score`` is a ranking heuristic in ``[0, 1]``.  It is **not** a probability or
a measured accuracy value.  Missing inputs are neutral, never invented.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum


class AssociationMode(str, Enum):
    """Cross-camera association policy."""

    OFF = "off"
    REVIEW_ONLY = "review_only"
    AUTO_STRICT = "auto_strict"


def _require_aware(ts: datetime, field_name: str) -> None:
    if ts.tzinfo is None or ts.utcoffset() is None:
        raise ValueError(f"{field_name} must be timezone-aware")


@dataclass(frozen=True, slots=True)
class VehicleTracklet:
    """One camera-local track segment, optionally carrying a plate read."""

    tracklet_id: str
    camera_id: str
    local_track_id: int
    vehicle_class: str
    first_seen: datetime
    last_seen: datetime
    plate_text: str | None = None
    plate_confidence: float | None = None
    class_confidence: float | None = None
    zone_id: str | None = None
    direction: str | None = None

    def __post_init__(self) -> None:
        if not self.tracklet_id.strip():
            raise ValueError("VehicleTracklet.tracklet_id must not be blank")
        if not self.camera_id.strip():
            raise ValueError("VehicleTracklet.camera_id must not be blank")
        if self.local_track_id < 0:
            raise ValueError("VehicleTracklet.local_track_id must be >= 0")
        if not self.vehicle_class.strip():
            raise ValueError("VehicleTracklet.vehicle_class must not be blank")
        _require_aware(self.first_seen, "VehicleTracklet.first_seen")
        _require_aware(self.last_seen, "VehicleTracklet.last_seen")
        if self.last_seen < self.first_seen:
            raise ValueError("VehicleTracklet.last_seen must be >= first_seen")
        for name, value in (
            ("plate_confidence", self.plate_confidence),
            ("class_confidence", self.class_confidence),
        ):
            if value is not None and (not math.isfinite(value) or not 0.0 <= value <= 1.0):
                raise ValueError(f"VehicleTracklet.{name} must be in [0, 1]")
        if self.plate_text is not None and not self.plate_text.strip():
            # An empty read is "unknown", never a plate with empty text.
            object.__setattr__(self, "plate_text", None)
            object.__setattr__(self, "plate_confidence", None)


@dataclass(frozen=True, slots=True)
class CameraTransition:
    """Directed expected route between two cameras."""

    from_camera: str
    to_camera: str
    min_travel_s: float
    max_travel_s: float

    def __post_init__(self) -> None:
        if not self.from_camera.strip() or not self.to_camera.strip():
            raise ValueError("camera transition ids must not be blank")
        if self.from_camera == self.to_camera:
            raise ValueError("camera transition must connect two different cameras")
        if not math.isfinite(self.min_travel_s) or self.min_travel_s <= 0:
            raise ValueError("min_travel_s must be > 0")
        if not math.isfinite(self.max_travel_s) or self.max_travel_s < self.min_travel_s:
            raise ValueError("max_travel_s must be >= min_travel_s")


@dataclass(frozen=True, slots=True)
class CameraTopology:
    """Directed transitions plus undirected overlap pairs."""

    transitions: tuple[CameraTransition, ...] = ()
    overlap_pairs: frozenset[frozenset[str]] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        edges: set[tuple[str, str]] = set()
        for transition in self.transitions:
            edge = (transition.from_camera, transition.to_camera)
            if edge in edges:
                raise ValueError(
                    f"duplicate camera transition: {transition.from_camera} -> {transition.to_camera}"
                )
            edges.add(edge)
        for pair in self.overlap_pairs:
            if len(pair) != 2:
                raise ValueError("an overlap pair must contain exactly two cameras")
            if any(not camera.strip() for camera in pair):
                raise ValueError("overlap camera ids must not be blank")

    def transition(self, from_camera: str, to_camera: str) -> CameraTransition | None:
        """Return the configured directed edge, if any."""
        for transition in self.transitions:
            if transition.from_camera == from_camera and transition.to_camera == to_camera:
                return transition
        return None

    def overlaps(self, first: str, second: str) -> bool:
        """True when the two cameras are declared to share a field of view."""
        return frozenset((first, second)) in self.overlap_pairs

    def cameras(self) -> frozenset[str]:
        """Every camera referenced by the topology."""
        found = {camera for pair in self.overlap_pairs for camera in pair}
        for transition in self.transitions:
            found.add(transition.from_camera)
            found.add(transition.to_camera)
        return frozenset(found)


@dataclass(frozen=True, slots=True)
class AssociationPolicy:
    """Thresholds and mode for one association run.

    The defaults are conservative starting points, not measurements.  They must
    be tuned on labelled site footage before ``auto_strict`` is enabled.
    """

    mode: AssociationMode = AssociationMode.REVIEW_ONLY
    plate_match_min_conf: float = 0.60
    ambiguity_margin: float = 0.05
    max_candidates: int = 10

    def __post_init__(self) -> None:
        if not 0.0 <= self.plate_match_min_conf <= 1.0:
            raise ValueError("plate_match_min_conf must be in [0, 1]")
        if not 0.0 <= self.ambiguity_margin <= 1.0:
            raise ValueError("ambiguity_margin must be in [0, 1]")
        if self.max_candidates < 1:
            raise ValueError("max_candidates must be >= 1")


@dataclass(frozen=True, slots=True)
class AssociationCandidate:
    """A ranked suggestion; ``auto_linked`` is allowed only under auto_strict."""

    prior: VehicleTracklet
    new: VehicleTracklet
    score: float
    travel_s: float | None
    reasons: tuple[str, ...] = ()
    ambiguous: bool = False
    auto_linked: bool = False

    def __post_init__(self) -> None:
        if not math.isfinite(self.score) or not 0.0 <= self.score <= 1.0:
            raise ValueError("AssociationCandidate.score must be in [0, 1]")
        if self.auto_linked and self.ambiguous:
            raise ValueError("an ambiguous candidate cannot be auto-linked")


def normalize_plate(text: str | None) -> str | None:
    """Canonical comparison form; the original read is never rewritten."""
    if text is None:
        return None
    canonical = "".join(character for character in text.upper() if character.isalnum())
    return canonical or None


def edit_distance(first: str, second: str) -> int:
    """Levenshtein distance with a small, bounded implementation."""
    if first == second:
        return 0
    if not first:
        return len(second)
    if not second:
        return len(first)
    previous = list(range(len(second) + 1))
    for row, left in enumerate(first, start=1):
        current = [row]
        for column, right in enumerate(second, start=1):
            insert = current[column - 1] + 1
            delete = previous[column] + 1
            replace = previous[column - 1] + (left != right)
            current.append(min(insert, delete, replace))
        previous = current
    return previous[-1]


class AssociationService:
    """Turn a new camera-local tracklet into ranked cross-camera suggestions."""

    def __init__(self, topology: CameraTopology, policy: AssociationPolicy | None = None) -> None:
        self._topology = topology
        self._policy = policy or AssociationPolicy()

    @property
    def policy(self) -> AssociationPolicy:
        return self._policy

    def suggest(
        self,
        new: VehicleTracklet,
        history: tuple[VehicleTracklet, ...] | list[VehicleTracklet],
    ) -> tuple[AssociationCandidate, ...]:
        """Return at most ``max_candidates`` suggestions for ``new``.

        The method is pure: it reads values and returns values.  It never writes
        a global identity or a transaction.
        """
        if self._policy.mode is AssociationMode.OFF:
            return ()

        candidates: list[AssociationCandidate] = []
        for prior in history:
            candidate = self._evaluate(prior, new)
            if candidate is not None:
                candidates.append(candidate)
        candidates.sort(key=lambda item: (item.score, item.prior.last_seen), reverse=True)
        candidates = candidates[: self._policy.max_candidates]
        return self._mark_ambiguity(candidates)

    def _evaluate(
        self,
        prior: VehicleTracklet,
        new: VehicleTracklet,
    ) -> AssociationCandidate | None:
        if prior.tracklet_id == new.tracklet_id or prior.camera_id == new.camera_id:
            return None

        if prior.vehicle_class.strip().lower() != new.vehicle_class.strip().lower():
            return None

        reasons: list[str] = []
        travel_s: float | None = None
        overlap = self._topology.overlaps(prior.camera_id, new.camera_id)
        transition = self._topology.transition(prior.camera_id, new.camera_id)

        if new.first_seen < prior.last_seen:
            # Time reversal: only simultaneous views of an overlapping area can
            # explain it, and those have no travel-time evidence.
            if not overlap:
                return None
            reasons.append("overlapping_views")
        else:
            if transition is None:
                return None
            travel_s = (new.first_seen - prior.last_seen).total_seconds()
            if not transition.min_travel_s <= travel_s <= transition.max_travel_s:
                return None
            reasons.append("travel_window")

        plate_decision = self._plate_decision(prior, new, reasons)
        if plate_decision == "reject":
            return None

        score = self._score(prior, new, simultaneous=travel_s is None, plate=plate_decision)
        auto = (
            self._policy.mode is AssociationMode.AUTO_STRICT
            and travel_s is not None
            and plate_decision == "exact_strong"
        )
        if auto:
            reasons.append("exact_plate_match")
        return AssociationCandidate(
            prior=prior,
            new=new,
            score=score,
            travel_s=travel_s,
            reasons=tuple(reasons),
            ambiguous=plate_decision == "ambiguous",
            auto_linked=auto,
        )

    def _plate_decision(
        self,
        prior: VehicleTracklet,
        new: VehicleTracklet,
        reasons: list[str],
    ) -> str:
        """Classify plate evidence as strong, weak, ambiguous or conflicting."""
        first = normalize_plate(prior.plate_text)
        second = normalize_plate(new.plate_text)
        if first is None or second is None:
            return "no_plate"

        confidences = [
            value for value in (prior.plate_confidence, new.plate_confidence) if value is not None
        ]
        confident = bool(confidences) and min(confidences) >= self._policy.plate_match_min_conf

        if first == second:
            reasons.append("plate_exact")
            if confident:
                reasons.append("plate_confident")
                return "exact_strong"
            reasons.append("plate_low_confidence")
            return "exact_weak"

        if edit_distance(first, second) <= 1:
            reasons.append("plate_ambiguous")
            return "ambiguous"

        if confident:
            reasons.append("plate_conflict")
            return "reject"
        reasons.append("plate_conflict_low_confidence")
        return "ambiguous"

    @staticmethod
    def _class_component(prior: VehicleTracklet, new: VehicleTracklet) -> float:
        values = [
            value for value in (prior.class_confidence, new.class_confidence) if value is not None
        ]
        # Unknown confidence is a neutral ranking prior, not a measurement.
        return min(values) if values else 0.5

    def _score(
        self,
        prior: VehicleTracklet,
        new: VehicleTracklet,
        *,
        simultaneous: bool,
        plate: str,
    ) -> float:
        time_component = 0.5 if simultaneous else 1.0
        class_component = self._class_component(prior, new)
        if plate == "exact_strong":
            confidences = [
                value
                for value in (prior.plate_confidence, new.plate_confidence)
                if value is not None
            ]
            plate_component = min(confidences) if confidences else 0.0
        elif plate == "exact_weak":
            plate_component = 0.4
        elif plate == "ambiguous":
            plate_component = 0.2
        else:
            plate_component = 0.0
        if plate == "no_plate":
            score = 0.5 * time_component + 0.5 * class_component
        else:
            score = 0.4 * time_component + 0.3 * class_component + 0.3 * plate_component
        return round(min(max(score, 0.0), 1.0), 4)

    def _mark_ambiguity(
        self,
        candidates: list[AssociationCandidate],
    ) -> tuple[AssociationCandidate, ...]:
        """Never auto-link when evidence is not unique.

        Two guards apply: a near-tied score, and the same plate appearing on more
        than one prior tracklet (a cloned/misread plate must not pick a winner).
        """
        if not candidates:
            return ()
        plates = [normalize_plate(candidate.prior.plate_text) for candidate in candidates]
        duplicated = {plate for plate in plates if plate is not None and plates.count(plate) > 1}
        near_tied = False
        if len(candidates) >= 2:
            near_tied = candidates[0].score - candidates[1].score < self._policy.ambiguity_margin
        if not near_tied and not duplicated:
            return tuple(candidates)

        marked = []
        for candidate, plate in zip(candidates, plates, strict=True):
            blocked = candidate.auto_linked and (
                near_tied or (plate is not None and plate in duplicated)
            )
            if not blocked:
                marked.append(candidate)
                continue
            reasons = list(candidate.reasons)
            if near_tied:
                reasons.append("ambiguous_rank")
            if plate is not None and plate in duplicated:
                reasons.append("ambiguous_plate_history")
            marked.append(
                AssociationCandidate(
                    prior=candidate.prior,
                    new=candidate.new,
                    score=candidate.score,
                    travel_s=candidate.travel_s,
                    reasons=tuple(reasons),
                    ambiguous=True,
                    auto_linked=False,
                )
            )
        return tuple(marked)


__all__ = [
    "AssociationCandidate",
    "AssociationMode",
    "AssociationPolicy",
    "AssociationService",
    "CameraTopology",
    "CameraTransition",
    "VehicleTracklet",
    "edit_distance",
    "normalize_plate",
]
