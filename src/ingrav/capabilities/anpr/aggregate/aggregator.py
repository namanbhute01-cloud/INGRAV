"""Per-track aggregation lifecycle: provisional → confirmed → finalised.

The aggregator owns the bounded observation buffer and emits live
``PlateReading`` values.  Persistence, evidence writing and API publication are
application concerns; this module only decides the reading.
"""

from __future__ import annotations

from collections.abc import Set
from dataclasses import dataclass, field
from datetime import datetime

from ingrav.capabilities.anpr.aggregate.consensus import (
    DEFAULT_SHARPNESS_REF,
    aggregate,
    observation_weight,
)
from ingrav.capabilities.anpr.text.formats_in import classify_text
from ingrav.capabilities.anpr.text.normalize import normalise_text
from ingrav.contracts.types import (
    PlateObservation,
    PlateReading,
    PlateStatus,
)


@dataclass(frozen=True, slots=True)
class ConsensusPolicy:
    """Thresholds for confirmation and early stopping."""

    min_frames: int = 3
    min_agreement: float = 0.60
    min_weight: float = 1.2
    char_vote: bool = True
    buffer_cap: int = 40
    stop_after_confirmed_extra: int = 2
    sharpness_ref: float = DEFAULT_SHARPNESS_REF

    def __post_init__(self) -> None:
        if self.min_frames < 1:
            raise ValueError("min_frames must be >= 1")
        if not 0.0 <= self.min_agreement <= 1.0:
            raise ValueError("min_agreement must be in [0, 1]")
        if self.min_weight < 0:
            raise ValueError("min_weight must be >= 0")
        if self.buffer_cap < 1:
            raise ValueError("buffer_cap must be >= 1")
        if self.stop_after_confirmed_extra < 0:
            raise ValueError("stop_after_confirmed_extra must be >= 0")


@dataclass
class _TrackState:
    track_id: int
    observations: list[PlateObservation] = field(default_factory=list)
    confirmed_at: datetime | None = None
    ocr_after_confirm: int = 0
    finalised: bool = False
    last_reading: PlateReading | None = None
    best_plate_crop: str | None = None
    best_vehicle_crop: str | None = None
    best_score: float = -1.0


def _quality_score(observation: PlateObservation, sharpness_ref: float) -> float:
    return observation_weight(observation, sharpness_ref=sharpness_ref)


class AnprAggregator:
    """Stateful, pure-per-track aggregation for one ANPR service."""

    def __init__(
        self,
        policy: ConsensusPolicy,
        state_codes: Set[str],
    ) -> None:
        self._policy = policy
        self._state_codes = frozenset(state_codes)
        self._tracks: dict[int, _TrackState] = {}

    # ------------------------------------------------------------------ state
    def ensure_track(self, track_id: int) -> None:
        """Create an empty track so an unreadable pass can still be recorded."""
        if track_id < 0:
            raise ValueError("track_id must be >= 0")
        self._tracks.setdefault(track_id, _TrackState(track_id=track_id))

    def observations(self, track_id: int) -> tuple[PlateObservation, ...]:
        """Buffered observations, oldest first (for tests and diagnostics)."""
        state = self._tracks.get(track_id)
        return tuple(state.observations) if state is not None else ()

    def track_ids(self) -> tuple[int, ...]:
        return tuple(self._tracks)

    def is_finalised(self, track_id: int) -> bool:
        state = self._tracks.get(track_id)
        return bool(state and state.finalised)

    def set_vehicle_crop(self, track_id: int, path: str | None) -> None:
        """Remember the best full-vehicle crop chosen by the app/evidence layer."""
        self.ensure_track(track_id)
        self._tracks[track_id].best_vehicle_crop = path

    def forget(self, track_id: int) -> None:
        """Drop state after the registry has persisted the final reading."""
        self._tracks.pop(track_id, None)

    def reset(self) -> None:
        self._tracks.clear()

    # ---------------------------------------------------------------- reading
    def add(self, observation: PlateObservation) -> PlateReading:
        """Add one OCR observation and return the updated live reading."""
        if observation.track_id is None:
            raise ValueError("aggregation requires a track_id")
        self.ensure_track(observation.track_id)
        state = self._tracks[observation.track_id]
        if state.finalised:
            raise ValueError(f"track {observation.track_id} is already finalised")

        if state.confirmed_at is not None:
            state.ocr_after_confirm += 1

        state.observations.append(observation)
        self._trim(state)

        score = _quality_score(observation, self._policy.sharpness_ref)
        if observation.crop_ref and score > state.best_score:
            state.best_plate_crop = observation.crop_ref
            state.best_score = score

        reading = self._reading(state, final=False)
        if reading.status is PlateStatus.CONFIRMED and state.confirmed_at is None:
            state.confirmed_at = observation.ts
            state.ocr_after_confirm = 0
        state.last_reading = reading
        return reading

    def finalise(self, track_id: int, *, fallback_ts: datetime | None = None) -> PlateReading:
        """Finalise a track; every pass returns a reading, readable or not."""
        self.ensure_track(track_id)
        state = self._tracks[track_id]
        if state.finalised and state.last_reading is not None:
            return state.last_reading

        if not state.observations and fallback_ts is None:
            raise ValueError("finalise needs a fallback_ts when there is no observation")
        reading = self._reading(state, final=True, fallback_ts=fallback_ts)
        state.finalised = True
        state.last_reading = reading
        return reading

    def should_stop(self, track_id: int) -> bool:
        """Early-stop signal: finalised, or confirmed with its extra budget used."""
        state = self._tracks.get(track_id)
        if state is None or state.finalised:
            return True
        if state.confirmed_at is None:
            return False
        return state.ocr_after_confirm >= self._policy.stop_after_confirmed_extra

    def live_reading(self, track_id: int) -> PlateReading | None:
        state = self._tracks.get(track_id)
        return state.last_reading if state is not None else None

    # --------------------------------------------------------------- internal
    def _trim(self, state: _TrackState) -> None:
        while len(state.observations) > self._policy.buffer_cap:
            index = min(
                range(len(state.observations)),
                key=lambda i: (
                    _quality_score(state.observations[i], self._policy.sharpness_ref),
                    state.observations[i].ts,
                    i,
                ),
            )
            del state.observations[index]

    def _reading(
        self,
        state: _TrackState,
        *,
        final: bool,
        fallback_ts: datetime | None = None,
    ) -> PlateReading:
        observations = state.observations
        consensus = aggregate(
            observations,
            char_vote=self._policy.char_vote,
            sharpness_ref=self._policy.sharpness_ref,
            is_valid_format=lambda text: classify_text(text, self._state_codes).readable,
        )
        first_seen = min((obs.ts for obs in observations), default=fallback_ts)
        last_seen = max((obs.ts for obs in observations), default=fallback_ts)

        best_text = consensus.text
        valid_format = "none"
        if best_text is not None:
            valid_format = classify_text(best_text, self._state_codes).kind

        support = [
            observation_weight(obs, sharpness_ref=self._policy.sharpness_ref)
            for obs in observations
            if normalise_text(obs.text_norm) == best_text
        ]
        confidence = min(1.0, sum(support) / len(support)) if support and best_text else 0.0

        confirmed = (
            best_text is not None
            and valid_format != "none"
            and consensus.frames_used >= self._policy.min_frames
            and consensus.agreement >= self._policy.min_agreement
            and consensus.weight >= self._policy.min_weight
        )

        text_final: str | None = best_text
        if confirmed:
            status = PlateStatus.CONFIRMED
        elif final and best_text is None:
            status = PlateStatus.UNREADABLE
        else:
            # A live track is provisional until it has consensus.  A readable
            # string whose shape the India-only classifier does not recognise
            # (for example a foreign plate) also stays provisional: discarding
            # it would make the plate list lie about a successful OCR read.
            status = PlateStatus.PROVISIONAL

        return PlateReading(
            track_id=state.track_id,
            text_final=text_final,
            confidence=confidence,
            status=status,
            valid_format=valid_format,
            frames_used=consensus.frames_used,
            agreement=consensus.agreement,
            alternatives=consensus.alternatives,
            first_seen=first_seen,
            last_seen=last_seen,
            best_plate_crop=state.best_plate_crop,
            best_vehicle_crop=state.best_vehicle_crop,
        )
