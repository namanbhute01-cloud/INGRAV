"""Stateful ANPR service: pipeline + per-track aggregation.

The service is application-facing but still pure with respect to I/O: it
returns readings and leaves persistence, evidence and event publication to the
caller.  Every active vehicle gets an aggregator track, so a pass with no
readable plate still finalises as ``unreadable`` instead of vanishing.
"""

from __future__ import annotations

from collections.abc import Set
from datetime import datetime

from ingrav.capabilities.anpr.aggregate.aggregator import AnprAggregator, ConsensusPolicy
from ingrav.capabilities.anpr.pipeline import AnprPipeline, PipelineStats
from ingrav.contracts.types import FrameRef, PlateReading, TrackedVehicle


class AnprService:
    """One camera's live ANPR service."""

    def __init__(
        self,
        pipeline: AnprPipeline,
        *,
        state_codes: Set[str],
        consensus: ConsensusPolicy | None = None,
    ) -> None:
        self._pipeline = pipeline
        self._aggregator = AnprAggregator(consensus or ConsensusPolicy(), state_codes)

    @property
    def pipeline(self) -> AnprPipeline:
        return self._pipeline

    @property
    def aggregator(self) -> AnprAggregator:
        return self._aggregator

    @property
    def stats(self) -> PipelineStats:
        return self._pipeline.stats

    def process(
        self,
        frame: FrameRef,
        vehicles: list[TrackedVehicle],
    ) -> tuple[PlateReading, ...]:
        """Process one frame and return the readings updated this frame."""
        for vehicle in vehicles:
            if vehicle.camera_id == frame.camera_id:
                self._aggregator.ensure_track(vehicle.track_id)

        observations = self._pipeline.process(frame, vehicles)
        readings: list[PlateReading] = []
        for observation in observations:
            if observation.track_id is None:
                continue
            reading = self._aggregator.add(observation)
            readings.append(reading)
            if self._aggregator.should_stop(observation.track_id):
                self._pipeline.stop_track(observation.track_id)
        return tuple(readings)

    def finalise(
        self,
        track_id: int,
        *,
        fallback_ts: datetime | None = None,
    ) -> PlateReading:
        """Finalise one exiting track; safe to call more than once."""
        reading = self._aggregator.finalise(track_id, fallback_ts=fallback_ts)
        self._pipeline.forget_track(track_id)
        return reading

    def finalise_all(
        self,
        *,
        fallback_ts: datetime | None = None,
    ) -> tuple[PlateReading, ...]:
        """Finalise every live track, for shutdown or source loss."""
        readings = [
            self._aggregator.finalise(track_id, fallback_ts=fallback_ts)
            for track_id in self._aggregator.track_ids()
        ]
        for reading in readings:
            self._pipeline.forget_track(reading.track_id)
        return tuple(readings)

    def forget(self, track_id: int) -> None:
        """Drop in-memory state after the caller persisted the reading."""
        self._aggregator.forget(track_id)
        self._pipeline.forget_track(track_id)

    def reset(self) -> None:
        self._aggregator.reset()
        self._pipeline.reset_state()
