"""Frame pipeline: search region → detector → association → gate → OCR.

The pipeline is deliberately stateful only for compute scheduling and the
short association retry buffer.  It never writes evidence, touches a database
or logs plate text.  Detector and OCR exceptions are caught at the boundary,
counted in :class:`PipelineStats` and converted into degraded observations so
one bad backend cannot crash a camera feed.
"""

from __future__ import annotations

from collections.abc import Set
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np
from numpy.typing import NDArray

from ingrav.capabilities.anpr.association import (
    AssociationBuffer,
    AssociationPolicy,
    PendingPlate,
    associate_plate,
)
from ingrav.capabilities.anpr.detect.base import PlateDetector
from ingrav.capabilities.anpr.ocr.base import OcrResult, PlateOcr
from ingrav.capabilities.anpr.preprocess.plate import (
    PreprocessConfig,
    crop_with_margin,
    preprocess_plate,
)
from ingrav.capabilities.anpr.quality.gate import QualityThresholds, gate_crop
from ingrav.capabilities.anpr.scheduler import OcrScheduler, SchedulePolicy
from ingrav.capabilities.anpr.search.region import (
    SearchPolicy,
    SearchRegion,
    clip_region_box,
    search_region,
)
from ingrav.capabilities.anpr.text.formats_in import correct_confusables
from ingrav.contracts.geometry import iou
from ingrav.contracts.types import (
    FrameRef,
    PlateDetection,
    PlateObservation,
    PlateQuality,
    PRect,
    TrackedVehicle,
)

_DUPLICATE_IOU = 0.60


@dataclass(frozen=True, slots=True)
class PlateCandidate:
    """A quality-passed crop waiting for an OCR slot."""

    camera_id: str
    frame_seq: int
    ts: datetime
    track_id: int
    plate_box: PRect
    det_confidence: float
    quality: PlateQuality
    plate_bgr: NDArray[np.uint8]


@dataclass(slots=True)
class PipelineStats:
    """Counters for health/degraded reporting; never contains plate text."""

    frames_processed: int = 0
    vehicles_seen: int = 0
    detection_calls: int = 0
    detections_raw: int = 0
    duplicate_detections: int = 0
    detections_dropped: int = 0
    associated: int = 0
    unassociated: int = 0
    ocr_calls: int = 0
    observations: int = 0
    detector_errors: int = 0
    ocr_errors: int = 0
    quality_rejected: dict[str, int] = field(default_factory=dict)
    error_types: dict[str, int] = field(default_factory=dict)

    def reject(self, reasons: tuple[str, ...]) -> None:
        for reason in reasons:
            self.quality_rejected[reason] = self.quality_rejected.get(reason, 0) + 1

    def backend_error(self, category: str, error: BaseException) -> None:
        if category == "detector":
            self.detector_errors += 1
        else:
            self.ocr_errors += 1
        name = type(error).__name__
        self.error_types[name] = self.error_types.get(name, 0) + 1

    def snapshot(self) -> dict[str, object]:
        """Serialisable copy for a health endpoint."""
        return {
            "frames_processed": self.frames_processed,
            "vehicles_seen": self.vehicles_seen,
            "detection_calls": self.detection_calls,
            "detections_raw": self.detections_raw,
            "duplicate_detections": self.duplicate_detections,
            "detections_dropped": self.detections_dropped,
            "associated": self.associated,
            "unassociated": self.unassociated,
            "ocr_calls": self.ocr_calls,
            "observations": self.observations,
            "detector_errors": self.detector_errors,
            "ocr_errors": self.ocr_errors,
            "quality_rejected": dict(self.quality_rejected),
            "error_types": dict(self.error_types),
        }


def _crop_box(
    image_bgr: NDArray[np.uint8],
    box: PRect,
) -> NDArray[np.uint8] | None:
    height, width = image_bgr.shape[:2]
    clipped = PRect(
        max(0, box.x0),
        max(0, box.y0),
        min(width, box.x1),
        min(height, box.y1),
    )
    if clipped.w <= 0 or clipped.h <= 0:
        return None
    return image_bgr[clipped.y0 : clipped.y1, clipped.x0 : clipped.x1]


class AnprPipeline:
    """One camera's frame-level ANPR pipeline."""

    def __init__(
        self,
        detector: PlateDetector,
        ocr: PlateOcr,
        *,
        padded_roi: PRect,
        state_codes: Set[str] = frozenset(),
        quality: QualityThresholds | None = None,
        search: SearchPolicy | None = None,
        preprocess: PreprocessConfig | None = None,
        schedule: SchedulePolicy | None = None,
        association: AssociationPolicy | None = None,
    ) -> None:
        if padded_roi.w <= 0 or padded_roi.h <= 0:
            raise ValueError("padded_roi must have positive area")
        self._detector = detector
        self._ocr = ocr
        self._padded_roi = padded_roi
        self._state_codes = frozenset(state_codes)
        self._quality = quality or QualityThresholds()
        self._search = search or SearchPolicy()
        self._preprocess = preprocess or PreprocessConfig()
        self._scheduler: OcrScheduler[PlateCandidate] = OcrScheduler(schedule or SchedulePolicy())
        self._association = AssociationBuffer(association or AssociationPolicy())
        self._stopped: set[int] = set()
        self._stats = PipelineStats()

    # ---------------------------------------------------------------- lifecycle
    @property
    def stats(self) -> PipelineStats:
        """Live counters; callers must treat them as read-only."""
        return self._stats

    @property
    def padded_roi(self) -> PRect:
        return self._padded_roi

    @property
    def detector_info(self) -> dict[str, object]:
        return dict(self._detector.info)

    @property
    def ocr_info(self) -> dict[str, object]:
        return dict(self._ocr.info)

    def set_padded_roi(self, padded_roi: PRect) -> None:
        """Hot-apply a new ROI; buffered crops belong to the old view and go."""
        if padded_roi.w <= 0 or padded_roi.h <= 0:
            raise ValueError("padded_roi must have positive area")
        if padded_roi == self._padded_roi:
            return
        self._padded_roi = padded_roi
        self._scheduler.reset_all()
        self._association.clear()

    def load(self) -> None:
        """Load both backends; unload the detector if OCR loading fails."""
        self._detector.load()
        try:
            self._ocr.load()
        except BaseException:
            self._detector.unload()
            raise

    def unload(self) -> None:
        """Unload both backends, ignoring individual unload failures."""
        for backend in (self._ocr, self._detector):
            try:
                backend.unload()
            except Exception:
                continue

    def stop_track(self, track_id: int) -> None:
        """Stop spending detector/OCR compute on a confirmed track."""
        if track_id < 0:
            raise ValueError("track_id must be >= 0")
        self._stopped.add(track_id)
        self._scheduler.reset(track_id)

    def is_stopped(self, track_id: int) -> bool:
        return track_id in self._stopped

    def forget_track(self, track_id: int) -> None:
        self._stopped.discard(track_id)
        self._scheduler.reset(track_id)

    def reset_state(self) -> None:
        self._scheduler.reset_all()
        self._association.clear()
        self._stopped.clear()

    # ------------------------------------------------------------------- frame
    def process(
        self,
        frame: FrameRef,
        vehicles: list[TrackedVehicle],
    ) -> list[PlateObservation]:
        """Run one frame and return observations created by OCR this frame."""
        self._stats.frames_processed += 1
        active = tuple(
            vehicle
            for vehicle in vehicles
            if vehicle.camera_id == frame.camera_id and vehicle.track_id >= 0
        )
        self._stats.vehicles_seen += len(active)
        if not active:
            self._stats.unassociated += self._association.expire(frame.ts)
            return []

        self._stats.unassociated += self._association.expire(frame.ts)
        for match in self._association.resolve(active, frame.ts):
            if self.is_stopped(match.track_id):
                continue
            candidate = self._candidate_from_pending(frame, match.track_id, match.pending)
            if candidate is not None:
                self._offer(match.track_id, candidate)

        self._detect_for_vehicles(frame, active)
        return self._run_ocr(frame, active)

    def _detect_for_vehicles(
        self,
        frame: FrameRef,
        active: tuple[TrackedVehicle, ...],
    ) -> None:
        accepted_boxes: list[PRect] = []
        for vehicle in sorted(active, key=lambda item: item.track_id):
            if self.is_stopped(vehicle.track_id):
                continue
            if not self._scheduler.should_detect(vehicle.track_id, frame.ts):
                continue
            region = search_region(
                vehicle.box,
                self._padded_roi,
                frame_w=frame.image_bgr.shape[1],
                frame_h=frame.image_bgr.shape[0],
                policy=self._search,
            )
            if region is None:
                continue
            region_image = region.crop(frame.image_bgr)
            self._stats.detection_calls += 1
            try:
                detections = self._detector.detect(region_image, imgsz=region.imgsz)
            except Exception as error:
                self._stats.backend_error("detector", error)
                continue
            self._stats.detections_raw += len(detections)
            for detection in detections:
                self._handle_detection(
                    frame,
                    active,
                    region,
                    detection,
                    accepted_boxes,
                )

    def _handle_detection(
        self,
        frame: FrameRef,
        active: tuple[TrackedVehicle, ...],
        region: SearchRegion,
        detection: PlateDetection,
        accepted_boxes: list[PRect],
    ) -> None:
        frame_box = clip_region_box(
            detection.box,
            region,
            frame_w=frame.image_bgr.shape[1],
            frame_h=frame.image_bgr.shape[0],
        )
        if frame_box is None:
            self._stats.detections_dropped += 1
            return
        if any(iou(frame_box, seen) >= _DUPLICATE_IOU for seen in accepted_boxes):
            self._stats.duplicate_detections += 1
            return
        accepted_boxes.append(frame_box)

        match = associate_plate(frame_box, active, policy=self._association.policy)
        if match.track_id is None:
            self._buffer_unassociated(frame, frame_box, detection)
            return
        if self.is_stopped(match.track_id):
            return

        plate_crop = _crop_box(frame.image_bgr, frame_box)
        if plate_crop is None:
            self._stats.detections_dropped += 1
            return
        quality = gate_crop(plate_crop, self._quality)
        if not quality.passed:
            self._stats.reject(quality.reasons)
            return
        try:
            ocr_crop = crop_with_margin(
                frame.image_bgr,
                (frame_box.x0, frame_box.y0, frame_box.x1, frame_box.y1),
                self._preprocess.margin_pct,
            )
        except ValueError:
            ocr_crop = plate_crop

        self._stats.associated += 1
        self._offer(
            match.track_id,
            PlateCandidate(
                camera_id=frame.camera_id,
                frame_seq=frame.frame_seq,
                ts=frame.ts,
                track_id=match.track_id,
                plate_box=frame_box,
                det_confidence=detection.confidence,
                quality=quality,
                plate_bgr=ocr_crop,
            ),
        )

    def _buffer_unassociated(
        self,
        frame: FrameRef,
        frame_box: PRect,
        detection: PlateDetection,
    ) -> None:
        plate_crop = _crop_box(frame.image_bgr, frame_box)
        if plate_crop is None:
            self._stats.detections_dropped += 1
            return
        full_detection = PlateDetection(
            box=frame_box,
            confidence=detection.confidence,
            label=detection.label,
        )
        self._stats.unassociated += self._association.add(
            PendingPlate(
                detection=full_detection,
                plate_bgr=plate_crop,
                frame_seq=frame.frame_seq,
                first_ts=frame.ts,
            )
        )

    def _candidate_from_pending(
        self,
        frame: FrameRef,
        track_id: int,
        pending: PendingPlate,
    ) -> PlateCandidate | None:
        quality = gate_crop(pending.plate_bgr, self._quality)
        if not quality.passed:
            self._stats.reject(quality.reasons)
            return None
        return PlateCandidate(
            camera_id=frame.camera_id,
            frame_seq=pending.frame_seq,
            ts=pending.first_ts,
            track_id=track_id,
            plate_box=pending.detection.box,
            det_confidence=pending.detection.confidence,
            quality=quality,
            plate_bgr=pending.plate_bgr,
        )

    def _offer(self, track_id: int, candidate: PlateCandidate) -> None:
        if not self._scheduler.offer_candidate(track_id, candidate):
            self._stats.detections_dropped += 1

    # --------------------------------------------------------------------- OCR
    def _run_ocr(
        self,
        frame: FrameRef,
        active: tuple[TrackedVehicle, ...],
    ) -> list[PlateObservation]:
        observations: list[PlateObservation] = []
        for track_id in sorted({vehicle.track_id for vehicle in active}):
            if self.is_stopped(track_id):
                continue
            candidate = self._scheduler.next_ocr(track_id, frame.ts)
            if candidate is None:
                continue
            observations.append(self._recognise(candidate))
        return observations

    def _recognise(self, candidate: PlateCandidate) -> PlateObservation:
        self._stats.ocr_calls += 1
        results: list[OcrResult] = []
        try:
            prepared = preprocess_plate(candidate.plate_bgr, self._preprocess)
            results = [self._ocr.recognize(crop) for crop in prepared.crops]
        except Exception as error:
            self._stats.backend_error("ocr", error)
            results = []

        if results:
            text_raw = "".join(result.text for result in results)
            # The conservative result confidence: the weakest line of a
            # two-line plate, not the average.
            confidence = min(result.confidence for result in results)
        else:
            text_raw = ""
            confidence = 0.0

        correction = correct_confusables(text_raw, self._state_codes)
        observation = PlateObservation(
            camera_id=candidate.camera_id,
            frame_seq=candidate.frame_seq,
            ts=candidate.ts,
            track_id=candidate.track_id,
            plate_box=candidate.plate_box,
            det_confidence=candidate.det_confidence,
            text_raw=text_raw,
            text_norm=correction.text,
            ocr_confidence=min(1.0, max(0.0, confidence)),
            quality=candidate.quality,
            crop_ref=None,
            valid_format=correction.format.kind,
        )
        self._stats.observations += 1
        return observation
