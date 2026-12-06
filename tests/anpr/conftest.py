"""Shared factories for the Module 02 tests."""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
from numpy.typing import NDArray

from ingrav_contracts.types import (
    FrameRef,
    PlateObservation,
    PlateQuality,
    PlateReading,
    PlateRecord,
    PlateStatus,
    PRect,
    TrackedVehicle,
)

BASE_TS = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)
STATE_CODES = frozenset({"MH", "KA", "DL", "TN", "UP", "GJ", "WB", "TS"})


def quality(
    *,
    width: int = 120,
    height: int = 30,
    sharpness: float = 100.0,
    brightness: float = 128.0,
    passed: bool = True,
) -> PlateQuality:
    return PlateQuality(
        width_px=width,
        height_px=height,
        sharpness=sharpness,
        brightness=brightness,
        aspect=width / height if height else 0.0,
        passed=passed,
        reasons=() if passed else ("blurry",),
    )


def observation(
    text: str,
    *,
    ts: datetime | None = None,
    track_id: int | None = 1,
    ocr_conf: float = 0.9,
    width: int = 120,
    sharpness: float = 100.0,
    plate_quality: PlateQuality | None = None,
    crop: str | None = None,
    frame_seq: int = 0,
    camera: str = "cam-1",
    raw: str | None = None,
    valid_format: str = "standard",
) -> PlateObservation:
    return PlateObservation(
        camera_id=camera,
        frame_seq=frame_seq,
        ts=ts or BASE_TS,
        track_id=track_id,
        plate_box=PRect(0, 0, max(1, width), 30),
        det_confidence=0.9,
        text_raw=raw if raw is not None else text,
        text_norm=text,
        ocr_confidence=ocr_conf,
        quality=plate_quality or quality(width=width, sharpness=sharpness),
        crop_ref=crop,
        valid_format=valid_format,
    )


def record(
    *,
    plate_id: int = 1,
    text: str | None = "MH12AB1234",
    status: PlateStatus = PlateStatus.CONFIRMED,
    camera: str = "cam-1",
    last_seen: datetime | None = None,
    first_seen: datetime | None = None,
    sightings: int = 1,
    track_ids: tuple[int, ...] = (1,),
    confidence: float = 0.9,
    text_auto: str | None = None,
    alternatives: tuple[tuple[str, float], ...] = (),
) -> PlateRecord:
    seen = last_seen or BASE_TS
    return PlateRecord(
        plate_id=plate_id,
        camera_id=camera,
        text_auto=text_auto if text_auto is not None else text,
        text_final=text,
        status=status,
        confidence=confidence,
        sightings=sightings,
        track_ids=track_ids,
        first_seen=first_seen or seen,
        last_seen=seen,
        alternatives=alternatives,
    )


def reading(
    *,
    text: str | None = "MH12AB1234",
    status: PlateStatus = PlateStatus.CONFIRMED,
    track_id: int = 1,
    ts: datetime | None = None,
    confidence: float = 0.9,
    valid_format: str = "standard",
    alternatives: tuple[tuple[str, float], ...] = (),
    plate_crop: str | None = None,
    vehicle_crop: str | None = None,
) -> PlateReading:
    seen = ts or BASE_TS
    return PlateReading(
        track_id=track_id,
        text_final=text,
        confidence=confidence,
        status=status,
        valid_format=valid_format,
        frames_used=3,
        agreement=0.8,
        alternatives=alternatives,
        first_seen=seen,
        last_seen=seen,
        best_plate_crop=plate_crop,
        best_vehicle_crop=vehicle_crop,
    )


def tracked_vehicle(
    *,
    track_id: int = 1,
    box: PRect | None = None,
    camera: str = "cam-1",
    frame_seq: int = 0,
    ts: datetime | None = None,
    class_name: str = "truck",
    confidence: float = 0.9,
) -> TrackedVehicle:
    return TrackedVehicle(
        camera_id=camera,
        frame_seq=frame_seq,
        ts=ts or BASE_TS,
        track_id=track_id,
        class_name=class_name,
        confidence=confidence,
        box=box or PRect(400, 300, 900, 700),
    )


def frame(
    *,
    camera: str = "cam-1",
    frame_seq: int = 0,
    ts: datetime | None = None,
    image: NDArray[np.uint8] | None = None,
) -> FrameRef:
    seen = ts or BASE_TS
    if image is None:
        rng = np.random.default_rng(1234 + frame_seq)
        image = rng.integers(30, 220, (720, 1280, 3), dtype=np.uint8)
    return FrameRef(camera_id=camera, frame_seq=frame_seq, ts=seen, image_bgr=image)
