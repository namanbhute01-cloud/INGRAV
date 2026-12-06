"""A-14: plate↔vehicle association and the bounded retry buffer."""

from __future__ import annotations

from datetime import timedelta

import numpy as np
import pytest

from anpr_core.association import (
    AssociationBuffer,
    AssociationPolicy,
    AssociationResult,
    PendingPlate,
    associate_plate,
    point_to_rect_distance,
)
from conftest import BASE_TS, tracked_vehicle
from ingrav_contracts.types import PlateDetection, PRect


def _detection(box: PRect, confidence: float = 0.9) -> PlateDetection:
    return PlateDetection(box=box, confidence=confidence)


def _crop() -> np.ndarray:
    return np.zeros((20, 60, 3), dtype=np.uint8)


def test_association_inside_and_smallest_containing_box() -> None:
    small = tracked_vehicle(track_id=2, box=PRect(100, 100, 400, 300))
    large = tracked_vehicle(track_id=1, box=PRect(0, 0, 900, 700))
    result = associate_plate(PRect(150, 180, 250, 210), [large, small])
    assert result == AssociationResult(track_id=2, reason="inside")


def test_association_near_tolerance() -> None:
    vehicle = tracked_vehicle(track_id=1, box=PRect(100, 100, 300, 300))
    near = associate_plate(
        PRect(305, 180, 315, 210),
        [vehicle],
        policy=AssociationPolicy(nearest_tolerance_px=20.0, nearest_scale=0.0),
    )
    assert near.track_id == 1
    assert near.reason == "near"
    assert near.distance_px == pytest.approx(10.0)

    far = associate_plate(
        PRect(325, 180, 335, 210),
        [vehicle],
        policy=AssociationPolicy(nearest_tolerance_px=20.0, nearest_scale=0.0),
    )
    assert far.track_id is None
    assert far.reason == "unassociated"
    assert far.distance_px == pytest.approx(30.0)


def test_association_nearest_of_two_vehicles_and_tie_break() -> None:
    first = tracked_vehicle(track_id=5, box=PRect(0, 0, 100, 100))
    second = tracked_vehicle(track_id=3, box=PRect(200, 0, 300, 100))
    policy = AssociationPolicy(nearest_tolerance_px=100.0, nearest_scale=0.0)
    assert associate_plate(PRect(180, 40, 220, 60), [first, second], policy=policy).track_id == 3

    tied_first = tracked_vehicle(track_id=9, box=PRect(0, 0, 100, 100))
    tied_second = tracked_vehicle(track_id=4, box=PRect(200, 0, 300, 100))
    tied = associate_plate(
        PRect(140, 40, 160, 60),
        [tied_first, tied_second],
        policy=policy,
    )
    assert tied.track_id == 4


def test_association_without_vehicles_or_geometry() -> None:
    result = associate_plate(PRect(10, 10, 100, 40), [])
    assert result.reason == "unassociated"
    with pytest.raises(ValueError, match="positive area"):
        associate_plate(PRect(0, 0, 0, 10), [])
    assert point_to_rect_distance((50.0, 50.0), PRect(0, 0, 100, 100)) == 0.0
    assert point_to_rect_distance((150.0, 50.0), PRect(0, 0, 100, 100)) == pytest.approx(50.0)


def test_association_policy_and_result_invariants() -> None:
    with pytest.raises(ValueError, match="retry_window_s"):
        AssociationPolicy(retry_window_s=-1)
    with pytest.raises(ValueError, match="nearest_tolerance_px"):
        AssociationPolicy(nearest_tolerance_px=-1)
    with pytest.raises(ValueError, match="nearest_scale"):
        AssociationPolicy(nearest_scale=-1)
    with pytest.raises(ValueError, match="buffer_cap"):
        AssociationPolicy(buffer_cap=0)

    with pytest.raises(ValueError, match="unknown association reason"):
        AssociationResult(track_id=None, reason="maybe")
    with pytest.raises(ValueError, match="cannot name a track"):
        AssociationResult(track_id=1, reason="unassociated")
    with pytest.raises(ValueError, match="requires track_id"):
        AssociationResult(track_id=None, reason="near")
    with pytest.raises(ValueError, match="distance_px"):
        AssociationResult(track_id=1, reason="near", distance_px=-1)


def _pending(ts=BASE_TS, frame_seq: int = 1) -> PendingPlate:
    return PendingPlate(
        detection=_detection(PRect(320, 120, 420, 150)),
        plate_bgr=_crop(),
        frame_seq=frame_seq,
        first_ts=ts,
    )


def test_pending_plate_validation() -> None:
    with pytest.raises(ValueError, match="timezone-aware"):
        PendingPlate(
            detection=_detection(PRect(0, 0, 10, 10)),
            plate_bgr=_crop(),
            frame_seq=0,
            first_ts=BASE_TS.replace(tzinfo=None),
        )
    with pytest.raises(ValueError, match="frame_seq"):
        PendingPlate(
            detection=_detection(PRect(0, 0, 10, 10)),
            plate_bgr=_crop(),
            frame_seq=-1,
            first_ts=BASE_TS,
        )
    with pytest.raises(ValueError, match="attempts"):
        PendingPlate(
            detection=_detection(PRect(0, 0, 10, 10)),
            plate_bgr=_crop(),
            frame_seq=0,
            first_ts=BASE_TS,
            attempts=-1,
        )
    with pytest.raises(ValueError, match="H, W, 3"):
        PendingPlate(
            detection=_detection(PRect(0, 0, 10, 10)),
            plate_bgr=np.zeros((10, 10), dtype=np.uint8),
            frame_seq=0,
            first_ts=BASE_TS,
        )


def test_buffer_resolves_when_vehicle_appears() -> None:
    buffer = AssociationBuffer()
    assert buffer.add(_pending()) == 0
    assert len(buffer) == 1
    nearby = tracked_vehicle(track_id=7, box=PRect(500, 100, 700, 250))
    assert buffer.resolve([nearby], BASE_TS) == ()
    assert len(buffer) == 1
    assert buffer.pending[0].attempts == 1

    vehicle = tracked_vehicle(track_id=7, box=PRect(300, 100, 500, 250))
    matches = buffer.resolve([vehicle], BASE_TS + timedelta(milliseconds=200))
    assert len(matches) == 1
    assert matches[0].track_id == 7
    assert len(buffer) == 0


def test_buffer_expiry_and_cap() -> None:
    buffer = AssociationBuffer(AssociationPolicy(retry_window_s=1.0, buffer_cap=2))
    assert buffer.add(_pending(frame_seq=1)) == 0
    assert buffer.add(_pending(frame_seq=2)) == 0
    assert buffer.add(_pending(frame_seq=3)) == 1
    assert [entry.frame_seq for entry in buffer.pending] == [2, 3]

    assert buffer.expire(BASE_TS + timedelta(seconds=1)) == 0
    assert buffer.expire(BASE_TS + timedelta(seconds=2)) == 2
    assert len(buffer) == 0

    buffer.add(_pending())
    buffer.clear()
    assert len(buffer) == 0


def test_buffer_rejects_naive_timestamps() -> None:
    buffer = AssociationBuffer()
    naive = BASE_TS.replace(tzinfo=None)
    with pytest.raises(ValueError, match="timezone-aware"):
        buffer.add(_pending(ts=naive))
    with pytest.raises(ValueError, match="timezone-aware"):
        buffer.expire(naive)
    buffer.add(_pending())
    with pytest.raises(ValueError, match="timezone-aware"):
        buffer.resolve([], naive)
