"""Value-object invariants and defaults."""

from __future__ import annotations

import math
from datetime import datetime, timezone

import pytest

from industrial_vision.core.types import (
    CloseReason,
    Detection,
    Event,
    EventStatus,
    NRect,
    OverlapMetrics,
    PRect,
    TrackObs,
)


def test_nrect_edges() -> None:
    rect = NRect(0.1, 0.2, 0.3, 0.4)
    assert rect.x1 == pytest.approx(0.4)
    assert rect.y1 == pytest.approx(0.6)


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_nrect_rejects_non_finite(value: float) -> None:
    with pytest.raises(ValueError):
        NRect(value, 0, 0.1, 0.1)


def test_nrect_rejects_negative_size() -> None:
    with pytest.raises(ValueError):
        NRect(0, 0, -0.1, 0.1)
    with pytest.raises(ValueError):
        NRect(0, 0, 0.1, -0.1)


def test_prect_properties() -> None:
    rect = PRect(10, 20, 30, 50)
    assert rect.w == 20
    assert rect.h == 30
    assert rect.area == 600
    assert rect.center == (20.0, 35.0)


def test_prect_rejects_inverted_and_non_integer() -> None:
    with pytest.raises(ValueError):
        PRect(10, 20, 5, 50)
    with pytest.raises(ValueError):
        PRect(10, 20, 30, 5)
    with pytest.raises(TypeError):
        PRect(10.0, 20.0, 30.0, 50.0)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "values",
    [
        (-0.1, 0.1),
        (1.1, 0.1),
        (math.nan, 0.1),
        (0.1, math.inf),
    ],
)
def test_overlap_metrics_rejects_invalid(values: tuple[float, float]) -> None:
    with pytest.raises(ValueError):
        OverlapMetrics(values[0], values[1], 0, 10, 10)


def test_detection_invariants() -> None:
    detection = Detection(PRect(0, 0, 10, 10), 0.9, "truck", class_id=7, track_id=3)
    assert detection.track_id == 3
    with pytest.raises(ValueError):
        Detection(PRect(0, 0, 10, 10), -0.1, "truck")
    with pytest.raises(ValueError):
        Detection(PRect(0, 0, 10, 10), 1.1, "truck")
    with pytest.raises(ValueError):
        Detection(PRect(0, 0, 10, 10), 0.5, "")


def test_track_obs_carries_metrics() -> None:
    metrics = OverlapMetrics(0.2, 0.3, 20, 100, 66)
    obs = TrackObs(1, PRect(0, 0, 10, 10), 0.8, "truck", metrics)
    assert obs.metrics.box_in == 0.2


def test_event_defaults() -> None:
    event = Event(
        camera_id="CAM_01",
        track_id=7,
        class_name="truck",
        t_enter=datetime(2026, 11, 11, tzinfo=timezone.utc),
        roi_version=1,
    )
    assert event.status is EventStatus.OPEN
    assert event.close_reason is None
    assert event.snapshots == {}
    assert event.plate is None
    assert event.max_conf == 0.0


def test_enum_values() -> None:
    assert EventStatus.CLOSED.value == "closed"
    assert CloseReason.ROI_CHANGED.value == "roi_changed"
