"""Capture-timestamp sanity counters; never a clock-sync claim."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from ingrav.capabilities.tracking.health import ClockAnomaly, ClockMonitor

BASE = datetime(2026, 12, 14, 15, 0, tzinfo=timezone.utc)


def test_normal_capture_order_has_no_anomaly() -> None:
    monitor = ClockMonitor()
    assert monitor.observe("C01", BASE, now=BASE + timedelta(seconds=0.1)) is None
    assert (
        monitor.observe("C01", BASE + timedelta(seconds=1), now=BASE + timedelta(seconds=1.1))
        is None
    )
    health = monitor.health("C01")
    assert health is not None
    assert health.observations == 2
    assert health.anomalies == 0
    assert health.last_seen == BASE + timedelta(seconds=1)


def test_backwards_capture_time_is_counted_not_rewritten() -> None:
    monitor = ClockMonitor()
    monitor.observe("C01", BASE + timedelta(seconds=10), now=BASE + timedelta(seconds=10))
    anomaly = monitor.observe("C01", BASE, now=BASE + timedelta(seconds=10))
    assert anomaly is ClockAnomaly.BACKWARDS
    health = monitor.health("C01")
    assert health is not None
    assert health.backwards == 1
    assert health.last_seen == BASE + timedelta(seconds=10)


def test_future_timestamp_beyond_tolerance_is_counted() -> None:
    monitor = ClockMonitor(future_tolerance_s=2.0)
    assert monitor.observe("C01", BASE + timedelta(seconds=1.9), now=BASE) is None
    anomaly = monitor.observe("C01", BASE + timedelta(seconds=2.1), now=BASE)
    assert anomaly is ClockAnomaly.FUTURE
    health = monitor.health("C01")
    assert health is not None
    assert health.future == 1
    assert health.last_anomaly is ClockAnomaly.FUTURE


def test_cameras_are_independent_and_state_is_bounded() -> None:
    monitor = ClockMonitor(max_cameras=2)
    monitor.observe("C01", BASE, now=BASE)
    monitor.observe("C03", BASE, now=BASE)
    monitor.observe("C07", BASE, now=BASE)
    assert monitor.health("C01") is None
    assert monitor.health("C03") is not None
    assert [item.camera_id for item in monitor.all_health()] == ["C03", "C07"]


def test_reset_forgets_one_camera_only() -> None:
    monitor = ClockMonitor()
    monitor.observe("C01", BASE, now=BASE)
    monitor.observe("C03", BASE, now=BASE)
    monitor.reset("C01")
    assert monitor.health("C01") is None
    assert monitor.health("C03") is not None


def test_invalid_inputs_are_rejected() -> None:
    with pytest.raises(ValueError, match="future_tolerance_s"):
        ClockMonitor(future_tolerance_s=-1)
    with pytest.raises(ValueError, match="max_cameras"):
        ClockMonitor(max_cameras=0)
    monitor = ClockMonitor()
    with pytest.raises(ValueError, match="camera_id"):
        monitor.observe(" ", BASE, now=BASE)
    with pytest.raises(ValueError, match="timezone-aware"):
        monitor.observe("C01", datetime(2026, 12, 14, 15, 0), now=BASE)
