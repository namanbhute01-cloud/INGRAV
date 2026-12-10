"""Tests for the target-name pure contracts."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from ingrav.contracts.detection import DetectionFrame, ModelInfo, RawDetection
from ingrav.contracts.ids import format_id
from ingrav.contracts.messages import MessageEnvelope, default_kind
from ingrav.contracts.region import RegionSpec
from ingrav.contracts.taxonomy import canonical_class
from ingrav.contracts.types import Box, NRect


def test_canonical_class_maps_aliases_and_keeps_unknown_labels() -> None:
    assert canonical_class("delivery truck", ("truck", "bus")) == "truck"
    assert canonical_class("SUV", ("car",)) == "car"
    assert canonical_class("forklift", ("truck",)) is None
    assert canonical_class("forklift") == "forklift"


def test_region_spec_requires_a_name_and_padding_in_range() -> None:
    spec = RegionSpec("gate", "trigger", NRect(0.1, 0.2, 0.3, 0.4))
    assert spec.region_id == "gate"
    with pytest.raises(ValueError):
        RegionSpec("", "trigger", NRect(0, 0, 1, 1))
    with pytest.raises(ValueError):
        RegionSpec("gate", "trigger", NRect(0, 0, 1, 1), pad_pct=1.5)


def test_format_id_renders_sequence_and_rejects_unknown_fields() -> None:
    assert format_id("INV-{year}-{seq:05d}", year=2026, seq=10342) == "INV-2026-10342"
    with pytest.raises(ValueError):
        format_id("INV-{year}-{seq}", year=2026, seq=1, badfield="gate")
    with pytest.raises(ValueError):
        format_id("INV-{missing}", year=2026, seq=1)


def test_message_envelope_requires_aware_timestamps() -> None:
    now = datetime.now(timezone.utc)
    envelope = MessageEnvelope(
        message_id="m1",
        topic="vehicle.entered",
        kind="lossless",
        source="test",
        observed_at=now,
        received_at=now,
    )
    assert envelope.topic == "vehicle.entered"
    with pytest.raises(ValueError):
        MessageEnvelope(
            message_id="m1",
            topic="vehicle.entered",
            kind="lossless",
            source="test",
            observed_at=datetime(2026, 1, 1),
            received_at=now,
        )


def test_topic_kind_defaults() -> None:
    assert default_kind("vehicle.entered") == "lossless"
    assert default_kind("preview.frame") == "lossy"


def test_detection_frame_carries_provenance() -> None:
    now = datetime.now(timezone.utc)
    frame = DetectionFrame(
        camera_id="C01",
        frame_id=1,
        captured_at=now,
        frame_size=(1920, 1080),
        detections=(),
        model=ModelInfo("vehicle_yolo26n", "yolo", imgsz=640),
    )
    assert frame.status == "ok"
    assert frame.model.model_id == "vehicle_yolo26n"
    with pytest.raises(ValueError):
        RawDetection("", 0.5, box=Box(0, 0, 1, 1))
