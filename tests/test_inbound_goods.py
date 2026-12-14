"""Inbound-goods document, lifecycle, verification and exports."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

from ingrav.contracts.records import EvidenceStatus
from ingrav.contracts.status import VerificationStatus
from ingrav.contracts.types import Box
from ingrav.foundation.storage.evidence import EvidenceRepository, EvidenceWriter, PathManager
from ingrav.foundation.storage.records import RecordStore
from ingrav.usecases.inbound_goods.model import (
    CHECKLIST_ITEMS,
    derive_record_status,
    new_document,
    receipt_text,
)
from ingrav.usecases.inbound_goods.service import InboundGoodsService


@pytest.fixture
def service(tmp_path: Path) -> InboundGoodsService:
    store = RecordStore(tmp_path / "db.sqlite")
    writer = EvidenceWriter(EvidenceRepository(store), PathManager(tmp_path / "events"))
    try:
        yield InboundGoodsService(store, writer)
    finally:
        store.close()


def _camera_map() -> dict[str, str]:
    return {
        "gate_front": "CAM_01",
        "side_view": "CAM_03",
        "rear_view": "CAM_07",
        "weighbridge": "CAM_09",
    }


def test_new_document_is_honestly_empty() -> None:
    document = new_document(transaction_id="INV-2026-00001")
    assert document["truck"]["plate"] == {
        "value": None,
        "status": "PENDING",
        "source": None,
        "confidence": None,
    }
    assert document["truck"]["vehicle_type_label"]["status"] == "UNKNOWN"
    assert document["material"]["visual_check"]["value"] is None
    assert document["material"]["cover"]["colour"] is None
    assert document["weight"] == {
        "gross_kg": None,
        "tare_kg": None,
        "net_kg": None,
        "net_computed": False,
        "status": "PENDING",
        "source": None,
    }
    assert document["checklist"] == {item: "PENDING" for item in CHECKLIST_ITEMS}
    assert derive_record_status(document) is VerificationStatus.PENDING


def test_create_allocates_year_scoped_ids(service: InboundGoodsService) -> None:
    when = datetime(2026, 5, 1, 9, 30, tzinfo=timezone.utc)
    first = service.create(entry_time=when, cameras=_camera_map())
    second = service.create(entry_time=when)
    assert first.record_id == "INV-2026-00001"
    assert second.record_id == "INV-2026-00002"
    assert first.record_type == "inbound_visit"
    assert first.state == "open"
    assert first.status is VerificationStatus.PENDING
    assert first.doc["times"]["entry"] == "2026-05-01T09:30:00+00:00"
    assert first.doc["camera_evidence"]["weighbridge"]["camera_id"] == "CAM_09"


def test_gate_entry_config_role_maps_to_the_document_key(
    service: InboundGoodsService,
) -> None:
    record = service.create(cameras={"gate_entry": "C01"})
    assert record.doc["camera_evidence"]["gate_front"]["camera_id"] == "C01"
    assert "gate_entry" not in record.doc["camera_evidence"]
    with pytest.raises(ValueError, match="duplicate camera role"):
        service.create(cameras={"gate_entry": "C01", "gate_front": "C02"})


def test_later_camera_updates_the_same_record_without_fake_evidence(
    service: InboundGoodsService,
) -> None:
    record = service.create(cameras={"gate_entry": "C01"})
    when = datetime(2026, 12, 14, 17, 0, tzinfo=timezone.utc)
    updated = service.set_camera(
        record.record_id,
        role="side_view",
        camera_id="C03",
        captured_at=when,
    )
    slot = updated.doc["camera_evidence"]["side_view"]
    assert slot["camera_id"] == "C03"
    assert slot["evidence_id"] is None
    assert slot["status"] == "pending"
    assert slot["captured_at"] == "2026-12-14T17:00:00+00:00"
    assert updated.doc["checklist"]["evidence"] == "PENDING"
    assert updated.version == record.version + 1
    assert service.load(record.record_id).doc["camera_evidence"]["side_view"] == slot
    with pytest.raises(KeyError, match="unknown evidence role"):
        service.set_camera(record.record_id, role="roof", camera_id="C07")


def test_detector_values_never_verify_the_record(service: InboundGoodsService) -> None:
    record = service.create(plate="KA01AB1234", vehicle_class="truck")
    updated = service.set_plate(record.record_id, "KA01AB1234", source="anpr", confidence=0.5)
    assert updated.doc["truck"]["plate"]["status"] == "PENDING"
    assert updated.doc["checklist"]["identity"] == "PENDING"
    assert updated.status is VerificationStatus.PENDING

    updated = service.set_vehicle_class(record.record_id, "truck")
    assert updated.doc["truck"]["vehicle_class"]["status"] == "PENDING"
    assert updated.status is VerificationStatus.PENDING


def test_verify_identity_is_explicit_and_requires_a_plate(service: InboundGoodsService) -> None:
    record = service.create()
    with pytest.raises(ValueError, match="without a plate"):
        service.verify_identity(record.record_id)

    verified = service.verify_identity(record.record_id, plate="KA01AB1234")
    assert verified.doc["checklist"]["identity"] == "VERIFIED"
    assert verified.doc["truck"]["plate"]["status"] == "VERIFIED"
    assert verified.doc["truck"]["plate"]["source"] == "operator"
    assert verified.status is VerificationStatus.PENDING  # other items are still pending


def test_weight_is_computed_but_only_verifies_when_asked(service: InboundGoodsService) -> None:
    record = service.create()
    updated = service.set_weight(record.record_id, gross_kg=38420, tare_kg=12150)
    assert updated.doc["weight"]["net_kg"] == 26270
    assert updated.doc["weight"]["net_computed"] is True
    assert updated.doc["weight"]["status"] == "PENDING"
    assert updated.doc["checklist"]["weight"] == "PENDING"

    verified = service.set_weight(
        record.record_id,
        gross_kg=38420,
        tare_kg=12150,
        status=VerificationStatus.VERIFIED,
    )
    assert verified.doc["checklist"]["weight"] == "VERIFIED"

    with pytest.raises(ValueError):
        service.set_weight(record.record_id, gross_kg=-1, tare_kg=None)
    with pytest.raises(ValueError):
        service.set_weight(record.record_id, gross_kg=10, tare_kg=11)


def test_evidence_writes_drive_only_the_evidence_check(service: InboundGoodsService) -> None:
    record = service.create(cameras={"gate_front": "CAM_01", "side_view": "CAM_03"})
    image = np.zeros((10, 20, 3), dtype=np.uint8)

    first = service.attach_evidence(
        record.record_id,
        role="gate_entry",
        kind="first",
        camera_id="CAM_01",
        image_bgr=image,
    )
    assert first.status is EvidenceStatus.STORED
    assert service.load(record.record_id).doc["camera_evidence"]["gate_front"]["status"] == "stored"
    assert service.load(record.record_id).doc["checklist"]["evidence"] == "PENDING"

    service.attach_evidence(
        record.record_id,
        role="side_view",
        kind="first",
        camera_id="CAM_03",
        image_bgr=image,
    )
    loaded = service.load(record.record_id)
    assert loaded.doc["checklist"]["evidence"] == "VERIFIED"
    assert loaded.doc["camera_evidence"]["gate_front"]["status"] == "stored"


def test_failed_evidence_marks_the_check_failed(
    service: InboundGoodsService, monkeypatch: pytest.MonkeyPatch
) -> None:
    record = service.create(cameras={"gate_front": "CAM_01"})

    def broken(*_args: object, **_kwargs: object) -> None:
        raise OSError("no space")

    monkeypatch.setattr("ingrav.foundation.storage.evidence.os.replace", broken)
    evidence = service.attach_evidence(
        record.record_id,
        role="gate_front",
        kind="first",
        camera_id="CAM_01",
        image_bgr=np.zeros((5, 5, 3), dtype=np.uint8),
    )
    assert evidence.status is EvidenceStatus.FAILED
    assert service.load(record.record_id).doc["checklist"]["evidence"] == "FAILED"


def test_close_sets_state_status_and_writes_manifest(service: InboundGoodsService) -> None:
    record = service.create(cameras={"gate_front": "CAM_01"}, plate="KA01AB1234")
    service.attach_evidence(
        record.record_id,
        role="gate_front",
        kind="first",
        camera_id="CAM_01",
        image_bgr=np.zeros((4, 4, 3), dtype=np.uint8),
    )
    service.verify_identity(record.record_id)
    closed = service.close(record.record_id)
    assert closed.state == "closed"
    assert closed.status is VerificationStatus.PENDING
    assert closed.closed_at is not None
    manifests = list(service.evidence.paths.root.rglob("manifest.json"))
    assert len(manifests) == 1
    assert "gate_front" in manifests[0].read_text()


def test_receipt_ticks_only_verified_items(service: InboundGoodsService) -> None:
    record = service.create(cameras={"gate_front": "CAM_01"}, plate="KA01AB1234")
    text = service.receipt(record.record_id)
    assert "Truck number plate: KA01AB1234  [… PENDING]" in text
    assert "✓ VERIFIED" not in text
    service.verify_identity(record.record_id)
    verified = service.receipt(record.record_id)
    assert "Truck number plate: KA01AB1234  [✓ VERIFIED]" in verified
    assert "Weight captured: … PENDING" in verified


def test_events_csv_exports_closed_records_only(
    service: InboundGoodsService, tmp_path: Path
) -> None:
    open_record = service.create(plate="KA01AB1234")
    closed_record = service.create(plate="KA02CD5678", material_expected="Copper Scrap")
    service.close(closed_record.record_id)

    target = service.export_events(tmp_path / "inbound_events.csv")
    lines = target.read_text(encoding="utf-8").splitlines()
    assert lines[0].startswith("ID,Truck number plate,Plate status,Vehicle type")
    assert len(lines) == 2
    assert closed_record.record_id in lines[1]
    assert open_record.record_id not in "\n".join(lines[1:])
    assert "Copper Scrap" in lines[1]


def test_evidence_index_and_text_receipt_file(service: InboundGoodsService, tmp_path: Path) -> None:
    record = service.create(cameras={"gate_front": "CAM_01"})
    service.attach_evidence(
        record.record_id,
        role="gate_front",
        kind="first",
        camera_id="CAM_01",
        image_bgr=np.zeros((6, 8, 3), dtype=np.uint8),
    )
    service.close(record.record_id)

    index = service.export_evidence_index(tmp_path / "evidence_index.csv")
    lines = index.read_text(encoding="utf-8").splitlines()
    assert lines[0].startswith("ID,Evidence ID,Role,Kind,Camera")
    assert len(lines) == 2
    assert "gate_front" in lines[1]
    assert "stored" in lines[1]

    receipt = service.export_receipt(record.record_id, tmp_path / "receipt.txt")
    assert record.record_id in receipt.read_text(encoding="utf-8")


def test_set_checklist_rejects_unknown_items_and_handles_all_statuses(
    service: InboundGoodsService,
) -> None:
    record = service.create()
    with pytest.raises(KeyError):
        service.set_checklist_status(record.record_id, "made_up", VerificationStatus.VERIFIED)

    for item in CHECKLIST_ITEMS:
        service.set_checklist_status(record.record_id, item, VerificationStatus.VERIFIED)
    final = service.set_checklist_status(
        record.record_id, "cover", VerificationStatus.NOT_APPLICABLE
    )
    assert final.doc["checklist"]["cover"] == "NOT_APPLICABLE"
    assert final.status is VerificationStatus.VERIFIED

    failed = service.set_checklist_status(
        record.record_id, "weight", VerificationStatus.MANUAL_REVIEW
    )
    assert failed.status is VerificationStatus.MANUAL_REVIEW


def test_receipt_text_is_pure_and_reads_a_record(service: InboundGoodsService) -> None:
    record = service.create(plate="KA01AB1234")
    text = receipt_text(record)
    assert text.startswith("INBOUND VEHICLE RECORD")
    assert f"Record version {record.version}" in text


def test_detections_csv_is_derived_from_stored_rows(
    service: InboundGoodsService, tmp_path: Path
) -> None:
    record = service.create(plate="KA01AB1234")
    service.detections.append(
        class_name="truck",
        camera_id="CAM_01",
        frame_id=12,
        captured_at=datetime(2026, 4, 1, 8, 0, tzinfo=timezone.utc),
        confidence=0.82,
        box=Box(1.0, 2.0, 30.0, 40.0),
        record_id=record.record_id,
    )
    service.close(record.record_id)
    target = service.export_detections(tmp_path / "detections.csv")
    lines = target.read_text(encoding="utf-8").splitlines()
    assert lines[0].startswith("Detection ID,ID,Camera,Frame,Captured at,Class,Confidence")
    assert lines[1].startswith("1,")
    assert "CAM_01" in lines[1]
    assert "truck" in lines[1]
    assert "0.82" in lines[1]
