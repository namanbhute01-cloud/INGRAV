"""Inbound-goods record assembly on top of the generic storage modules.

The service never infers verification from a detector result.  Callers must
explicitly verify identity, tracking, cover, weight or evidence; a failed
evidence write leaves both the evidence row and the checklist item failed.
"""

from __future__ import annotations

import copy
import logging
import os
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from ingrav.contracts.records import EvidenceFile, EvidenceStatus, Record
from ingrav.contracts.status import VerificationStatus
from ingrav.foundation.storage.database.detections import DetectionRepository
from ingrav.foundation.storage.database.records import RecordStore, utc_now
from ingrav.foundation.storage.evidence import EvidenceRepository, EvidenceWriter, PathManager
from ingrav.foundation.storage.exporters import Column, write_csv
from ingrav.usecases.inbound_goods.pipeline import (
    CAMERA_ROLES,
    ID_NAMESPACE,
    ID_TEMPLATE,
    RECORD_TYPE,
    normalize_camera_role,
)
from ingrav.usecases.inbound_goods.rules.weight import net_weight
from ingrav.usecases.inbound_goods.templates.columns import (
    DETECTION_COLUMNS,
    EVIDENCE_COLUMNS,
    INBOUND_COLUMNS,
)
from ingrav.usecases.inbound_goods.templates.receipt import receipt_text
from ingrav.usecases.inbound_goods.transaction.checklist import (
    CHECKLIST_ITEMS,
    as_status,
    set_checklist,
)
from ingrav.usecases.inbound_goods.transaction.correlation import evidence_checklist_status
from ingrav.usecases.inbound_goods.transaction.lifecycle import (
    CLOSED_STATE,
    OPEN_STATE,
    close_status,
)
from ingrav.usecases.inbound_goods.transaction.reducer import (
    flatten_record,
    iso_utc,
    new_document,
)

LOGGER = logging.getLogger(__name__)


class InboundGoodsService:
    """Create, update and export inbound vehicle records."""

    def __init__(
        self,
        records: RecordStore,
        evidence: EvidenceWriter,
        *,
        site_timezone: str = "Asia/Kolkata",
        id_template: str = ID_TEMPLATE,
    ) -> None:
        self.records = records
        self.evidence = evidence
        self.repository = evidence.repository
        self.detections = DetectionRepository(records)
        self.site_timezone = ZoneInfo(site_timezone)
        self.id_template = id_template

    # ---------------------------------------------------------------- creation
    def create(
        self,
        *,
        entry_time: datetime | None = None,
        cameras: Mapping[str, str | None] | None = None,
        plate: str | None = None,
        vehicle_class: str | None = None,
        vehicle_type_label: str | None = None,
        material_expected: str | None = None,
        record_id: str | None = None,
    ) -> Record:
        """Allocate ``INV-<year>-<seq>`` and store a PENDING document."""
        when = entry_time or utc_now()
        normalized_cameras: dict[str, str | None] = {}
        for role, camera_id in (cameras or {}).items():
            normalized = normalize_camera_role(role)
            if normalized in normalized_cameras:
                raise ValueError(f"duplicate camera role after normalisation: {normalized}")
            normalized_cameras[normalized] = camera_id
        unknown_roles = set(normalized_cameras) - set(CAMERA_ROLES)
        if unknown_roles:
            raise KeyError("unknown camera role(s): " + ", ".join(sorted(unknown_roles)))
        local_year = when.astimezone(self.site_timezone).strftime("%Y")
        if record_id is None:
            record_id = self.records.allocate_id(
                ID_NAMESPACE,
                self.id_template,
                period=local_year,
            )
        document = new_document(
            transaction_id=record_id,
            entry_time=when,
            cameras=normalized_cameras,
            plate=plate,
            vehicle_class=vehicle_class,
            vehicle_type_label=vehicle_type_label,
            material_expected=material_expected,
        )
        record = self.records.create_record(
            RECORD_TYPE,
            document,
            record_id=record_id,
            state=OPEN_STATE,
            status=VerificationStatus.PENDING,
        )
        self.records.append_log(
            message_id=f"{record_id}:created",
            kind="record.created",
            source="inbound_goods",
            observed_at=when,
            received_at=utc_now(),
            record_id=record_id,
            payload={"record_type": RECORD_TYPE},
        )
        return record

    def load(self, record_id: str) -> Record:
        """Return one record or raise ``KeyError``."""
        record = self.records.get_record(record_id)
        if record is None:
            raise KeyError(record_id)
        return record

    # ------------------------------------------------------------------ fields
    def _update_doc(
        self,
        record_id: str,
        mutator: Any,
        *,
        state: str | None = None,
        status: VerificationStatus | None = None,
        reason: str | None = None,
        actor: str | None = None,
    ) -> Record:
        record = self.load(record_id)
        document = copy.deepcopy(dict(record.doc))
        mutator(document)
        if status is None:
            status = close_status(document)
        return self.records.update_record(
            record_id,
            document,
            state=state,
            status=status,
            expected_version=record.version,
            reason=reason,
            actor=actor,
        )

    def set_plate(
        self,
        record_id: str,
        value: str | None,
        *,
        status: VerificationStatus | str = VerificationStatus.PENDING,
        source: str | None = "anpr",
        confidence: float | None = None,
    ) -> Record:
        """Record a plate observation without calling it verified."""
        state = as_status(status)

        def mutate(doc: dict[str, Any]) -> None:
            doc["truck"]["plate"] = {
                "value": value,
                "status": state.value,
                "source": source,
                "confidence": confidence,
            }

        return self._update_doc(record_id, mutate, reason="plate observation")

    def set_vehicle_class(
        self,
        record_id: str,
        value: str | None,
        *,
        status: VerificationStatus | str = VerificationStatus.PENDING,
        source: str = "detector",
    ) -> Record:
        """Store the detector class; this is not an identity verification."""
        state = as_status(status)

        def mutate(doc: dict[str, Any]) -> None:
            doc["truck"]["vehicle_class"] = {
                "value": value,
                "status": state.value,
                "source": source,
                "confidence": None,
            }

        return self._update_doc(record_id, mutate, reason="vehicle class")

    def set_vehicle_type_label(
        self,
        record_id: str,
        value: str,
        *,
        source: str = "vehicle_master",
        status: VerificationStatus | str = VerificationStatus.UNKNOWN,
    ) -> Record:
        state = as_status(status)

        def mutate(doc: dict[str, Any]) -> None:
            doc["truck"]["vehicle_type_label"] = {
                "value": value,
                "status": state.value,
                "source": source,
                "confidence": None,
            }

        return self._update_doc(record_id, mutate, reason="vehicle type label")

    def set_times(
        self,
        record_id: str,
        *,
        entry: datetime | None = None,
        exit: datetime | None = None,
    ) -> Record:
        def mutate(doc: dict[str, Any]) -> None:
            if entry is not None:
                doc["times"]["entry"] = iso_utc(entry)
            if exit is not None:
                doc["times"]["exit"] = iso_utc(exit)

        return self._update_doc(record_id, mutate, reason="times")

    def set_material_expected(
        self,
        record_id: str,
        value: str | None,
        *,
        source: str = "po",
        status: VerificationStatus | str = VerificationStatus.PENDING,
    ) -> Record:
        state = as_status(status)

        def mutate(doc: dict[str, Any]) -> None:
            doc["material"]["expected"] = {
                "value": value,
                "status": state.value,
                "source": source,
                "confidence": None,
            }

        return self._update_doc(record_id, mutate, reason="material expected")

    def set_material_visual(
        self,
        record_id: str,
        value: str | None,
        *,
        status: VerificationStatus | str = VerificationStatus.PENDING,
        source: str = "operator",
    ) -> Record:
        state = as_status(status)

        def mutate(doc: dict[str, Any]) -> None:
            doc["material"]["visual_check"] = {
                "value": value,
                "status": state.value,
                "source": source,
                "confidence": None,
            }

        return self._update_doc(record_id, mutate, reason="visual check")

    def set_cover(
        self,
        record_id: str,
        *,
        colour: str | None,
        coverage_pct: float | None = None,
        status: VerificationStatus | str = VerificationStatus.PENDING,
        source: str = "cargo_inspection",
    ) -> Record:
        if coverage_pct is not None and not 0.0 <= coverage_pct <= 100.0:
            raise ValueError("coverage_pct must be in [0, 100]")
        state = as_status(status)

        def mutate(doc: dict[str, Any]) -> None:
            doc["material"]["cover"] = {
                "colour": colour,
                "coverage_pct": coverage_pct,
                "status": state.value,
                "source": source,
            }
            updated = set_checklist(doc, "cover", state)
            doc.clear()
            doc.update(updated)

        return self._update_doc(record_id, mutate, reason="cover observation")

    def set_weight(
        self,
        record_id: str,
        *,
        gross_kg: int | None,
        tare_kg: int | None,
        status: VerificationStatus | str = VerificationStatus.PENDING,
        source: str = "weighbridge",
    ) -> Record:
        net = net_weight(gross_kg, tare_kg)
        state = as_status(status)

        def mutate(doc: dict[str, Any]) -> None:
            doc["weight"] = {
                "gross_kg": gross_kg,
                "tare_kg": tare_kg,
                "net_kg": net,
                "net_computed": net is not None,
                "status": state.value,
                "source": source,
            }
            updated = set_checklist(doc, "weight", state)
            doc.clear()
            doc.update(updated)

        return self._update_doc(record_id, mutate, reason="weight")

    # -------------------------------------------------------------- validation
    def set_checklist_status(
        self,
        record_id: str,
        item: str,
        status: VerificationStatus | str,
        *,
        actor: str | None = None,
        reason: str | None = None,
    ) -> Record:
        """Explicitly set one checklist item (operator or rule)."""
        value = as_status(status)
        if item not in CHECKLIST_ITEMS:
            raise KeyError(item)

        def mutate(doc: dict[str, Any]) -> None:
            updated = set_checklist(doc, item, value)
            doc.clear()
            doc.update(updated)

        record = self._update_doc(
            record_id,
            mutate,
            reason=reason or f"checklist {item}={value.value}",
            actor=actor,
        )
        if item == "identity" and value is VerificationStatus.VERIFIED:
            doc = copy.deepcopy(dict(record.doc))
            plate = doc["truck"]["plate"]
            if plate.get("value"):
                plate["status"] = VerificationStatus.VERIFIED.value
                record = self.records.update_record(
                    record_id,
                    doc,
                    status=record.status,
                    expected_version=record.version,
                    reason="identity verified",
                    actor=actor,
                )
        return record

    def verify_identity(
        self,
        record_id: str,
        plate: str | None = None,
        *,
        source: str = "operator",
        actor: str | None = None,
    ) -> Record:
        """Explicit verification; the only path that ticks identity."""
        if plate is not None:
            self.set_plate(
                record_id,
                plate,
                status=VerificationStatus.VERIFIED,
                source=source,
            )
        else:
            record = self.load(record_id)
            if not record.doc.get("truck", {}).get("plate", {}).get("value"):
                raise ValueError("cannot verify identity without a plate value")
        return self.set_checklist_status(
            record_id,
            "identity",
            VerificationStatus.VERIFIED,
            actor=actor,
            reason=f"identity verified via {source}",
        )

    # ---------------------------------------------------------------- evidence
    def set_camera(
        self,
        record_id: str,
        *,
        role: str,
        camera_id: str,
        captured_at: datetime | None = None,
    ) -> Record:
        """Record that a camera observed the visit; attach no fake evidence.

        The slot's evidence id and status stay untouched, so a later camera
        observation never pretends an image exists.  This is how a later
        tracklet updates the one existing transaction instead of creating a
        second one.
        """
        normalized = normalize_camera_role(role)
        if normalized not in CAMERA_ROLES:
            raise KeyError(f"unknown evidence role: {role}")
        if not camera_id.strip():
            raise ValueError("camera_id must not be empty")
        when = captured_at or utc_now()

        def mutate(doc: dict[str, Any]) -> None:
            slot = doc["camera_evidence"][normalized]
            slot["camera_id"] = camera_id
            if slot.get("captured_at") is None:
                slot["captured_at"] = iso_utc(when)

        record = self._update_doc(record_id, mutate, reason=f"camera observed: {normalized}")
        self.records.append_log(
            message_id=f"{record_id}:camera:{normalized}:{int(record.version)}",
            kind="camera.observed",
            source="multicamera",
            observed_at=when,
            received_at=utc_now(),
            record_id=record_id,
            camera_id=camera_id,
            payload={"role": normalized},
        )
        return record

    def attach_evidence(
        self,
        record_id: str,
        *,
        role: str,
        kind: str,
        camera_id: str,
        image_bgr: Any = None,
        data: bytes | None = None,
        captured_at: datetime | None = None,
        meta: Mapping[str, Any] | None = None,
    ) -> EvidenceFile:
        """Stage one image and update the camera-evidence checklist honestly."""
        normalized = normalize_camera_role(role)
        if normalized not in CAMERA_ROLES:
            raise KeyError(f"unknown evidence role: {role}")
        when = captured_at or utc_now()
        if data is None:
            if image_bgr is None:
                raise ValueError("provide image_bgr or data")
            evidence = self.evidence.capture(
                record_id=record_id,
                camera_id=camera_id,
                role=normalized,
                kind=kind,
                image_bgr=image_bgr,
                captured_at=when,
                meta=meta,
            )
        else:
            destination = self.evidence.paths.build(
                record_id=record_id,
                role=normalized,
                name=f"EV-{os.urandom(8).hex()}",
                captured_at=when,
            )
            evidence = self.evidence.write_bytes(
                evidence_id=f"EV-{os.urandom(8).hex()}",
                record_id=record_id,
                camera_id=camera_id,
                role=normalized,
                kind=kind,
                destination=destination,
                data=data,
                captured_at=when,
                meta=meta,
            )

        def mutate(doc: dict[str, Any]) -> None:
            doc["camera_evidence"][normalized] = {
                "camera_id": camera_id,
                "evidence_id": evidence.evidence_id,
                "status": evidence.status.value,
                "captured_at": iso_utc(when),
            }
            value = evidence_checklist_status(doc["camera_evidence"])
            updated = set_checklist(doc, "evidence", value)
            doc.clear()
            doc.update(updated)

        self._update_doc(record_id, mutate, reason=f"evidence {role}")
        self.records.append_log(
            message_id=f"{record_id}:evidence:{evidence.evidence_id}",
            kind="evidence.stored"
            if evidence.status is EvidenceStatus.STORED
            else "evidence.failed",
            source="storage",
            observed_at=when,
            received_at=utc_now(),
            record_id=record_id,
            camera_id=camera_id,
            payload={"role": role, "kind": kind, "status": evidence.status.value},
        )
        return evidence

    # ------------------------------------------------------------------ close
    def close(self, record_id: str, *, actor: str | None = None) -> Record:
        """Close the record, derive status, then write the evidence manifest."""
        record = self.load(record_id)
        if record.state == CLOSED_STATE:
            return record
        status = close_status(record.doc)
        self._update_doc(
            record_id,
            lambda doc: None,
            state=CLOSED_STATE,
            status=status,
            reason="record closed",
            actor=actor,
        )
        self.records.append_log(
            message_id=f"{record_id}:closed",
            kind="record.closed",
            source="inbound_goods",
            observed_at=utc_now(),
            received_at=utc_now(),
            record_id=record_id,
            payload={"status": status.value},
        )
        try:
            self.evidence.write_manifest(record_id)
        except OSError as exc:
            LOGGER.warning("evidence manifest failed for %s: %s", record_id, exc)
        updated = self.load(record_id)
        return updated

    # ----------------------------------------------------------------- export
    def closed_records(self) -> list[Record]:
        return self.records.list_records(
            record_type=RECORD_TYPE,
            state=CLOSED_STATE,
            limit=100_000,
        )

    def export_events(
        self, path: str | Path, *, columns: tuple[Column, ...] = INBOUND_COLUMNS
    ) -> Path:
        """Write one CSV row per closed record version."""
        rows = [flatten_record(record) for record in self.closed_records()]
        return write_csv(path, columns, rows)

    def export_evidence_index(self, path: str | Path, *, record_id: str | None = None) -> Path:
        """Write the evidence index from the generic evidence rows."""
        if record_id is None:
            evidence = [
                item
                for record in self.closed_records()
                for item in self.repository.list_for_record(record.record_id)
            ]
        else:
            evidence = self.repository.list_for_record(record_id)
        rows = []
        for item in evidence:
            rows.append(
                {
                    "record_id": item.record_id,
                    "evidence_id": item.evidence_id,
                    "role": item.role,
                    "kind": item.kind,
                    "camera_id": item.camera_id,
                    "captured_at": item.captured_at.isoformat() if item.captured_at else None,
                    "status": item.status.value,
                    "width": item.width,
                    "height": item.height,
                    "sha256": item.sha256,
                    "rel_path": item.rel_path,
                }
            )
        return write_csv(path, EVIDENCE_COLUMNS, rows)

    def export_detections(
        self, path: str | Path, *, columns: tuple[Column, ...] = DETECTION_COLUMNS
    ) -> Path:
        """Write the detections attached to closed records."""
        rows = []
        for record in self.closed_records():
            for detection in self.detections.list_for_record(record.record_id):
                rows.append(
                    {
                        "detection_id": detection.detection_id,
                        "record_id": record.record_id,
                        "camera_id": detection.camera_id,
                        "frame_id": detection.frame_id,
                        "captured_at": detection.captured_at.isoformat()
                        if detection.captured_at
                        else None,
                        "class_name": detection.class_name,
                        "confidence": detection.confidence,
                        "box": {
                            "x0": detection.box.x0,
                            "y0": detection.box.y0,
                            "x1": detection.box.x1,
                            "y1": detection.box.y1,
                        }
                        if detection.box
                        else None,
                        "model_run_id": detection.model_run_id,
                    }
                )
        return write_csv(path, columns, rows)

    def export_receipt(self, record_id: str, path: str | Path) -> Path:
        """Write the text receipt for one record."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(receipt_text(self.load(record_id)) + "\n", encoding="utf-8")
        return target

    def receipt(self, record_id: str) -> str:
        """Return the text receipt without writing a file."""
        return receipt_text(self.load(record_id))


def open_service(
    database_path: str | Path,
    evidence_root: str | Path,
    *,
    site_timezone: str = "Asia/Kolkata",
) -> tuple[RecordStore, InboundGoodsService]:
    """Convenience constructor for the CLI and tests."""
    store = RecordStore(database_path)
    repository = EvidenceRepository(store)
    writer = EvidenceWriter(repository, PathManager(evidence_root))
    return store, InboundGoodsService(store, writer, site_timezone=site_timezone)


__all__ = ["ID_NAMESPACE", "ID_TEMPLATE", "InboundGoodsService", "open_service"]
