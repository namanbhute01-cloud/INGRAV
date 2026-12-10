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
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from ingrav.contracts.records import EvidenceFile, EvidenceStatus, Record
from ingrav.contracts.status import VerificationStatus
from ingrav.foundation.storage.database.detections import DetectionRepository
from ingrav.foundation.storage.database.records import RecordStore, utc_now
from ingrav.foundation.storage.evidence import EvidenceRepository, EvidenceWriter, PathManager
from ingrav.foundation.storage.exporters import Column, write_csv
from ingrav.usecases.inbound_goods.model import (
    CAMERA_ROLES,
    CHECKLIST_ITEMS,
    DETECTION_COLUMNS,
    EVIDENCE_COLUMNS,
    INBOUND_COLUMNS,
    RECORD_TYPE,
    derive_record_status,
    flatten_record,
    new_document,
    receipt_text,
    set_checklist,
)

LOGGER = logging.getLogger(__name__)

ID_NAMESPACE = "inbound_goods"
ID_TEMPLATE = "INV-{year}-{seq:05d}"


def _enum(value: VerificationStatus | str) -> VerificationStatus:
    return value if isinstance(value, VerificationStatus) else VerificationStatus(value)


def _iso(value: datetime | None) -> str | None:
    if value is None:
        return None
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("timestamps must be timezone-aware")
    return value.astimezone(timezone.utc).isoformat(timespec="seconds")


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
        unknown_roles = set(cameras or {}) - set(CAMERA_ROLES)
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
            cameras=cameras,
            plate=plate,
            vehicle_class=vehicle_class,
            vehicle_type_label=vehicle_type_label,
            material_expected=material_expected,
        )
        record = self.records.create_record(
            RECORD_TYPE,
            document,
            record_id=record_id,
            state="open",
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
            status = derive_record_status(document)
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
        state = _enum(status)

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
        state = _enum(status)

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
        state = _enum(status)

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
                doc["times"]["entry"] = _iso(entry)
            if exit is not None:
                doc["times"]["exit"] = _iso(exit)

        return self._update_doc(record_id, mutate, reason="times")

    def set_material_expected(
        self,
        record_id: str,
        value: str | None,
        *,
        source: str = "po",
        status: VerificationStatus | str = VerificationStatus.PENDING,
    ) -> Record:
        state = _enum(status)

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
        state = _enum(status)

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
        state = _enum(status)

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
        if gross_kg is not None and gross_kg < 0:
            raise ValueError("gross_kg must be >= 0")
        if tare_kg is not None and tare_kg < 0:
            raise ValueError("tare_kg must be >= 0")
        net: int | None = None
        if gross_kg is not None and tare_kg is not None:
            net = gross_kg - tare_kg
            if net < 0:
                raise ValueError("tare_kg must not exceed gross_kg")
        state = _enum(status)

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
        value = _enum(status)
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
        if role not in CAMERA_ROLES:
            raise KeyError(f"unknown evidence role: {role}")
        when = captured_at or utc_now()
        if data is None:
            if image_bgr is None:
                raise ValueError("provide image_bgr or data")
            evidence = self.evidence.capture(
                record_id=record_id,
                camera_id=camera_id,
                role=role,
                kind=kind,
                image_bgr=image_bgr,
                captured_at=when,
                meta=meta,
            )
        else:
            destination = self.evidence.paths.build(
                record_id=record_id,
                role=role,
                name=f"EV-{os.urandom(8).hex()}",
                captured_at=when,
            )
            evidence = self.evidence.write_bytes(
                evidence_id=f"EV-{os.urandom(8).hex()}",
                record_id=record_id,
                camera_id=camera_id,
                role=role,
                kind=kind,
                destination=destination,
                data=data,
                captured_at=when,
                meta=meta,
            )

        def mutate(doc: dict[str, Any]) -> None:
            doc["camera_evidence"][role] = {
                "camera_id": camera_id,
                "evidence_id": evidence.evidence_id,
                "status": evidence.status.value,
                "captured_at": _iso(when),
            }
            configured = [
                item
                for item in CAMERA_ROLES
                if doc["camera_evidence"].get(item, {}).get("camera_id")
            ]
            statuses = {
                item: EvidenceStatus(doc["camera_evidence"].get(item, {}).get("status", "pending"))
                for item in configured
            }
            if not configured:
                value = VerificationStatus.PENDING
            elif any(status is EvidenceStatus.FAILED for status in statuses.values()):
                value = VerificationStatus.FAILED
            elif all(status is EvidenceStatus.STORED for status in statuses.values()):
                value = VerificationStatus.VERIFIED
            else:
                value = VerificationStatus.PENDING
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
        status = derive_record_status(record.doc)
        self._update_doc(
            record_id,
            lambda doc: None,
            state="closed",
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
            state="closed",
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
