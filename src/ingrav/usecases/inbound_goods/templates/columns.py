"""Export column definitions owned by the inbound-goods use case.

Storage writes the files; the use case decides which document paths become
columns and in what order.  Files are generated from the database, never edited
by hand.
"""

from __future__ import annotations

from ingrav.foundation.storage.exporters import Column

INBOUND_COLUMNS: tuple[Column, ...] = (
    Column("ID", "transaction_id"),
    Column("Truck number plate", "truck.plate.value"),
    Column("Plate status", "truck.plate.status"),
    Column("Vehicle type", "truck.vehicle_type_label.value"),
    Column("Vehicle class", "truck.vehicle_class.value"),
    Column("Entry time", "times.entry"),
    Column("Exit time", "times.exit"),
    Column("Material expected", "material.expected.value"),
    Column("Material visual check", "material.visual_check.value"),
    Column("Cover colour", "material.cover.colour"),
    Column("Cover coverage %", "material.cover.coverage_pct"),
    Column("Cover status", "material.cover.status"),
    Column("Gross weight kg", "weight.gross_kg"),
    Column("Tare weight kg", "weight.tare_kg"),
    Column("Net weight kg", "weight.net_kg"),
    Column("Gate front camera", "camera_evidence.gate_front.camera_id"),
    Column("Side view camera", "camera_evidence.side_view.camera_id"),
    Column("Rear view camera", "camera_evidence.rear_view.camera_id"),
    Column("Weighbridge camera", "camera_evidence.weighbridge.camera_id"),
    Column("Identity verified", "checklist.identity"),
    Column("Vehicle tracked", "checklist.tracked"),
    Column("Cover verified", "checklist.cover"),
    Column("Weight captured", "checklist.weight"),
    Column("Evidence stored", "checklist.evidence"),
    Column("Record status", "record.status"),
    Column("Record state", "record.state"),
    Column("Record version", "record.version"),
)

DETECTION_COLUMNS: tuple[Column, ...] = (
    Column("Detection ID", "detection_id"),
    Column("ID", "record_id"),
    Column("Camera", "camera_id"),
    Column("Frame", "frame_id"),
    Column("Captured at", "captured_at"),
    Column("Class", "class_name"),
    Column("Confidence", "confidence"),
    Column("X1", "box.x0"),
    Column("Y1", "box.y0"),
    Column("X2", "box.x1"),
    Column("Y2", "box.y1"),
    Column("Model run", "model_run_id"),
)

EVIDENCE_COLUMNS: tuple[Column, ...] = (
    Column("ID", "record_id"),
    Column("Evidence ID", "evidence_id"),
    Column("Role", "role"),
    Column("Kind", "kind"),
    Column("Camera", "camera_id"),
    Column("Captured at", "captured_at"),
    Column("Status", "status"),
    Column("Width", "width"),
    Column("Height", "height"),
    Column("SHA-256", "sha256"),
    Column("Relative path", "rel_path"),
)

__all__ = ["DETECTION_COLUMNS", "EVIDENCE_COLUMNS", "INBOUND_COLUMNS"]
