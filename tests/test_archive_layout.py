"""Drive folder layout mirrors local class grouping without sharing a folder."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from ingrav.contracts.records import EvidenceFile, EvidenceStatus
from ingrav.contracts.taxonomy import detection_folder_names
from ingrav.foundation.storage.archive.layout import (
    DETECTION_CLASS_FOLDERS,
    evidence_folder_parts,
    evidence_remote_name,
    evidence_remote_path,
)

WHEN = datetime(2026, 12, 14, 18, 0, tzinfo=timezone.utc)


def _evidence(
    *,
    evidence_id: str = "EV-0000000000000001",
    role: str = "detection",
    class_name: str | None = "truck",
    record_id: str | None = None,
    rel_path: str = "detections/trucks/2026-12-14_18-00-00_CAM_01_track_0001_EV-1.jpg",
) -> EvidenceFile:
    return EvidenceFile(
        evidence_id=evidence_id,
        record_id=record_id,
        camera_id="CAM_01",
        role=role,
        kind="detection" if role == "detection" else "receipt",
        rel_path=rel_path,
        status=EvidenceStatus.STORED,
        captured_at=WHEN,
        class_name=class_name,
    )


@pytest.mark.parametrize(
    ("class_name", "folder"),
    [
        ("truck", "trucks"),
        ("lorry", "trucks"),
        ("semi truck", "trucks"),
        ("bus", "buses"),
        ("coach", "buses"),
        ("car", "cars"),
        ("suv", "cars"),
        ("motorcycle", "motorcycles"),
        ("motorbike", "motorcycles"),
        ("forklift", "forklift"),
        ("Forklift XL", "forklift_xl"),
    ],
)
def test_detection_classes_mirror_the_local_plural_folder(
    class_name: str,
    folder: str,
) -> None:
    assert evidence_folder_parts(_evidence(class_name=class_name)) == (
        "detections",
        folder,
    )


@pytest.mark.parametrize("class_name", [None, "", "../escape", "a/b"])
def test_missing_or_unsafe_class_becomes_unknown(class_name: str | None) -> None:
    assert evidence_folder_parts(_evidence(class_name=class_name)) == (
        "detections",
        "unknown",
    )


def test_detection_class_comes_from_meta_when_the_column_is_blank() -> None:
    evidence = EvidenceFile(
        evidence_id="EV-0000000000000002",
        record_id=None,
        camera_id="CAM_01",
        role="detection",
        kind="detection",
        rel_path="detections/cars/a.jpg",
        status=EvidenceStatus.STORED,
        class_name=None,
        meta={"class_name": "car"},
    )
    assert evidence_folder_parts(evidence) == ("detections", "cars")


def test_record_evidence_uses_one_folder_per_record() -> None:
    evidence = _evidence(
        role="receipt",
        class_name=None,
        record_id="INV-2026-00001",
        rel_path="records/INV-2026-00001/receipt/EV-1.jpg",
    )
    assert evidence_folder_parts(evidence) == ("records", "INV-2026-00001")
    assert evidence_remote_name(evidence) == "EV-1.jpg"
    assert evidence_remote_path(evidence) == "records/INV-2026-00001/EV-1.jpg"


def test_unassigned_record_evidence_gets_an_explicit_folder() -> None:
    evidence = _evidence(
        role="receipt",
        class_name=None,
        record_id=None,
        rel_path="records/_unassigned/receipt/EV-1.jpg",
    )
    assert evidence_folder_parts(evidence) == ("records", "_unassigned")


def test_standard_class_folders_are_unique_and_plural() -> None:
    assert sorted(DETECTION_CLASS_FOLDERS) == list(DETECTION_CLASS_FOLDERS)
    assert set(DETECTION_CLASS_FOLDERS).issuperset({"cars", "trucks", "buses"})
    assert len(set(DETECTION_CLASS_FOLDERS)) == len(DETECTION_CLASS_FOLDERS)


def test_configured_class_folders_follow_the_detector_vocabulary() -> None:
    assert detection_folder_names(["car", "truck", "forklift"]) == (
        "cars",
        "forklift",
        "trucks",
    )
    assert detection_folder_names(["lorry", "coach", "SUV"]) == (
        "buses",
        "cars",
        "trucks",
    )
    assert detection_folder_names("car, truck,forklift") == ("cars", "forklift", "trucks")
    assert detection_folder_names(None) == DETECTION_CLASS_FOLDERS
