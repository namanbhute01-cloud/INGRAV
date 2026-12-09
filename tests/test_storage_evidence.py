"""Evidence paths, staged writes, manifests, sweeping and CSV exports."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

from ingrav.contracts.records import EvidenceStatus
from ingrav.foundation.storage.evidence import (
    EvidenceRepository,
    EvidenceWriter,
    PathError,
    PathManager,
)
from ingrav.foundation.storage.exporters import (
    Column,
    append_csv,
    resolve_path,
    write_csv,
    write_jsonl,
)
from ingrav.foundation.storage.records import RecordStore


@pytest.fixture
def stack(tmp_path: Path) -> tuple[RecordStore, EvidenceWriter]:
    store = RecordStore(tmp_path / "db.sqlite")
    writer = EvidenceWriter(EvidenceRepository(store), PathManager(tmp_path / "evidence"))
    try:
        yield store, writer
    finally:
        store.close()


def _write(writer: EvidenceWriter, record_id: str = "INV-2026-00001") -> object:
    destination = writer.paths.build(record_id=record_id, role="gate_front", name="first")
    return writer.write_bytes(
        evidence_id="EV-1",
        record_id=record_id,
        camera_id="CAM_01",
        role="gate_front",
        kind="first",
        destination=destination,
        data=b"jpeg-bytes",
        captured_at=datetime.now(timezone.utc),
        width=20,
        height=10,
    )


def test_paths_are_relative_and_reject_traversal(tmp_path: Path) -> None:
    manager = PathManager(tmp_path / "root")
    destination = manager.build(record_id="INV-1", role="gate_front", name="frame")
    assert destination.relative.endswith("/INV-1/gate_front/frame.jpg")
    assert not Path(destination.relative).is_absolute()
    assert destination.absolute.is_relative_to(manager.root)
    assert manager.resolve(destination.relative) == destination.absolute

    escaped = manager.build(record_id="../escape", role="a", name="b")
    assert escaped.absolute.is_relative_to(manager.root)
    with pytest.raises(PathError):
        manager.build(record_id="..", role="a", name="b")
    with pytest.raises(PathError):
        manager.resolve("/etc/passwd")
    with pytest.raises(PathError):
        manager.build(record_id="ok", role="..", name="b")


def test_staged_write_persists_file_and_row(stack: tuple[RecordStore, EvidenceWriter]) -> None:
    _store, writer = stack
    sentinel = datetime(2026, 3, 4, 5, 6, 7, tzinfo=timezone.utc)
    destination = writer.paths.build(
        record_id="INV-1", role="gate_front", name="first", captured_at=sentinel
    )
    evidence = writer.write_bytes(
        evidence_id="EV-1",
        record_id="INV-1",
        camera_id="CAM_01",
        role="gate_front",
        kind="first",
        destination=destination,
        data=b"payload",
        captured_at=sentinel,
        width=640,
        height=480,
    )
    assert evidence.status is EvidenceStatus.STORED
    assert evidence.rel_path == destination.relative
    assert evidence.sha256 is not None
    assert evidence.size == len(b"payload")
    assert destination.absolute.read_bytes() == b"payload"
    assert not destination.absolute.with_name("first.jpg.partial").exists()


def test_capture_encodes_a_bgr_frame(stack: tuple[RecordStore, EvidenceWriter]) -> None:
    _store, writer = stack
    image = np.zeros((12, 30, 3), dtype=np.uint8)
    evidence = writer.capture(
        record_id="INV-1",
        camera_id="CAM_01",
        role="gate_front",
        kind="first",
        image_bgr=image,
    )
    assert evidence.status is EvidenceStatus.STORED
    assert (evidence.width, evidence.height) == (30, 12)
    assert writer.paths.resolve(evidence.rel_path).read_bytes().startswith(b"\xff\xd8")


def test_failed_write_leaves_failed_row_and_no_partial(
    stack: tuple[RecordStore, EvidenceWriter], monkeypatch: pytest.MonkeyPatch
) -> None:
    _store, writer = stack

    def broken(*_args: object, **_kwargs: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr("ingrav.foundation.storage.evidence.os.replace", broken)
    evidence = _write(writer)
    assert evidence.status is EvidenceStatus.FAILED
    assert "disk full" in (evidence.error or "")
    assert not list(writer.paths.root.rglob("*.partial"))


def test_sweep_finalises_existing_file_and_fails_missing(
    stack: tuple[RecordStore, EvidenceWriter],
) -> None:
    _store, writer = stack
    stored = _write(writer)
    assert stored.status is EvidenceStatus.STORED

    # A pending row whose file never arrived.
    pending = writer.repository.create_pending(
        evidence_id="EV-missing",
        record_id="INV-1",
        camera_id="CAM_01",
        role="gate_front",
        kind="first",
        rel_path=writer.paths.build(record_id="INV-1", role="gate_front", name="missing").relative,
        captured_at=None,
    )
    assert pending.status is EvidenceStatus.PENDING
    # Force the cutoff so a just-created row is considered.
    report = writer.sweep(stale_minutes=-1)
    assert report["failed"] == 1
    assert writer.repository.require("EV-missing").status is EvidenceStatus.FAILED


def test_manifest_and_orphan_detection(stack: tuple[RecordStore, EvidenceWriter]) -> None:
    _store, writer = stack
    _write(writer)
    manifest = writer.manifest("INV-2026-00001")
    assert manifest["record_id"] == "INV-2026-00001"
    assert manifest["files"][0]["role"] == "gate_front"
    target = writer.write_manifest("INV-2026-00001")
    assert target.is_file()
    assert "EV-1" in target.read_text()

    orphan = writer.paths.root / "stray" / "image.jpg"
    orphan.parent.mkdir(parents=True)
    orphan.write_bytes(b"x")
    assert writer.orphans() == ["stray/image.jpg"]


def test_csv_export_neutralises_formulas_and_json_columns(tmp_path: Path) -> None:
    columns = (
        Column("Name", "truck.plate.value"),
        Column("Meta", "meta", format="json"),
        Column("Missing", "not.there", default="n/a"),
    )
    rows = [
        {"truck": {"plate": {"value": "=cmd|' /C calc'!A0"}}, "meta": {"b": 1, "a": 2}},
        {"truck": {}, "meta": []},
    ]
    path = write_csv(tmp_path / "out.csv", columns, rows)
    text = path.read_text(encoding="utf-8")
    assert text.splitlines()[0] == "Name,Meta,Missing"
    assert "'=cmd" in text
    assert '"{""a"": 2, ""b"": 1}"' in text
    assert text.splitlines()[-1].endswith(",n/a")


def test_append_csv_writes_header_once_and_jsonl_is_atomic(tmp_path: Path) -> None:
    columns = (Column("N", "n"),)
    path = append_csv(tmp_path / "log.csv", columns, [{"n": 1}])
    append_csv(path, columns, [{"n": 2}])
    assert path.read_text(encoding="utf-8").splitlines() == ["N", "1", "2"]

    jsonl = write_jsonl(tmp_path / "rows.jsonl", [{"b": 2, "a": 1}])
    assert jsonl.read_text(encoding="utf-8") == '{"a": 1, "b": 2}\n'


def test_resolve_path_supports_pointer_and_dots() -> None:
    document = {"a": {"b": [{"c": 7}]}, "list": [1, 2]}
    assert resolve_path(document, "a.b.0.c") == 7
    assert resolve_path(document, "/a/b/0/c") == 7
    assert resolve_path(document, "list/1") == 2
    assert resolve_path(document, "list/9") is None
    assert resolve_path(document, "") is document


def test_evidence_root_is_created_on_demand(stack: tuple[RecordStore, EvidenceWriter]) -> None:
    _store, writer = stack
    assert not writer.paths.root.exists()
    _write(writer)
    assert writer.paths.root.is_dir()
