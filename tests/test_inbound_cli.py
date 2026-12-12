"""End-to-end tests for the inbound-goods operator CLI."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from ingrav.apps.inbound_cli import main

ENTRY = "2026-05-01T09:30:00+00:00"


def _run(tmp_path: Path, *args: str) -> int:
    return main(
        [
            "--db",
            str(tmp_path / "site.db"),
            "--evidence-root",
            str(tmp_path / "evidence"),
            "--export-root",
            str(tmp_path / "exports"),
            *args,
        ]
    )


def _create(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> str:
    assert (
        _run(
            tmp_path,
            "create",
            "--plate",
            "KA01AB1234",
            "--vehicle-class",
            "truck",
            "--material",
            "Copper Scrap",
            "--camera",
            "gate_front=CAM_01",
            "--camera",
            "side_view=CAM_03",
            "--entry",
            ENTRY,
        )
        == 0
    )
    return capsys.readouterr().out.strip().splitlines()[0]


def test_create_show_weight_verify_close(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    record_id = _create(tmp_path, capsys)
    assert record_id.startswith("INV-2026-")

    assert _run(tmp_path, "weight", record_id, "--gross", "38420", "--tare", "12150") == 0
    assert "net=26270 status=PENDING" in capsys.readouterr().out

    assert (
        _run(
            tmp_path,
            "weight",
            record_id,
            "--gross",
            "38420",
            "--tare",
            "12150",
            "--status",
            "VERIFIED",
        )
        == 0
    )
    capsys.readouterr()

    assert _run(tmp_path, "verify", record_id) == 0
    capsys.readouterr()

    assert _run(tmp_path, "show", record_id) == 0
    receipt = capsys.readouterr().out
    assert f"ID: {record_id}" in receipt
    assert "Truck number plate: KA01AB1234  [✓ VERIFIED]" in receipt
    assert "Weight captured: ✓ VERIFIED" in receipt

    assert _run(tmp_path, "close", record_id) == 0
    assert "state=closed" in capsys.readouterr().out
    assert list((tmp_path / "evidence").rglob("manifest.json"))


def test_evidence_image_is_stored_and_listed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    record_id = _create(tmp_path, capsys)
    image = tmp_path / "gate.jpg"
    assert cv2.imwrite(str(image), np.zeros((12, 20, 3), dtype=np.uint8))

    assert (
        _run(
            tmp_path,
            "evidence",
            record_id,
            "--role",
            "gate_front",
            "--camera",
            "CAM_01",
            "--image",
            str(image),
        )
        == 0
    )
    output = capsys.readouterr().out
    assert " stored " in output
    assert "gate_front" in output
    assert "records/" in output

    assert _run(tmp_path, "close", record_id) == 0
    capsys.readouterr()
    assert _run(tmp_path, "export") == 0
    assert "events:" in capsys.readouterr().out
    for name in ("inbound_events.csv", "evidence_index.csv", "detections.csv"):
        assert (tmp_path / "exports" / name).is_file()
    assert (
        (tmp_path / "exports" / "detections.csv")
        .read_text(encoding="utf-8")
        .startswith("detection_id,camera_id,frame_id,track_id,")
    )
    assert (
        (tmp_path / "exports" / "evidence_index.csv")
        .read_text(encoding="utf-8")
        .startswith("evidence_id,record_id,detection_id,")
    )
    receipts = list((tmp_path / "exports" / "receipts").glob("*.txt"))
    assert len(receipts) == 1
    assert record_id in receipts[0].name


def test_missing_image_fails_without_creating_evidence(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    record_id = _create(tmp_path, capsys)
    assert (
        _run(
            tmp_path,
            "evidence",
            record_id,
            "--role",
            "gate_front",
            "--camera",
            "CAM_01",
            "--image",
            str(tmp_path / "missing.jpg"),
        )
        == 2
    )
    assert not (tmp_path / "evidence").exists()


def test_unknown_record_and_role_are_reported(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], caplog: pytest.LogCaptureFixture
) -> None:
    assert _run(tmp_path, "show", "INV-2026-99999") == 2
    assert "unknown record" in caplog.text.lower()
    assert _run(tmp_path, "create", "--camera", "roof=CAM_01") == 2
    assert "unknown camera role" in caplog.text.lower()


def test_checklist_and_sweep_commands(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    record_id = _create(tmp_path, capsys)
    assert _run(tmp_path, "checklist", record_id, "--item", "tracked", "--status", "VERIFIED") == 0
    assert "tracked=VERIFIED" in capsys.readouterr().out
    assert _run(tmp_path, "sweep") == 0
    assert "finalised=0 failed=0 skipped=0" in capsys.readouterr().out
    assert _run(tmp_path, "health") == 0
    assert "'records': 1" in capsys.readouterr().out
