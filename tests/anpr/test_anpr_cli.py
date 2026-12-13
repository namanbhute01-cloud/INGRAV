"""Module 02 CLI smoke tests (A-16): check, read, detect, run, benchmark, export."""

from __future__ import annotations

import csv
import json
import sqlite3
from pathlib import Path

import cv2
import numpy as np

from anpr_core.main import build_parser, main


def _write_image(path: Path, *, width: int = 200, height: int = 60) -> Path:
    image = np.full((height, width, 3), 80, dtype=np.uint8)
    if not cv2.imwrite(str(path), image):
        raise RuntimeError(f"cannot write {path}")
    return path


def _write_csv(path: Path, header: list[str], rows: list[list[str]]) -> Path:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)
    return path


def test_parser_exposes_all_p1e_commands() -> None:
    parser = build_parser()
    for command in ("check", "read", "detect", "run", "benchmark", "plates", "export"):
        assert parser.parse_args([command, *_required_args(command)]).command == command


def _required_args(command: str) -> list[str]:
    return {
        "read": ["--image", "x.jpg"],
        "detect": ["--image", "x.jpg"],
        "run": ["--source", "x.mp4"],
        "benchmark": ["--crops", "x", "--labels", "y.csv"],
        "export": [],
    }.get(command, [])


def test_check_reports_backends_and_manifest(capsys) -> None:
    code = main(["check"])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["module"] == "ingrav.capabilities.anpr"
    assert payload["python"]
    assert payload["opencv"]
    assert "fake" in payload["backends"]["detectors"]
    assert "fake" in payload["backends"]["ocr"]
    assert "hardware" in payload
    assert payload["models_manifest"]["present"] is True


def test_read_with_fake_ocr(tmp_path: Path, capsys) -> None:
    image = _write_image(tmp_path / "crop.jpg")
    code = main(["read", "--image", str(image), "--ocr", "fake", "--json"])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["backend"] == "fake"
    assert payload["text_raw"] == "MH12AB1234"
    assert payload["text_normalised"] == "MH12AB1234"
    assert payload["valid_format"] == "standard"
    assert payload["corrected"] is False
    assert payload["confidence"] == 0.9
    assert payload["preprocess"]["crops"] == 1


def test_read_without_json_prints_text(tmp_path: Path, capsys) -> None:
    image = _write_image(tmp_path / "crop.jpg")
    code = main(["read", "--image", str(image), "--ocr", "fake"])
    assert code == 0
    assert capsys.readouterr().out.strip() == "MH12AB1234"


def test_detect_with_fakes_writes_evidence(tmp_path: Path, capsys) -> None:
    image = _write_image(tmp_path / "frame.jpg", width=320, height=240)
    output = tmp_path / "detect"
    code = main(
        [
            "detect",
            "--image",
            str(image),
            "--detector",
            "fake",
            "--ocr",
            "fake",
            "--out",
            str(output),
            "--no-quality-gate",
        ]
    )
    assert code == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["plates"] == 1
    assert summary["passed_quality"] == 1
    assert output.joinpath("annotated.jpg").is_file()
    assert cv2.imread(str(output / "annotated.jpg")) is not None

    payload = json.loads((output / "plates.json").read_text(encoding="utf-8"))
    (plate,) = payload["plates"]
    assert plate["text_normalised"] == "MH12AB1234"
    assert plate["valid_format"] == "standard"
    assert plate["corrected"] is False
    assert plate["ocr_confidence"] == 0.9
    assert plate["box"][2] > plate["box"][0]
    assert payload["detector"] == "fake"
    assert payload["ocr"] == "fake"


def test_detect_without_ocr_reports_boxes(tmp_path: Path, capsys) -> None:
    image = _write_image(tmp_path / "frame.jpg", width=320, height=240)
    code = main(
        [
            "detect",
            "--image",
            str(image),
            "--detector",
            "fake",
            "--ocr",
            "none",
            "--no-quality-gate",
        ]
    )
    assert code == 0
    assert json.loads(capsys.readouterr().out)["plates"] == 1


def test_run_with_fakes_builds_a_plate_list(sample_clip: Path, tmp_path: Path, capsys) -> None:
    output = tmp_path / "run"
    code = main(
        [
            "run",
            "--source",
            str(sample_clip),
            "--detector",
            "fake",
            "--ocr",
            "fake",
            "--out",
            str(output),
            "--max-frames",
            "12",
            "--no-quality-gate",
        ]
    )
    assert code == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["frames_processed"] == 12
    assert summary["readings"] >= 1

    payload = json.loads((output / "plates.json").read_text(encoding="utf-8"))
    reading = payload["readings"][0]
    assert reading["text_final"] == "MH12AB1234"
    assert reading["status"] in {"provisional", "confirmed"}
    assert reading["frames_used"] >= 1
    assert payload["note"].startswith("single ROI pseudo-track")
    assert output.joinpath("plates.csv").is_file()
    with (output / "plates.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert rows[0]["text_final"] == "MH12AB1234"


def test_benchmark_cli_writes_reports_and_ab_variants(tmp_path: Path) -> None:
    images = tmp_path / "images"
    images.mkdir()
    _write_image(images / "a.jpg")
    labels = _write_csv(
        tmp_path / "labels.csv",
        ["file", "plate_text", "plate_width_px"],
        [["a.jpg", "MH 12 AB 1234", "200"]],
    )
    json_path = tmp_path / "report.json"
    markdown_path = tmp_path / "report.md"
    code = main(
        [
            "benchmark",
            "--crops",
            str(images),
            "--labels",
            str(labels),
            "--ocr",
            "fake",
            "--clahe",
            "both",
            "--quiet",
            "--json",
            str(json_path),
            "--markdown",
            str(markdown_path),
        ]
    )
    assert code == 0
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["module"] == "ingrav.capabilities.anpr"
    assert payload["samples"] == 1
    assert [case["case"] for case in payload["ocr_cases"]] == [
        "fake[fake]",
        "fake[fake]+clahe",
    ]
    assert payload["ocr_cases"][0]["accuracy"]["exact_match_rate"] == 1.0
    markdown = markdown_path.read_text(encoding="utf-8")
    assert "# Module 02 ANPR benchmark" in markdown
    assert "+clahe" in markdown


def test_benchmark_cli_strict_fails_on_broken_backend(tmp_path: Path, capsys, monkeypatch) -> None:
    from anpr_core.ocr.fake import FakePlateOcr

    images = tmp_path / "images"
    images.mkdir()
    _write_image(images / "a.jpg")
    labels = _write_csv(tmp_path / "labels.csv", ["file", "plate_text"], [["a.jpg", "MH12AB1234"]])
    monkeypatch.setattr(
        "anpr_core.main._build_ocr", lambda *args, **kwargs: FakePlateOcr(fail=True)
    )
    json_path = tmp_path / "report.json"
    code = main(
        [
            "benchmark",
            "--crops",
            str(images),
            "--labels",
            str(labels),
            "--ocr",
            "fake",
            "--strict",
            "--quiet",
            "--json",
            str(json_path),
        ]
    )
    assert code == 1
    assert "error:" not in capsys.readouterr().err
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["ocr_cases"][0]["error"]
    assert payload["ocr_cases"][0]["ok"] is False


def _create_registry_db(path: Path) -> None:
    connection = sqlite3.connect(str(path))
    try:
        connection.executescript(
            """
            CREATE TABLE plate_records (
              plate_id INTEGER PRIMARY KEY AUTOINCREMENT,
              camera_id TEXT NOT NULL,
              text_auto TEXT, text_final TEXT,
              status TEXT NOT NULL,
              valid_format TEXT, confidence REAL,
              sightings INTEGER NOT NULL DEFAULT 1,
              track_ids_json TEXT NOT NULL,
              first_seen TEXT NOT NULL, last_seen TEXT NOT NULL,
              vehicle_class TEXT, event_id INTEGER,
              alternatives_json TEXT,
              best_plate_crop TEXT, best_vehicle_crop TEXT, sha256_plate TEXT,
              possible_duplicate_of INTEGER REFERENCES plate_records(plate_id),
              corrected_by TEXT, corrected_at TEXT,
              model_info_json TEXT,
              created_at TEXT NOT NULL, updated_at TEXT NOT NULL
            );
            """
        )
        connection.execute(
            """
            INSERT INTO plate_records (
              camera_id, text_auto, text_final, status, valid_format, confidence,
              sightings, track_ids_json, first_seen, last_seen, vehicle_class,
              best_plate_crop, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "CAM_01",
                "MH12AB1234",
                "MH12AB1234",
                "confirmed",
                "standard",
                0.91,
                2,
                "[1, 4]",
                "2026-01-01T10:00:00+00:00",
                "2026-01-01T10:05:00+00:00",
                "truck",
                "data/evidence/plates/plate.jpg",
                "2026-01-01T10:00:00+00:00",
                "2026-01-01T10:05:00+00:00",
            ),
        )
        connection.commit()
    finally:
        connection.close()


def test_export_csv_and_jsonl_is_read_only(tmp_path: Path, capsys) -> None:
    database = tmp_path / "registry.db"
    _create_registry_db(database)
    before = database.read_bytes()

    assert main(["export", "--db", str(database), "--format", "csv"]) == 0
    rows = list(csv.DictReader(capsys.readouterr().out.splitlines()))
    assert rows[0]["text_final"] == "MH12AB1234"
    assert rows[0]["plate_crop_path"] == "data/evidence/plates/plate.jpg"
    assert rows[0]["sightings"] == "2"
    assert database.read_bytes() == before

    assert main(["export", "--db", str(database), "--format", "jsonl"]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    payload = json.loads(lines[0])
    assert payload["camera_id"] == "CAM_01"
    assert payload["vehicle_class"] == "truck"
    assert database.read_bytes() == before


def test_plates_lists_filtered_rows_read_only(tmp_path: Path, capsys) -> None:
    database = tmp_path / "registry.db"
    _create_registry_db(database)
    before = database.read_bytes()

    assert main(["plates", "--db", str(database), "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["plates"][0]["text_final"] == "MH12AB1234"
    assert payload["plates"][0]["camera_id"] == "CAM_01"
    assert payload["next_before_plate_id"] is None
    assert database.read_bytes() == before

    assert (
        main(
            [
                "plates",
                "--db",
                str(database),
                "--status",
                "confirmed",
                "--camera",
                "CAM_01",
                "--text",
                "MH12",
                "--since",
                "2026-01-01T00:00:00+05:30",
                "--format",
                "json",
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert len(payload["plates"]) == 1

    assert (
        main(
            [
                "plates",
                "--db",
                str(database),
                "--status",
                "unreadable",
                "--format",
                "json",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["plates"] == []

    assert main(["plates", "--db", str(database), "--limit", "1", "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["next_before_plate_id"] == 1

    assert (
        main(
            [
                "plates",
                "--db",
                str(database),
                "--limit",
                "1",
                "--before",
                "1",
                "--format",
                "json",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["plates"] == []

    assert main(["plates", "--db", str(database)]) == 0
    assert "MH12AB1234" in capsys.readouterr().out
    assert database.read_bytes() == before


def test_plates_rejects_invalid_filters(tmp_path: Path, capsys) -> None:
    database = tmp_path / "registry.db"
    _create_registry_db(database)
    assert main(["plates", "--db", str(database), "--since", "yesterday"]) == 2
    assert "ISO-8601" in capsys.readouterr().err
    assert main(["plates", "--db", str(database), "--limit", "0"]) == 2
    assert "limit" in capsys.readouterr().err


def test_export_missing_database_and_table(tmp_path: Path, capsys) -> None:
    assert main(["export", "--db", str(tmp_path / "absent.db")]) == 2
    assert "database not found" in capsys.readouterr().err

    empty = tmp_path / "empty.db"
    sqlite3.connect(str(empty)).close()
    assert main(["export", "--db", str(empty)]) == 2
    assert "plate_records" in capsys.readouterr().err


def test_cli_errors_are_clean(tmp_path: Path, capsys) -> None:
    assert main(["read", "--image", str(tmp_path / "missing.jpg"), "--ocr", "fake"]) == 2
    assert "cannot decode image" in capsys.readouterr().err

    image = _write_image(tmp_path / "crop.jpg")
    assert main(["read", "--image", str(image), "--ocr", "nope"]) == 2
    assert "unknown plate OCR backend" in capsys.readouterr().err

    assert (
        main(
            [
                "detect",
                "--image",
                str(image),
                "--detector",
                "fake",
                "--roi",
                "0.1,0.2,0.3",
            ]
        )
        == 2
    )
    assert "--roi" in capsys.readouterr().err

    assert (
        main(
            [
                "run",
                "--source",
                "clip.mp4",
                "--detector",
                "fake",
                "--ocr",
                "none",
            ]
        )
        == 2
    )
    assert "requires an OCR backend" in capsys.readouterr().err
