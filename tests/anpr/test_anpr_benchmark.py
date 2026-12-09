"""Module 02 benchmark labels, accuracy maths and runner (A-15, A-17)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from anpr_core.benchmark import (
    AccuracyAccumulator,
    DetectorCase,
    LatencyStats,
    OcrCase,
    TextMetrics,
    VoteAccumulator,
    character_error_rate,
    exact_match,
    load_labels,
    load_plate_samples,
    match_boxes,
    normalise_read,
    run_benchmark,
    vote_text,
)
from anpr_core.benchmark.labels import PlateLabel, resolve_label_file
from anpr_core.detect.fake import FakePlateDetector
from anpr_core.ocr.fake import FakePlateOcr
from ingrav_contracts.types import PRect


def _write_csv(path: Path, header: list[str], rows: list[list[str]]) -> Path:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)
    return path


def _write_image(path: Path, *, width: int = 200, height: int = 60) -> Path:
    image = np.full((height, width, 3), 90, dtype=np.uint8)
    if not cv2.imwrite(str(path), image):
        raise RuntimeError(f"cannot write {path}")
    return path


def _crop_labels(tmp_path: Path) -> tuple[Path, Path]:
    """Three crops: two reads of one vehicle plus one too-small plate."""
    images = tmp_path / "images"
    images.mkdir()
    for name in ("a.jpg", "b.jpg", "c.jpg"):
        _write_image(images / name)
    labels = _write_csv(
        tmp_path / "labels.csv",
        ["file", "plate_text", "plate_width_px", "vehicle_id"],
        [
            ["a.jpg", "MH 12 AB 1234", "200", "veh-1"],
            ["b.jpg", "MH12AB1234", "200", "veh-1"],
            ["c.jpg", "KA01AB1234", "40", "veh-2"],
        ],
    )
    return images, labels


# --------------------------------------------------------------------- A-17


def test_load_labels_parses_optional_columns(tmp_path: Path) -> None:
    labels = _write_csv(
        tmp_path / "labels.csv",
        [
            "file",
            "plate_text",
            "plate_width_px",
            "plate_box",
            "vehicle_box",
            "vehicle_id",
            "scenario",
            "notes",
        ],
        [
            ["crop.jpg", "MH 12 AB 1234", "120", "", "", "", "", "front"],
            ["frame.jpg", "KA01AB1234", "", "10,20,300,340", "100,120,400,300", "veh-1", "day", ""],
        ],
    )
    parsed = load_labels(labels)
    assert len(parsed) == 2
    crop, frame = parsed
    assert crop.text_expected == "MH12AB1234"
    assert crop.measured_width() == 120
    assert not crop.is_negative
    assert not crop.is_frame
    assert frame.measured_width() == 290
    assert frame.plate_box == PRect(10, 20, 300, 340)
    assert frame.vehicle_box == PRect(100, 120, 400, 300)
    assert frame.vehicle_id == "veh-1"
    assert frame.scenario == "day"
    assert frame.is_frame


def test_load_labels_allows_negative_rows(tmp_path: Path) -> None:
    labels = _write_csv(tmp_path / "labels.csv", ["file", "plate_text"], [["empty.jpg", ""]])
    (label,) = load_labels(labels)
    assert label.is_negative
    assert label.text_expected == ""


def test_load_labels_rejects_typos_and_duplicates(tmp_path: Path) -> None:
    unknown = _write_csv(
        tmp_path / "unknown.csv", ["file", "plate_text", "widht"], [["a.jpg", "MH12AB1234", "1"]]
    )
    with pytest.raises(ValueError, match="unknown label column"):
        load_labels(unknown)

    duplicate = _write_csv(
        tmp_path / "duplicate.csv", ["file", "plate_text"], [["a.jpg", "X"], ["a.jpg", "Y"]]
    )
    with pytest.raises(ValueError, match="duplicate file"):
        load_labels(duplicate)

    missing = _write_csv(tmp_path / "missing.csv", ["file"], [["a.jpg"]])
    with pytest.raises(ValueError, match="missing required column"):
        load_labels(missing)

    empty = _write_csv(tmp_path / "empty.csv", ["file", "plate_text"], [])
    with pytest.raises(ValueError, match="no data rows"):
        load_labels(empty)

    bad_box = _write_csv(
        tmp_path / "badbox.csv",
        ["file", "plate_text", "plate_box"],
        [["a.jpg", "MH12AB1234", "1,2,3"]],
    )
    with pytest.raises(ValueError, match="x0,y0,x1,y1"):
        load_labels(bad_box)

    bad_width = _write_csv(
        tmp_path / "badwidth.csv",
        ["file", "plate_text", "plate_width_px"],
        [["a.jpg", "MH12AB1234", "0"]],
    )
    with pytest.raises(ValueError, match="plate_width_px"):
        load_labels(bad_width)


def test_plate_label_requires_normalised_expected_text() -> None:
    with pytest.raises(ValueError, match="text_expected"):
        PlateLabel(file="a.jpg", plate_text="MH 12 AB 1234", text_expected="MH 12 AB 1234")
    with pytest.raises(ValueError, match="file"):
        PlateLabel(file=" ", plate_text="MH12AB1234", text_expected="MH12AB1234")
    with pytest.raises(ValueError, match="plate_width_px"):
        PlateLabel(
            file="a.jpg",
            plate_text="MH12AB1234",
            text_expected="MH12AB1234",
            plate_width_px=0,
        )
    with pytest.raises(ValueError, match="plate_box"):
        PlateLabel(
            file="a.jpg",
            plate_text="MH12AB1234",
            text_expected="MH12AB1234",
            plate_box=PRect(10, 10, 10, 20),
        )
    with pytest.raises(ValueError, match="vehicle_id"):
        PlateLabel(
            file="a.jpg",
            plate_text="MH12AB1234",
            text_expected="MH12AB1234",
            vehicle_id=" ",
        )


def test_label_parser_reports_field_errors(tmp_path: Path) -> None:
    bad_number = _write_csv(
        tmp_path / "badnumber.csv",
        ["file", "plate_text", "plate_box"],
        [["a.jpg", "MH12AB1234", "1,x,3,4"]],
    )
    with pytest.raises(ValueError, match="values must be numbers"):
        load_labels(bad_number)

    bad_int = _write_csv(
        tmp_path / "badint.csv",
        ["file", "plate_text", "plate_width_px"],
        [["a.jpg", "MH12AB1234", "wide"]],
    )
    with pytest.raises(ValueError, match="must be an integer"):
        load_labels(bad_int)

    blank_file = _write_csv(
        tmp_path / "blankfile.csv",
        ["file", "plate_text"],
        [["", "MH12AB1234"]],
    )
    with pytest.raises(ValueError, match="file must not be empty"):
        load_labels(blank_file)

    no_header = tmp_path / "noheader.csv"
    no_header.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="no header"):
        load_labels(no_header)

    with pytest.raises(FileNotFoundError):
        load_labels(tmp_path / "absent.csv")


def test_label_parser_ignores_extra_csv_cells(tmp_path: Path) -> None:
    labels = _write_csv(
        tmp_path / "extra.csv",
        ["file", "plate_text"],
        [["a.jpg", "MH12AB1234", "ignored"]],
    )
    (label,) = load_labels(labels)
    assert label.file == "a.jpg"


def test_resolve_label_file_relative_and_absolute(tmp_path: Path) -> None:
    label = PlateLabel(file="crop.jpg", plate_text="MH12AB1234", text_expected="MH12AB1234")
    assert resolve_label_file(tmp_path, label) == tmp_path / "crop.jpg"
    absolute = PlateLabel(
        file=str(tmp_path / "other.jpg"),
        plate_text="MH12AB1234",
        text_expected="MH12AB1234",
    )
    assert resolve_label_file(tmp_path, absolute) == tmp_path / "other.jpg"


def test_exact_match_and_character_error_rate() -> None:
    assert normalise_read("mh 12-ab 1234") == "MH12AB1234"
    assert exact_match("MH 12 AB 1234", "mh12ab1234")
    assert not exact_match("MH12AB1234", "MH12AB1235")

    assert character_error_rate("MH12AB1234", "MH12AB1234") == 0.0
    assert character_error_rate("MH12AB1234", "MH12AB1235") == pytest.approx(0.1)
    assert character_error_rate("", "AB") == pytest.approx(2.0)
    assert character_error_rate("AB", "") == pytest.approx(1.0)


def test_accuracy_accumulator_and_text_metrics() -> None:
    accumulator = AccuracyAccumulator()
    accumulator.add("MH12AB1234", "MH 12 AB 1234")
    accumulator.add("KA01AB1234", "KA01AB1235")
    metrics = accumulator.report()
    assert metrics.samples == 2
    assert metrics.exact_matches == 1
    assert metrics.exact_match_rate == pytest.approx(0.5)
    assert metrics.character_errors == 1
    assert metrics.characters == 20
    assert metrics.cer == pytest.approx(0.05)
    assert metrics.as_dict()["cer"] == 0.05

    empty = TextMetrics(0, 0, 0, 0)
    assert empty.exact_match_rate == 0.0
    assert empty.cer == 0.0
    with pytest.raises(ValueError, match="exact_matches"):
        TextMetrics(1, 2, 0, 10)
    with pytest.raises(ValueError, match="counters"):
        TextMetrics(-1, 0, 0, 0)


def test_vote_text_prefers_weighted_consensus() -> None:
    assert (
        vote_text(
            [
                ("MH12AB1234", 0.9),
                ("MH12AB1235", 0.2),
                ("MH12AB1234", 0.8),
            ]
        )
        == "MH12AB1234"
    )
    # Equal weight: the majority count wins.
    assert (
        vote_text([("AA11AA1111", 0.5), ("BB22BB2222", 0.5), ("AA11AA1111", 0.5)]) == "AA11AA1111"
    )
    assert vote_text([("", 0.9)]) is None
    assert vote_text([]) is None


def test_vote_accumulator_reports_multi_read_groups() -> None:
    votes = VoteAccumulator()
    votes.add("veh-1", "MH12AB1234", "MH12AB1234", 0.9)
    votes.add("veh-1", "MH12AB1234", "MH12AB1235", 0.4)
    votes.add("veh-2", "KA01AB1234", "KA01AB1234", 0.8)
    votes.add("veh-2", "KA01AB1234", "KA01AB1234", 0.7)
    votes.add("veh-3", "DL01AB1234", "DL01AB1234", 0.9)
    report = votes.report()
    assert report is not None
    assert report.groups == 2
    assert report.readings == 4
    assert report.exact_matches == 2
    assert report.exact_match_rate == 1.0
    assert report.cer == 0.0
    assert report.as_dict()["groups"] == 2

    with pytest.raises(ValueError, match="conflicting"):
        votes.add("veh-1", "KA01AB1234", "KA01AB1234")
    with pytest.raises(ValueError, match="must not be empty"):
        votes.add(" ", "MH12AB1234", "MH12AB1234")


def test_vote_accumulator_without_multi_read_groups() -> None:
    votes = VoteAccumulator()
    votes.add("veh-1", "MH12AB1234", "MH12AB1234")
    assert votes.report() is None


def test_match_boxes_is_one_to_one() -> None:
    expected = [PRect(0, 0, 100, 100)]
    matches = match_boxes(
        [PRect(0, 0, 100, 100), PRect(0, 0, 100, 100), PRect(500, 500, 600, 600)],
        expected,
    )
    assert matches == ((0, 0),)
    with pytest.raises(ValueError, match="iou_threshold"):
        match_boxes([], [], iou_threshold=0.0)


# --------------------------------------------------------------------- A-15


def test_benchmark_runner_with_fakes_produces_report(tmp_path: Path) -> None:
    images, labels = _crop_labels(tmp_path)
    samples = load_plate_samples(images, labels)
    correct = OcrCase(name="correct", ocr=FakePlateOcr(text="MH12AB1234"))
    wrong = OcrCase(name="wrong", ocr=FakePlateOcr(text="ZZ99ZZ9999", confidence=0.5))
    report = run_benchmark(
        samples,
        ocr_cases=[correct, wrong],
        image_root=images,
        labels_path=labels,
    )

    assert report.samples == 3
    assert report.crops == 3
    assert report.frames == 0
    assert len(report.ocr_runs) == 2

    good_run, bad_run = report.ocr_runs
    assert good_run.ok
    assert good_run.accuracy.samples == 3
    assert good_run.accuracy.exact_matches == 2
    assert good_run.accuracy.exact_match_rate == pytest.approx(2 / 3)
    assert good_run.accuracy.cer > 0.0
    assert good_run.too_small.labelled == 3
    assert good_run.too_small.too_small == 1
    assert good_run.too_small.share == pytest.approx(1 / 3)
    # The two veh-1 reads vote to the expected text.
    assert good_run.post_vote is not None
    assert good_run.post_vote.groups == 1
    assert good_run.post_vote.exact_match_rate == 1.0

    assert bad_run.ok
    assert bad_run.accuracy.exact_matches == 0
    assert bad_run.accuracy.exact_match_rate == 0.0
    assert bad_run.post_vote is not None
    assert bad_run.post_vote.exact_match_rate == 0.0

    payload = report.as_dict()
    assert payload["module"] == "ingrav.capabilities.anpr"
    assert payload["ocr_cases"][0]["accuracy"]["samples"] == 3
    assert json.loads(json.dumps(payload))["samples"] == 3

    json_path = report.write_json(tmp_path / "out" / "report.json")
    markdown_path = report.write_markdown(tmp_path / "out" / "report.md")
    assert json.loads(json_path.read_text(encoding="utf-8"))["crops"] == 3
    markdown = markdown_path.read_text(encoding="utf-8")
    assert markdown.startswith("# Module 02 ANPR benchmark")
    assert "| correct | 3 |" in markdown
    assert "Latency covers only the named stage" in markdown


def test_benchmark_runner_marks_failed_ocr_case(tmp_path: Path) -> None:
    images, labels = _crop_labels(tmp_path)
    samples = load_plate_samples(images, labels)
    report = run_benchmark(
        samples,
        ocr_cases=[OcrCase(name="broken", ocr=FakePlateOcr(fail=True))],
        image_root=images,
        labels_path=labels,
    )
    run = report.ocr_runs[0]
    assert run.error is not None
    assert not run.ok
    assert "failed to load" in report.to_markdown()


def test_benchmark_detector_recall_and_precision(tmp_path: Path) -> None:
    images = tmp_path / "images"
    images.mkdir()
    _write_image(images / "frame.jpg", width=320, height=240)
    labels = _write_csv(
        tmp_path / "labels.csv",
        ["file", "plate_text", "plate_box"],
        # Exactly the box FakePlateDetector draws on a 320x240 region.
        [["frame.jpg", "MH12AB1234", "104,139,216,168"]],
    )
    samples = load_plate_samples(images, labels)
    working = DetectorCase(name="working", detector=FakePlateDetector())
    empty = DetectorCase(name="empty", detector=FakePlateDetector(empty=True))
    report = run_benchmark(
        samples,
        detector_cases=[working, empty],
        image_root=images,
        labels_path=labels,
    )

    assert report.frames == 1
    assert report.crops == 0
    working_run, empty_run = report.detector_runs
    assert working_run.samples == 1
    assert working_run.skipped == 0
    assert working_run.detection.legible == 1
    assert working_run.detection.detected == 1
    assert working_run.detection.recall == 1.0
    assert working_run.detection.predictions == 1
    assert working_run.detection.precision == 1.0
    assert working_run.latency.count == 1

    assert empty_run.detection.detected == 0
    assert empty_run.detection.recall == 0.0
    assert empty_run.detection.predictions == 0
    assert empty_run.detection.precision is None
    assert empty_run.latency.count == 1


def test_benchmark_ocr_excludes_negative_labels(tmp_path: Path) -> None:
    images = tmp_path / "images"
    images.mkdir()
    _write_image(images / "plate.jpg")
    _write_image(images / "empty.jpg")
    labels = _write_csv(
        tmp_path / "labels.csv",
        ["file", "plate_text"],
        [["plate.jpg", "MH12AB1234"], ["empty.jpg", ""]],
    )
    report = run_benchmark(
        load_plate_samples(images, labels),
        ocr_cases=[OcrCase(name="fake", ocr=FakePlateOcr(text="MH12AB1234"))],
        image_root=images,
        labels_path=labels,
    )
    run = report.ocr_runs[0]
    assert run.accuracy.samples == 1
    assert run.accuracy.exact_match_rate == 1.0
    assert run.too_small.labelled == 1


def test_benchmark_detector_counts_negative_prediction_as_false_positive(
    tmp_path: Path,
) -> None:
    images = tmp_path / "images"
    images.mkdir()
    _write_image(images / "frame.jpg", width=320, height=240)
    labels = _write_csv(
        tmp_path / "labels.csv",
        ["file", "plate_text"],
        [["frame.jpg", ""]],
    )
    report = run_benchmark(
        load_plate_samples(images, labels),
        detector_cases=[DetectorCase(name="working", detector=FakePlateDetector())],
        image_root=images,
        labels_path=labels,
    )
    run = report.detector_runs[0]
    assert run.detection.legible == 0
    assert run.detection.predictions == 1
    assert run.detection.true_positives == 0
    assert run.detection.precision == 0.0


def test_benchmark_detector_scores_unlabelled_plate_box(tmp_path: Path) -> None:
    images = tmp_path / "images"
    images.mkdir()
    _write_image(images / "frame.jpg", width=320, height=240)
    labels = _write_csv(
        tmp_path / "labels.csv",
        ["file", "plate_text", "plate_box"],
        [["frame.jpg", "", "104,139,216,168"]],
    )
    report = run_benchmark(
        load_plate_samples(images, labels),
        detector_cases=[DetectorCase(name="working", detector=FakePlateDetector())],
        image_root=images,
        labels_path=labels,
    )
    run = report.detector_runs[0]
    # No text label means no recall claim, but the box is still scored.
    assert run.detection.legible == 0
    assert run.detection.recall is None
    assert run.detection.predictions == 1
    assert run.detection.true_positives == 1
    assert run.detection.precision == 1.0


def test_benchmark_detector_skips_crops(tmp_path: Path) -> None:
    images = tmp_path / "images"
    images.mkdir()
    _write_image(images / "crop.jpg")
    labels = _write_csv(
        tmp_path / "labels.csv", ["file", "plate_text"], [["crop.jpg", "MH12AB1234"]]
    )
    report = run_benchmark(
        load_plate_samples(images, labels),
        detector_cases=[DetectorCase(name="working", detector=FakePlateDetector())],
        image_root=images,
        labels_path=labels,
    )
    run = report.detector_runs[0]
    assert run.samples == 0
    assert run.skipped == 1
    assert run.latency.count == 0


def test_run_benchmark_rejects_empty_inputs() -> None:
    with pytest.raises(ValueError, match="at least one sample"):
        run_benchmark([], ocr_cases=[OcrCase(name="x", ocr=FakePlateOcr())])
    with pytest.raises(ValueError, match="OCR or detector"):
        run_benchmark([object()])  # type: ignore[list-item]


def test_load_plate_samples_validates_files_and_boxes(tmp_path: Path) -> None:
    images = tmp_path / "images"
    images.mkdir()
    missing = _write_csv(
        tmp_path / "missing.csv", ["file", "plate_text"], [["nope.jpg", "MH12AB1234"]]
    )
    with pytest.raises(ValueError, match="cannot decode"):
        load_plate_samples(images, missing)

    _write_image(images / "frame.jpg", width=320, height=240)
    outside = _write_csv(
        tmp_path / "outside.csv",
        ["file", "plate_text", "plate_box"],
        [["frame.jpg", "MH12AB1234", "300,220,400,260"]],
    )
    with pytest.raises(ValueError, match="outside"):
        load_plate_samples(images, outside)


def test_load_plate_samples_rejects_missing_root(tmp_path: Path) -> None:
    labels = _write_csv(tmp_path / "labels.csv", ["file", "plate_text"], [["a.jpg", "MH12AB1234"]])
    with pytest.raises(NotADirectoryError, match="image root"):
        load_plate_samples(tmp_path / "absent", labels)


def test_performance_helpers(monkeypatch) -> None:
    from anpr_core.benchmark import performance

    assert performance.finite_or_zero(float("nan")) == 0.0
    assert performance.finite_or_zero(float("inf")) == 0.0
    assert performance.finite_or_zero(2.5) == 2.5
    assert performance.cpu_cores_mean(None, (1.0, 1.0), 1.0) is None
    assert performance.cpu_cores_mean((1.0, 1.0), (2.0, 2.0), 0.0) is None
    assert performance.cpu_cores_mean((1.0, 1.0), (3.0, 4.0), 2.0) == pytest.approx(2.5)

    empty = LatencyStats.from_samples([])
    assert empty.as_dict()["count"] == 0
    assert empty.fps == 0.0
    assert isinstance(performance.rss_mb(), (float, type(None)))
    assert isinstance(performance.peak_rss_mb(), (float, type(None)))
    assert performance.cpu_seconds() is None or isinstance(performance.cpu_seconds(), tuple)
    summary = performance.hardware_summary()
    assert summary["python"]
    assert "cpu_count_logical" in summary

    monkeypatch.setattr(performance, "psutil", None)
    assert performance.rss_mb() is None
    assert performance.cpu_seconds() is None
    assert performance.hardware_summary()["cpu_count_logical"] is None
    monkeypatch.setattr(performance.sys, "platform", "win32")
    assert performance.peak_rss_mb() is None
