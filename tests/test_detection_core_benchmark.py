"""Accuracy metrics, benchmark runner and annotation loading."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from detection_core.benchmark import (
    AccuracyAccumulator,
    BenchmarkSample,
    GroundTruth,
    LatencyStats,
    load_annotations,
    load_image_samples,
    match_frame,
    run_benchmark,
)
from detection_core.benchmark.accuracy import parse_ground_truth
from detection_core.detection import FakeBackend
from detection_core.types import Detection, FrameImage, ROIConfig
from industrial_vision.core.types import PRect

ROI = ROIConfig(x=0.25, y=0.25, w=0.5, h=0.5)


def _frame(width: int = 200, height: int = 200) -> FrameImage:
    return np.full((height, width, 3), 45, dtype=np.uint8)


def _sample(*, with_truth: bool = True) -> BenchmarkSample:
    truths: tuple[GroundTruth, ...] = ()
    if with_truth:
        truths = (GroundTruth("truck", PRect(60, 60, 140, 140)),)
    return BenchmarkSample(
        scenario="truck fully visible", label="truck.png", image=_frame(), ground_truths=truths
    )


def test_match_frame_perfect_match() -> None:
    match = match_frame(
        [Detection(PRect(10, 10, 110, 110), 0.9, "truck")],
        [GroundTruth("truck", PRect(10, 10, 110, 110))],
    )
    assert match.true_positives == 1
    assert match.false_positives == 0
    assert match.false_negatives == 0
    assert match.iou_sum == pytest.approx(1.0)


def test_match_frame_class_mismatch_is_fp_and_fn() -> None:
    match = match_frame(
        [Detection(PRect(10, 10, 110, 110), 0.9, "bus")],
        [GroundTruth("truck", PRect(10, 10, 110, 110))],
    )
    assert match.true_positives == 0
    assert match.false_positives == 1
    assert match.false_negatives == 1


def test_match_frame_low_iou_is_not_a_match() -> None:
    match = match_frame(
        [Detection(PRect(0, 0, 20, 20), 0.9, "truck")],
        [GroundTruth("truck", PRect(0, 0, 100, 100))],
    )
    assert match.true_positives == 0
    assert match.false_positives == 1
    assert match.false_negatives == 1


def test_match_frame_uses_each_truth_once() -> None:
    match = match_frame(
        [
            Detection(PRect(0, 0, 50, 50), 0.9, "truck"),
            Detection(PRect(0, 0, 50, 50), 0.8, "truck"),
        ],
        [GroundTruth("truck", PRect(0, 0, 50, 50))],
    )
    assert match.true_positives == 1
    assert match.false_positives == 1
    assert match.false_negatives == 0


def test_match_frame_rejects_bad_threshold() -> None:
    with pytest.raises(ValueError):
        match_frame([], [], iou_threshold=0.0)


def test_accuracy_accumulator_aggregates() -> None:
    accumulator = AccuracyAccumulator(iou_threshold=0.5)
    accumulator.add(
        [Detection(PRect(0, 0, 100, 100), 0.9, "truck")],
        [GroundTruth("truck", PRect(0, 0, 100, 100))],
    )
    accumulator.add([], [GroundTruth("truck", PRect(0, 0, 100, 100))])
    report = accumulator.report()
    assert report.frames == 2
    assert report.true_positives == 1
    assert report.false_negatives == 1
    assert report.precision == 1.0
    assert report.recall == 0.5
    assert report.f1 == pytest.approx(2 / 3)
    assert report.mean_iou == pytest.approx(1.0)


def test_parse_ground_truth_valid_and_invalid() -> None:
    truths = parse_ground_truth([{"class": "truck", "box": [1, 2, 30, 40]}])
    assert truths == [GroundTruth("truck", PRect(1, 2, 30, 40))]
    with pytest.raises(ValueError):
        parse_ground_truth([{"class": "", "box": [1, 2, 3, 4]}])
    with pytest.raises(ValueError):
        parse_ground_truth([{"class": "truck", "box": [1, 2, 3]}])


def test_latency_stats() -> None:
    stats = LatencyStats.from_samples([10.0, 20.0, 30.0, 40.0])
    assert stats.count == 4
    assert stats.mean_ms == 25.0
    assert stats.p50_ms == 25.0
    assert stats.p95_ms == pytest.approx(38.5)
    assert stats.fps == pytest.approx(40.0)
    empty = LatencyStats.from_samples([])
    assert empty.count == 0
    assert empty.fps == 0.0


def test_runner_compares_backends_on_identical_frames() -> None:
    seen: dict[str, list[int]] = {"perfect": [], "miss": []}

    def script(name: str):
        def inner(image: FrameImage, _call: int) -> list[Detection]:
            seen[name].append(int(image.sum()))
            return [Detection(PRect(10, 10, 90, 90), 0.9, "truck")] if name == "perfect" else []

        return inner

    perfect = FakeBackend(name="perfect", script=script("perfect"))
    miss = FakeBackend(name="miss", script=script("miss"))
    report = run_benchmark([_sample()], [perfect, miss], roi=ROI, warmup=0)
    assert report.samples == 1
    assert seen["perfect"] == seen["miss"]
    assert report.backends[0].accuracy is not None
    assert report.backends[0].accuracy.precision == 1.0
    assert report.backends[0].accuracy.recall == 1.0
    assert report.backends[1].accuracy is not None
    assert report.backends[1].accuracy.recall == 0.0
    assert report.backends[0].latency.count == 1


def test_runner_warmup_counts_and_first_inference() -> None:
    calls: list[int] = []

    def script(_image: FrameImage, call: int) -> list[Detection]:
        calls.append(call)
        return []

    report = run_benchmark(
        [_sample(with_truth=False)],
        [FakeBackend(name="counted", script=script)],
        roi=ROI,
        warmup=2,
    )
    backend = report.backends[0]
    assert calls == [1, 2, 3]
    assert backend.first_inference_ms is not None


def test_runner_is_fail_soft_for_a_broken_backend() -> None:
    report = run_benchmark(
        [_sample()],
        [FakeBackend(name="broken", fail_on_load=True), FakeBackend(name="working")],
        roi=ROI,
        warmup=0,
    )
    assert report.backends[0].error is not None
    assert report.backends[0].accuracy is None
    assert report.backends[1].error is None
    assert report.backends[1].latency.count == 1


def test_runner_records_per_frame_failure() -> None:
    report = run_benchmark(
        [_sample()],
        [FakeBackend(name="broken", fail_on_detect=True)],
        roi=ROI,
        warmup=0,
    )
    run = report.backends[0]
    assert run.error is None
    assert run.errors
    assert run.latency.count == 0


def test_report_serialises_to_json_and_markdown(tmp_path: Path) -> None:
    report = run_benchmark([_sample()], [FakeBackend(name="fake")], roi=ROI, warmup=0)
    payload = report.as_dict()
    assert json.loads(json.dumps(payload))["samples"] == 1
    json_path = report.write_json(tmp_path / "report.json")
    markdown_path = report.write_markdown(tmp_path / "report.md")
    assert json.loads(json_path.read_text(encoding="utf-8"))["backends"][0]["backend"] == "fake"
    markdown = markdown_path.read_text(encoding="utf-8")
    assert "# Module 01 detection benchmark" in markdown
    assert "Per-scenario accuracy" in markdown
    assert "truck fully visible" in markdown


def test_runner_writes_annotated_frames(tmp_path: Path) -> None:
    report = run_benchmark(
        [_sample()],
        [FakeBackend(name="fake", detections=[Detection(PRect(10, 10, 90, 90), 0.9, "truck")])],
        roi=ROI,
        warmup=0,
        annotate_dir=tmp_path / "annotations",
    )
    files = list((tmp_path / "annotations").glob("*.jpg"))
    assert len(files) == 1
    assert report.backends[0].latency.count == 1
    image = cv2.imread(str(files[0]))
    assert image is not None
    assert image.shape == (200, 200, 3)


def test_sample_validates_image_and_labels() -> None:
    with pytest.raises(ValueError):
        BenchmarkSample(scenario="", label="x", image=_frame())
    with pytest.raises(ValueError):
        BenchmarkSample(scenario="x", label="", image=_frame())
    with pytest.raises(ValueError):
        BenchmarkSample(scenario="x", label="x", image=np.zeros((10, 10), dtype=np.uint8))


def test_load_image_samples_and_annotations(tmp_path: Path) -> None:
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    for name in ("truck.jpg", "empty.png"):
        cv2.imwrite(str(image_dir / name), _frame())
    annotations = {
        "images": {
            "truck.jpg": {
                "scenario": "truck fully visible",
                "roi": {"x": 0.1, "y": 0.1, "w": 0.8, "h": 0.8},
                "objects": [{"class": "truck", "box": [60, 60, 140, 140]}],
            },
            "empty": [],
        }
    }
    annotation_path = tmp_path / "annotations.json"
    annotation_path.write_text(json.dumps(annotations), encoding="utf-8")
    samples = load_image_samples(image_dir, annotations_path=annotation_path)
    by_label = {sample.label: sample for sample in samples}
    assert by_label["truck.jpg"].scenario == "truck fully visible"
    assert by_label["truck.jpg"].roi == ROIConfig(x=0.1, y=0.1, w=0.8, h=0.8)
    assert by_label["truck.jpg"].ground_truths[0].class_name == "truck"
    assert by_label["empty.png"].scenario == "empty"
    assert by_label["empty.png"].ground_truths == ()


def test_load_image_samples_requires_images(tmp_path: Path) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError):
        load_image_samples(empty)


def test_load_annotations_rejects_bad_shape(tmp_path: Path) -> None:
    target = tmp_path / "bad.json"
    target.write_text(json.dumps({"images": {"x.jpg": "nope"}}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_annotations(target)


def test_load_annotations_missing_file() -> None:
    with pytest.raises(FileNotFoundError):
        load_annotations("/no/such/annotations.json")
