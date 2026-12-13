"""Dataset validation and INGRAV pipeline evaluation on labelled images."""

from __future__ import annotations

import csv
import json
import sys
import types
from pathlib import Path
from typing import ClassVar

import cv2
import numpy as np
import pytest

from ingrav.apps.cli.detection_cli import main as detection_cli_main
from ingrav.contracts.types import PRect
from ingrav.foundation.detection.backends import FakeBackend
from ingrav.foundation.detection.evaluation.dataset import (
    DatasetError,
    load_classes,
    validate_dataset,
)
from ingrav.foundation.detection.evaluation.native import (
    NativeValidationError,
    run_native_validation,
)
from ingrav.foundation.detection.evaluation.vehicle_eval import (
    EvaluationError,
    evaluate_vehicle_dataset,
)
from ingrav.foundation.detection.types import Detection

DATASET_YAML = """path: .
train: images/train
val: images/val
test: images/test
names:
  0: car
  1: bus
  2: truck
  3: motorcycle
"""


def _dataset(tmp_path: Path) -> Path:
    root = tmp_path / "dataset"
    for split in ("train", "val", "test"):
        (root / "images" / split).mkdir(parents=True)
        (root / "labels" / split).mkdir(parents=True)
    (root / "dataset.yaml").write_text(DATASET_YAML, encoding="utf-8")
    return root


def _write_image(path: Path, value: int = 30, width: int = 100, height: int = 100) -> None:
    image = np.full((height, width, 3), value, dtype=np.uint8)
    if value % 3 == 0:
        image[20:60, 20:60] = 200
    elif value % 3 == 1:
        cv2.circle(image, (70, 30), 20, (210, 40, 40), -1)
    else:
        cv2.line(image, (5, 80), (90, 10), (40, 220, 40), 5)
        cv2.rectangle(image, (60, 60), (95, 95), (230, 230, 40), -1)
    assert cv2.imwrite(str(path), image)


def _label(path: Path, *rows: str) -> None:
    path.write_text("\n".join(rows) + ("\n" if rows else ""), encoding="utf-8")


def test_dataset_classes_and_empty_skeleton(tmp_path: Path) -> None:
    root = _dataset(tmp_path)
    assert load_classes(root / "dataset.yaml") == ("car", "bus", "truck", "motorcycle")
    report = validate_dataset(root)
    assert report.status == "empty"
    assert report.ok
    assert report.as_dict()["accuracy"] == "NOT EVALUATED"


def test_valid_dataset_counts_and_background_frames(tmp_path: Path) -> None:
    root = _dataset(tmp_path)
    _write_image(root / "images/train/session_a__0001.jpg")
    _label(root / "labels/train/session_a__0001.txt", "2 0.5 0.5 0.4 0.4")
    _write_image(root / "images/val/session_b__0001.jpg", value=40)
    _label(root / "labels/val/session_b__0001.txt", "0 0.4 0.4 0.2 0.2")
    _write_image(root / "images/test/session_c__0001.jpg", value=50)

    report = validate_dataset(root)
    assert report.ok
    assert report.images == 3
    assert report.labelled_images == 2
    assert report.empty_images == 1
    assert report.labels == 2
    assert report.class_counts == {"truck": 1, "car": 1}
    assert report.splits == {"train": 1, "val": 1, "test": 1}
    assert not report.split_leakage


def test_invalid_labels_orphans_and_bounds_are_reported(tmp_path: Path) -> None:
    root = _dataset(tmp_path)
    _write_image(root / "images/train/a__1.jpg")
    _label(
        root / "labels/train/a__1.txt",
        "9 0.5 0.5 0.2 0.2",
        "0 0.5 0.5 2.0 0.2",
        "0 0.9 0.5 0.9 0.2",
        "not a label",
        "x 0.5 0.5 0.1 0.1",
        "1 0.5 0.5 0 0.2",
    )
    _label(root / "labels/train/orphan.txt", "0 0.5 0.5 0.1 0.1")
    report = validate_dataset(root)
    assert not report.ok
    assert any("class id 9" in error for error in report.errors)
    assert any("normalised to [0, 1]" in error for error in report.errors)
    assert any("exceeds image width" in error for error in report.errors)
    assert any("non-numeric" in error for error in report.errors)
    assert any("positive" in error for error in report.errors)
    assert any("label without image" in error for error in report.errors)


def test_exact_duplicate_and_group_leakage_across_splits(tmp_path: Path) -> None:
    root = _dataset(tmp_path)
    image = root / "images/train/cam1__0001.jpg"
    _write_image(image)
    _label(root / "labels/train/cam1__0001.txt", "2 0.5 0.5 0.4 0.4")
    duplicate = root / "images/val/cam1__0002.jpg"
    duplicate.write_bytes(image.read_bytes())
    _label(root / "labels/val/cam1__0002.txt", "2 0.5 0.5 0.4 0.4")

    report = validate_dataset(root)
    assert any(pair["kind"] == "exact" for pair in report.duplicate_pairs)
    assert any("exact duplicate across splits" in item for item in report.split_leakage)
    assert any("group 'cam1'" in item for item in report.split_leakage)


def test_dataset_yaml_must_be_valid(tmp_path: Path) -> None:
    with pytest.raises(DatasetError):
        load_classes(tmp_path / "missing.yaml")
    bad = tmp_path / "bad.yaml"
    bad.write_text("names: [car, car]\n", encoding="utf-8")
    with pytest.raises(DatasetError, match="unique"):
        load_classes(bad)


def _evaluation_dataset(tmp_path: Path) -> Path:
    root = _dataset(tmp_path)
    _write_image(root / "images/val/cam1__0001.jpg")
    _label(root / "labels/val/cam1__0001.txt", "2 0.3 0.3 0.4 0.4")
    _write_image(root / "images/val/cam1__0002.jpg", value=40)
    _label(root / "labels/val/cam1__0002.txt", "1 0.3 0.3 0.4 0.4")
    (root / "dataset_manifest.json").write_text(
        json.dumps({"image_scenarios": {"cam1__0001.jpg": "truck front"}}),
        encoding="utf-8",
    )
    return root


def test_evaluate_reports_per_class_and_truck_bus_confusion(tmp_path: Path) -> None:
    root = _evaluation_dataset(tmp_path)
    backend = FakeBackend(
        detections=[Detection(box=PRect(10, 10, 50, 50), conf=0.9, class_name="truck")]
    )
    report = evaluate_vehicle_dataset(backend, root, split="val")
    payload = report.as_dict()
    assert payload["metrics"]["true_positives"] == 1
    assert payload["metrics"]["false_positives"] == 1
    assert payload["metrics"]["false_negatives"] == 1
    assert payload["per_class"]["truck"]["precision"] == pytest.approx(0.5)
    assert payload["per_class"]["bus"]["recall"] == 0.0
    assert payload["truck_bus_confusion"] == {
        "bus": {"truck": 1},
        "truck": {"truck": 1},
    }
    assert payload["wrong_class"][0]["actual"] == "bus"
    assert payload["wrong_class"][0]["predicted"] == "truck"
    assert payload["scenarios"]["truck front"]["metrics"]["true_positives"] == 1
    assert payload["scenarios"]["unspecified"]["metrics"]["false_negatives"] == 1

    run = tmp_path / "run"
    report.write_json(run / "report.json")
    report.write_markdown(run / "report.md")
    report.write_predictions_csv(run / "predictions.csv")
    report.write_config_snapshot(run / "config_snapshot.yaml")
    assert json.loads((run / "report.json").read_text(encoding="utf-8"))["accuracy"] == "EVALUATED"
    assert "Truck versus bus confusion" in (run / "report.md").read_text(encoding="utf-8")
    with (run / "predictions.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["class_name"] for row in rows] == ["truck", "truck"]
    assert (run / "config_snapshot.yaml").is_file()


def test_evaluate_refuses_missing_ground_truth(tmp_path: Path) -> None:
    root = _dataset(tmp_path)
    _write_image(root / "images/val/cam1__0001.jpg")
    backend = FakeBackend(detections=[])
    with pytest.raises(EvaluationError, match="NOT EVALUATED"):
        evaluate_vehicle_dataset(backend, root, split="val")


class _FakeBox:
    maps: ClassVar[list[float]] = [0.51, 0.72]
    ap_class_index: ClassVar[list[int]] = [2, 1]


class _FakeResults:
    results_dict: ClassVar[dict[str, float]] = {"metrics/mAP50-95(B)": 0.61}
    box: ClassVar[_FakeBox] = _FakeBox()
    save_dir = Path("/tmp/fake-native-run")


class _FakeYolo:
    names: ClassVar[dict[int, str] | list[str]] = {
        0: "car",
        1: "bus",
        2: "truck",
        3: "motorcycle",
    }
    call: ClassVar[dict[str, object]] = {}

    def __init__(self, weights: str) -> None:
        self.weights = weights

    def val(self, **kwargs: object) -> _FakeResults:
        type(self).call = kwargs
        return _FakeResults()


def _fake_ultralytics(monkeypatch: pytest.MonkeyPatch) -> None:
    module = types.ModuleType("ultralytics")
    module.__version__ = "9.9.9-test"
    module.YOLO = _FakeYolo  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ultralytics", module)


def test_native_validation_packages_metrics_and_classes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake_ultralytics(monkeypatch)
    root = _dataset(tmp_path)
    weights = tmp_path / "model.pt"
    weights.write_bytes(b"not-a-real-checkpoint")
    result = run_native_validation(
        weights,
        root / "dataset.yaml",
        split="val",
        imgsz=320,
        project=tmp_path / "runs",
        name="trial",
        plots=False,
    )
    payload = result.as_dict()
    assert payload["package_version"] == "9.9.9-test"
    assert (
        payload["weights_sha256"] == __import__("hashlib").sha256(weights.read_bytes()).hexdigest()
    )
    assert payload["metrics"]["per_class"]["truck"]["mAP50_95"] == pytest.approx(0.51)
    assert payload["metrics"]["per_class"]["bus"]["mAP50_95"] == pytest.approx(0.72)
    assert _FakeYolo.call["imgsz"] == 320
    assert _FakeYolo.call["plots"] is False
    output = result.write_json(tmp_path / "native.json")
    assert json.loads(output.read_text(encoding="utf-8"))["names"] == {
        "0": "car",
        "1": "bus",
        "2": "truck",
        "3": "motorcycle",
    }


def test_native_validation_rejects_class_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake_ultralytics(monkeypatch)
    root = _dataset(tmp_path)
    weights = tmp_path / "model.pt"
    weights.write_bytes(b"x")

    class WrongNames(_FakeYolo):
        names: ClassVar[dict[int, str]] = {0: "car", 1: "bus", 2: "lorry", 3: "motorcycle"}

    module = sys.modules["ultralytics"]
    module.YOLO = WrongNames  # type: ignore[attr-defined]
    with pytest.raises(NativeValidationError, match="do not match"):
        run_native_validation(weights, root / "dataset.yaml", project=tmp_path / "runs")
    with pytest.raises(NativeValidationError, match="checkpoint not found"):
        run_native_validation(tmp_path / "missing.pt", root / "dataset.yaml")


def test_dataset_check_cli_accepts_empty_skeleton(tmp_path: Path, capsys) -> None:
    root = _dataset(tmp_path)
    assert detection_cli_main(["dataset-check", "--dataset", str(root)]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "empty"
    assert payload["accuracy"] == "NOT EVALUATED"


def test_evaluate_cli_writes_report_for_labelled_split(tmp_path: Path) -> None:
    root = _evaluation_dataset(tmp_path)
    run = tmp_path / "run"
    code = detection_cli_main(
        [
            "evaluate",
            "--dataset",
            str(root),
            "--split",
            "val",
            "--backend",
            "fake",
            "--out",
            str(run),
        ]
    )
    assert code == 0
    payload = json.loads((run / "report.json").read_text(encoding="utf-8"))
    assert payload["accuracy"] == "EVALUATED"
    assert payload["ground_truths"] == 2
    assert payload["metrics"]["false_negatives"] == 2
    assert (run / "report.md").is_file()
    assert (run / "predictions.csv").is_file()
    assert (run / "config_snapshot.yaml").is_file()
