"""INGRAV pipeline evaluation on a YOLO-format vehicle dataset.

This evaluator runs the same crop → infer → map pipeline as the live app on
owner-labelled still images.  It reports per-class precision/recall/F1, mean
IoU, false positives/negatives, wrong-class matches and an explicit
truck-versus-bus confusion matrix.  It never invents labels and refuses to
report accuracy when the chosen split has no ground truth.
"""

from __future__ import annotations

import csv
import json
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, cast

import cv2
import yaml

from ingrav.contracts.geometry import iou
from ingrav.contracts.types import PRect
from ingrav.foundation.detection.backends.base import DetectionBackend
from ingrav.foundation.detection.engine import DetectionPipeline, PipelineConfig
from ingrav.foundation.detection.evaluation.benchmark import LatencyStats
from ingrav.foundation.detection.evaluation.dataset import IMAGE_SUFFIXES, load_classes
from ingrav.foundation.detection.types import Detection, FrameImage, ROIConfig

TRUCK_BUS = ("truck", "bus")


class EvaluationError(RuntimeError):
    """The labelled dataset cannot be evaluated as requested."""


@dataclass(slots=True)
class ClassStats:
    """Per-class confusion counts for one aggregate."""

    ground_truths: int = 0
    predictions: int = 0
    true_positives: int = 0
    false_positives: int = 0
    false_negatives: int = 0
    iou_sum: float = 0.0

    @property
    def precision(self) -> float:
        denominator = self.true_positives + self.false_positives
        return self.true_positives / denominator if denominator else 0.0

    @property
    def recall(self) -> float:
        denominator = self.true_positives + self.false_negatives
        return self.true_positives / denominator if denominator else 0.0

    @property
    def f1(self) -> float:
        p = self.precision
        r = self.recall
        return 2 * p * r / (p + r) if p + r else 0.0

    @property
    def mean_iou(self) -> float:
        return self.iou_sum / self.true_positives if self.true_positives else 0.0

    def as_dict(self) -> dict[str, object]:
        return {
            "ground_truths": self.ground_truths,
            "predictions": self.predictions,
            "true_positives": self.true_positives,
            "false_positives": self.false_positives,
            "false_negatives": self.false_negatives,
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1": round(self.f1, 4),
            "mean_iou": round(self.mean_iou, 4),
        }


@dataclass(slots=True)
class _ImageResult:
    name: str
    scenario: str
    latency_ms: float
    ground_truths: list[tuple[str, PRect]]
    predictions: list[Detection]
    matches: list[tuple[int, int, float]] = field(default_factory=list)
    wrong_class: list[dict[str, object]] = field(default_factory=list)
    false_positives: list[dict[str, object]] = field(default_factory=list)
    false_negatives: list[dict[str, object]] = field(default_factory=list)
    confusion: dict[str, Counter[str]] = field(default_factory=lambda: defaultdict(Counter))


def _box(box: PRect) -> list[int]:
    return [box.x0, box.y0, box.x1, box.y1]


def _read_labels(
    path: Path, classes: tuple[str, ...], width: int, height: int
) -> list[tuple[str, PRect]]:
    objects: list[tuple[str, PRect]] = []
    if not path.is_file():
        return objects
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 5:
            raise EvaluationError(f"{path}:{line_number}: expected 5 fields")
        try:
            class_id = int(parts[0])
            x_center, y_center, box_width, box_height = (float(value) for value in parts[1:])
        except ValueError as exc:
            raise EvaluationError(f"{path}:{line_number}: non-numeric label") from exc
        if not 0 <= class_id < len(classes):
            raise EvaluationError(f"{path}:{line_number}: invalid class id {class_id}")
        if box_width <= 0 or box_height <= 0:
            raise EvaluationError(f"{path}:{line_number}: box width/height must be positive")
        x0 = (x_center - box_width / 2) * width
        y0 = (y_center - box_height / 2) * height
        x1 = (x_center + box_width / 2) * width
        y1 = (y_center + box_height / 2) * height
        objects.append((classes[class_id], PRect(round(x0), round(y0), round(x1), round(y1))))
    return objects


def _match(
    predictions: list[Detection],
    truths: list[tuple[str, PRect]],
    threshold: float,
) -> tuple[list[tuple[int, int, float]], list[dict[str, object]], set[int]]:
    ordered = sorted(enumerate(predictions), key=lambda item: item[1].conf, reverse=True)
    used_truth: set[int] = set()
    used_prediction: set[int] = set()
    matches: list[tuple[int, int, float]] = []
    for prediction_index, prediction in ordered:
        best_index: int | None = None
        best_overlap = 0.0
        for truth_index, (class_name, box) in enumerate(truths):
            if truth_index in used_truth:
                continue
            if class_name.strip().lower() != prediction.class_name.strip().lower():
                continue
            overlap = float(iou(prediction.box, box))
            if overlap > best_overlap:
                best_overlap = overlap
                best_index = truth_index
        if best_index is not None and best_overlap >= threshold:
            used_truth.add(best_index)
            used_prediction.add(prediction_index)
            matches.append((prediction_index, best_index, best_overlap))

    wrong_class: list[dict[str, object]] = []
    for truth_index, (class_name, box) in enumerate(truths):
        if truth_index in used_truth:
            continue
        best_prediction: tuple[int, Detection, float] | None = None
        for prediction_index, prediction in enumerate(predictions):
            if prediction_index in used_prediction:
                continue
            overlap = float(iou(prediction.box, box))
            if best_prediction is None or overlap > best_prediction[2]:
                best_prediction = (prediction_index, prediction, overlap)
        if (
            best_prediction is not None
            and best_prediction[2] >= threshold
            and best_prediction[1].class_name.strip().lower() != class_name.strip().lower()
        ):
            used_prediction.add(best_prediction[0])
            wrong_class.append(
                {
                    "actual": class_name,
                    "predicted": best_prediction[1].class_name,
                    "confidence": round(float(best_prediction[1].conf), 4),
                    "iou": round(best_prediction[2], 4),
                    "box": _box(best_prediction[1].box),
                }
            )
    return matches, wrong_class, used_prediction


def _wrong_class_key(entry: dict[str, object]) -> tuple[str, tuple[int, int, int, int]]:
    box = cast(list[int], entry["box"])
    return str(entry["actual"]), (box[0], box[1], box[2], box[3])


def _evaluate_image(
    path: Path,
    label_path: Path,
    scenario: str,
    pipeline: DetectionPipeline,
    classes: tuple[str, ...],
    iou_threshold: float,
) -> _ImageResult:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise EvaluationError(f"cannot decode image: {path}")
    image = cast(FrameImage, image)
    height, width = image.shape[:2]
    truths = _read_labels(label_path, classes, width, height)
    result = pipeline.detect_frame(image)
    predictions = list(result.detections)
    matches, wrong_class, used_prediction = _match(predictions, truths, iou_threshold)
    used_truth = {truth_index for _, truth_index, _ in matches}

    image_result = _ImageResult(
        name=path.name,
        scenario=scenario,
        latency_ms=result.latency_ms,
        ground_truths=truths,
        predictions=predictions,
        matches=matches,
        wrong_class=wrong_class,
    )
    for prediction_index, truth_index, _ in matches:
        image_result.confusion[truths[truth_index][0]][
            predictions[prediction_index].class_name
        ] += 1
    wrong_keys = {_wrong_class_key(entry) for entry in wrong_class}
    for truth_index, (class_name, box) in enumerate(truths):
        if truth_index in used_truth:
            continue
        image_result.false_negatives.append(
            {"image": path.name, "class": class_name, "box": _box(box)}
        )
        if (class_name, tuple(_box(box))) in wrong_keys:
            continue
        image_result.confusion[class_name]["background"] += 1
    for entry in wrong_class:
        image_result.confusion[str(entry["actual"])][str(entry["predicted"])] += 1
    for prediction_index, prediction in enumerate(predictions):
        if prediction_index in used_prediction:
            continue
        image_result.confusion["background"][prediction.class_name] += 1
        image_result.false_positives.append(
            {
                "image": path.name,
                "class": prediction.class_name,
                "confidence": round(float(prediction.conf), 4),
                "box": _box(prediction.box),
            }
        )
    return image_result


@dataclass(frozen=True, slots=True)
class VehicleEvaluationReport:
    """Complete INGRAV evaluation for one split."""

    created_at: str
    dataset: str
    split: str
    roi: dict[str, float]
    iou_threshold: float
    classes: tuple[str, ...]
    backend: dict[str, Any]
    images: int
    labelled_images: int
    empty_images: int
    ground_truths: int
    predictions: int
    latency: LatencyStats
    aggregate: dict[str, ClassStats]
    confusion: dict[str, dict[str, int]]
    images_evaluated: tuple[_ImageResult, ...]
    scenarios: dict[str, dict[str, ClassStats]]
    scenario_confusion: dict[str, dict[str, dict[str, int]]]

    @property
    def overall(self) -> ClassStats:
        total = ClassStats()
        for stats in self.aggregate.values():
            total.ground_truths += stats.ground_truths
            total.predictions += stats.predictions
            total.true_positives += stats.true_positives
            total.false_positives += stats.false_positives
            total.false_negatives += stats.false_negatives
            total.iou_sum += stats.iou_sum
        return total

    def as_dict(self) -> dict[str, Any]:
        false_positives = [
            item for image in self.images_evaluated for item in image.false_positives
        ]
        false_negatives = [
            item for image in self.images_evaluated for item in image.false_negatives
        ]
        wrong_class = [item for image in self.images_evaluated for item in image.wrong_class]
        return {
            "module": "ingrav.foundation.detection",
            "created_at": self.created_at,
            "accuracy": "EVALUATED",
            "dataset": self.dataset,
            "split": self.split,
            "classes": list(self.classes),
            "roi": self.roi,
            "iou_threshold": self.iou_threshold,
            "backend": self.backend,
            "images": self.images,
            "labelled_images": self.labelled_images,
            "empty_images": self.empty_images,
            "ground_truths": self.ground_truths,
            "predictions": self.predictions,
            "latency": {**self.latency.as_dict(), "samples": self.images},
            "metrics": self.overall.as_dict(),
            "per_class": {name: stats.as_dict() for name, stats in sorted(self.aggregate.items())},
            "confusion": {
                actual: dict(sorted(predicted.items()))
                for actual, predicted in sorted(self.confusion.items())
            },
            "truck_bus_confusion": self._truck_bus(self.confusion),
            "false_positives": false_positives,
            "false_negatives": false_negatives,
            "wrong_class": wrong_class,
            "missed_object_images": [
                image.name for image in self.images_evaluated if image.false_negatives
            ],
            "scenarios": {
                name: {
                    "metrics": _sum_stats(stats).as_dict(),
                    "per_class": {
                        class_name: item.as_dict() for class_name, item in sorted(stats.items())
                    },
                    "truck_bus_confusion": self._truck_bus(confusion),
                }
                for name, (stats, confusion) in sorted(self.scenarios_with_confusion().items())
            },
        }

    def scenarios_with_confusion(
        self,
    ) -> dict[str, tuple[dict[str, ClassStats], dict[str, dict[str, int]]]]:
        return {
            name: (self.scenarios[name], self.scenario_confusion[name]) for name in self.scenarios
        }

    @staticmethod
    def _truck_bus(confusion: dict[str, dict[str, int]]) -> dict[str, dict[str, int]]:
        names = set(TRUCK_BUS) | {"background"}
        result: dict[str, dict[str, int]] = {}
        for actual, predicted in confusion.items():
            if actual not in names:
                continue
            selected = {name: count for name, count in predicted.items() if name in names and count}
            if selected:
                result[actual] = selected
        return result

    def write_json(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.as_dict(), indent=2) + "\n", encoding="utf-8")
        return target

    def write_markdown(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.to_markdown(), encoding="utf-8")
        return target

    def write_predictions_csv(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                [
                    "image",
                    "scenario",
                    "class_name",
                    "confidence",
                    "x1",
                    "y1",
                    "x2",
                    "y2",
                    "matched",
                ]
            )
            for image in self.images_evaluated:
                matched = {index for index, _, _ in image.matches}
                for index, detection in enumerate(image.predictions):
                    writer.writerow(
                        [
                            image.name,
                            image.scenario,
                            detection.class_name,
                            f"{detection.conf:.6f}",
                            detection.box.x0,
                            detection.box.y0,
                            detection.box.x1,
                            detection.box.y1,
                            "yes" if index in matched else "no",
                        ]
                    )
        return target

    def write_config_snapshot(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "created_at": self.created_at,
            "dataset": self.dataset,
            "split": self.split,
            "roi": self.roi,
            "iou_threshold": self.iou_threshold,
            "classes": list(self.classes),
            "backend": self.backend,
            "ultralytics": _package_version("ultralytics"),
        }
        target.write_text(yaml.safe_dump(payload, sort_keys=True), encoding="utf-8")
        return target

    def to_markdown(self) -> str:
        overall = self.overall
        lines = [
            "# INGRAV vehicle detection evaluation",
            "",
            f"Generated: {self.created_at}",
            "",
            f"- Dataset: `{self.dataset}`",
            f"- Split: `{self.split}`",
            f"- Backend: `{self.backend.get('name')}` weights `{self.backend.get('model')}`",
            f"- ROI: `{self.roi}`",
            f"- IoU threshold: {self.iou_threshold:.2f}",
            f"- Images: {self.images} ({self.labelled_images} labelled, "
            f"{self.empty_images} background)",
            f"- Ground truth: {self.ground_truths} objects; predictions: {self.predictions}",
            "",
            "## Overall",
            "",
            "| Metric | Value |",
            "|---|---:|",
            f"| Precision | {overall.precision:.3f} |",
            f"| Recall | {overall.recall:.3f} |",
            f"| F1 | {overall.f1:.3f} |",
            f"| Mean IoU (TP) | {overall.mean_iou:.3f} |",
            "",
            "## Per class",
            "",
            "| Class | GT | Pred | TP | FP | FN | Precision | Recall | F1 | mIoU |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for name, stats in sorted(self.aggregate.items()):
            lines.append(
                f"| {name} | {stats.ground_truths} | {stats.predictions} | "
                f"{stats.true_positives} | {stats.false_positives} | "
                f"{stats.false_negatives} | {stats.precision:.3f} | "
                f"{stats.recall:.3f} | {stats.f1:.3f} | {stats.mean_iou:.3f} |"
            )
        lines.extend(
            [
                "",
                "## Truck versus bus confusion",
                "",
                "Rows are ground truth; columns are predictions.",
                "",
                "| Actual | Predicted | Count |",
                "|---|---|---:|",
            ]
        )
        truck_bus = self._truck_bus(self.confusion)
        if not truck_bus:
            lines.append("| — | — | 0 |")
        for actual, predicted in truck_bus.items():
            for name, count in predicted.items():
                lines.append(f"| {actual} | {name} | {count} |")
        lines.extend(
            [
                "",
                "## Scenarios",
                "",
                "| Scenario | GT | TP | FP | FN | Precision | Recall | F1 |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        if not self.scenarios:
            lines.append("| unspecified | 0 | 0 | 0 | 0 | — | — | — |")
        for scenario_name, scenario_stats in sorted(self.scenarios.items()):
            total = _sum_stats(scenario_stats)
            lines.append(
                f"| {scenario_name} | {total.ground_truths} | {total.true_positives} | "
                f"{total.false_positives} | {total.false_negatives} | "
                f"{total.precision:.3f} | {total.recall:.3f} | {total.f1:.3f} |"
            )
        false_positives = sum(len(image.false_positives) for image in self.images_evaluated)
        false_negatives = sum(len(image.false_negatives) for image in self.images_evaluated)
        wrong_class = sum(len(image.wrong_class) for image in self.images_evaluated)
        lines.extend(
            [
                "",
                "## Errors",
                "",
                f"- False positives: {false_positives}",
                f"- False negatives: {false_negatives}",
                f"- Wrong-class matches: {wrong_class}",
                f"- Missed-object images: "
                f"{sum(1 for image in self.images_evaluated if image.false_negatives)}",
                "",
                "Use the JSON report for per-object false positive/negative and "
                "wrong-class details. Accuracy is reported only for this labelled split.",
                "",
            ]
        )
        return "\n".join(lines)


def _sum_stats(stats: dict[str, ClassStats]) -> ClassStats:
    total = ClassStats()
    for item in stats.values():
        total.ground_truths += item.ground_truths
        total.predictions += item.predictions
        total.true_positives += item.true_positives
        total.false_positives += item.false_positives
        total.false_negatives += item.false_negatives
        total.iou_sum += item.iou_sum
    return total


def _package_version(name: str) -> str | None:
    try:
        module = __import__(name)
    except ImportError:
        return None
    return str(getattr(module, "__version__", "unknown"))


def _load_scenarios(dataset_root: Path) -> dict[str, str]:
    manifest = dataset_root / "dataset_manifest.json"
    if not manifest.is_file():
        return {}
    try:
        data = json.loads(manifest.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise EvaluationError(f"invalid dataset manifest {manifest}: {exc}") from exc
    raw = data.get("image_scenarios", {}) if isinstance(data, dict) else {}
    if not isinstance(raw, dict):
        raise EvaluationError("dataset_manifest.json 'image_scenarios' must be a mapping")
    return {str(key): str(value) for key, value in raw.items()}


def evaluate_vehicle_dataset(
    backend: DetectionBackend,
    dataset_root: str | Path,
    *,
    split: str = "val",
    roi: ROIConfig | None = None,
    iou_threshold: float = 0.5,
    imgsz_min: int = 320,
    imgsz_max: int = 960,
    annotate_dir: str | Path | None = None,
) -> VehicleEvaluationReport:
    """Run the exact INGRAV pipeline on one labelled split."""
    if not 0.0 < iou_threshold <= 1.0:
        raise ValueError("iou_threshold must be in (0, 1]")
    root = Path(dataset_root).expanduser().resolve()
    yaml_path = root / "dataset.yaml"
    classes = load_classes(yaml_path)
    images_dir = root / "images" / split
    labels_dir = root / "labels" / split
    if not images_dir.is_dir():
        raise EvaluationError(f"split images directory not found: {images_dir}")
    images = sorted(
        path
        for path in images_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if not images:
        raise EvaluationError(f"no images in {images_dir}")
    scenarios = _load_scenarios(root)
    pipeline = DetectionPipeline(
        backend,
        PipelineConfig(roi=roi or ROIConfig(), imgsz_min=imgsz_min, imgsz_max=imgsz_max),
    )
    results: list[_ImageResult] = []
    latencies: list[float] = []
    started = time.perf_counter()
    try:
        backend.load()
        for path in images:
            scenario = scenarios.get(path.name) or scenarios.get(path.stem) or "unspecified"
            image_result = _evaluate_image(
                path,
                labels_dir / f"{path.stem}.txt",
                scenario,
                pipeline,
                classes,
                iou_threshold,
            )
            results.append(image_result)
            latencies.append(image_result.latency_ms)
            if annotate_dir is not None:
                from ingrav.foundation.detection.visualization.renderer import (
                    render_result,
                    save_image,
                )

                frame_image = cv2.imread(str(path), cv2.IMREAD_COLOR)
                if frame_image is not None:
                    rendered = render_result(
                        cast(FrameImage, frame_image),
                        pipeline.config.roi,
                        pipeline.detect_frame(cast(FrameImage, frame_image)),
                        title=f"{path.name} — {scenario}",
                    )
                    save_image(Path(annotate_dir) / f"{path.stem}_eval.jpg", rendered)
    finally:
        backend.unload()
    wall_ms = (time.perf_counter() - started) * 1000.0
    ground_truths = sum(len(image.ground_truths) for image in results)
    if ground_truths == 0:
        raise EvaluationError(f"no ground-truth objects in {images_dir}; accuracy is NOT EVALUATED")

    aggregate: dict[str, ClassStats] = {name: ClassStats() for name in classes}
    confusion: dict[str, Counter[str]] = defaultdict(Counter)
    scenario_stats: dict[str, dict[str, ClassStats]] = defaultdict(
        lambda: {name: ClassStats() for name in classes}
    )
    scenario_confusion: dict[str, dict[str, Counter[str]]] = defaultdict(
        lambda: defaultdict(Counter)
    )
    for image in results:
        stats = scenario_stats[image.scenario]
        for class_name, _ in image.ground_truths:
            aggregate.setdefault(class_name, ClassStats()).ground_truths += 1
            stats.setdefault(class_name, ClassStats()).ground_truths += 1
        for detection in image.predictions:
            aggregate.setdefault(detection.class_name, ClassStats()).predictions += 1
            stats.setdefault(detection.class_name, ClassStats()).predictions += 1
        for _, truth_index, overlap in image.matches:
            class_name = image.ground_truths[truth_index][0]
            aggregate.setdefault(class_name, ClassStats()).true_positives += 1
            aggregate[class_name].iou_sum += overlap
            stats.setdefault(class_name, ClassStats()).true_positives += 1
            stats[class_name].iou_sum += overlap
        for actual, predicted in image.confusion.items():
            confusion[actual].update(predicted)
            scenario_confusion[image.scenario][actual].update(predicted)
        for class_stats in stats.values():
            class_stats.false_positives = class_stats.predictions - class_stats.true_positives
            class_stats.false_negatives = class_stats.ground_truths - class_stats.true_positives
    for class_stats in aggregate.values():
        class_stats.false_positives = class_stats.predictions - class_stats.true_positives
        class_stats.false_negatives = class_stats.ground_truths - class_stats.true_positives
    info = backend.info
    return VehicleEvaluationReport(
        created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        dataset=str(root),
        split=split,
        roi=(roi or ROIConfig()).to_dict(),
        iou_threshold=iou_threshold,
        classes=classes,
        backend={
            "name": info.name,
            "model": info.model,
            "device": info.device,
            "classes": list(info.classes),
            "extra": info.extra,
            "wall_ms": round(wall_ms, 1),
        },
        images=len(results),
        labelled_images=sum(1 for image in results if image.ground_truths),
        empty_images=sum(1 for image in results if not image.ground_truths),
        ground_truths=ground_truths,
        predictions=sum(len(image.predictions) for image in results),
        latency=LatencyStats.from_samples(latencies),
        aggregate=aggregate,
        confusion={actual: dict(predicted) for actual, predicted in confusion.items()},
        images_evaluated=tuple(results),
        scenarios=dict(scenario_stats),
        scenario_confusion={
            name: {actual: dict(predicted) for actual, predicted in values.items()}
            for name, values in scenario_confusion.items()
        },
    )


__all__ = [
    "ClassStats",
    "EvaluationError",
    "VehicleEvaluationReport",
    "evaluate_vehicle_dataset",
]
