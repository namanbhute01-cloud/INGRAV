"""Native Ultralytics validation for a labelled YOLO dataset.

This is deliberately a thin adapter: Ultralytics owns the metrics and plots,
while INGRAV records the package version, checkpoint hash and output directory.
Fine-tuned checkpoints are expected here; a stock COCO checkpoint has different
class IDs from ``datasets/vehicle_detection_v1`` and its native per-class
numbers would be misleading, so the command reports that mapping instead of
pretending the result is valid.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ingrav.foundation.detection.evaluation.dataset import DatasetError, load_classes


class NativeValidationError(RuntimeError):
    """Ultralytics validation could not run or returned no metrics."""


@dataclass(frozen=True, slots=True)
class NativeValidation:
    """Recorded result of one Ultralytics validation run."""

    save_dir: Path
    metrics: dict[str, Any]
    names: dict[int, str]
    package_version: str
    weights: str
    weights_sha256: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "module": "ultralytics",
            "package_version": self.package_version,
            "weights": self.weights,
            "weights_sha256": self.weights_sha256,
            "save_dir": str(self.save_dir),
            "names": {str(key): value for key, value in self.names.items()},
            "metrics": self.metrics,
        }

    def write_json(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.as_dict(), indent=2) + "\n", encoding="utf-8")
        return target


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _num(value: object) -> float | None:
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def run_native_validation(
    weights: str | Path,
    data: str | Path,
    *,
    split: str = "val",
    imgsz: int = 640,
    conf: float = 0.001,
    iou: float = 0.6,
    device: str = "cpu",
    project: str | Path = "runs/detection/native",
    name: str = "val",
    plots: bool = True,
) -> NativeValidation:
    """Run ``YOLO.val`` and return the packaged metrics."""
    weight_path = Path(weights).expanduser()
    if not weight_path.is_file():
        raise NativeValidationError(f"checkpoint not found: {weight_path}")
    data_path = Path(data).expanduser()
    if not data_path.is_file():
        raise NativeValidationError(f"dataset YAML not found: {data_path}")
    try:
        classes = load_classes(data_path)
    except DatasetError as exc:
        raise NativeValidationError(str(exc)) from exc
    try:
        import ultralytics
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise NativeValidationError(
            'ultralytics is not installed; run pip install -e ".[detect]"'
        ) from exc

    model = ultralytics.YOLO(str(weight_path))  # type: ignore[attr-defined]
    model_names = getattr(model, "names", {})
    model_names = (
        {int(key): str(value) for key, value in model_names.items()}
        if isinstance(model_names, dict)
        else {index: str(value) for index, value in enumerate(model_names)}
    )
    if sorted(model_names.values()) != sorted(classes):
        raise NativeValidationError(
            "checkpoint classes do not match dataset classes: "
            f"model={sorted(model_names.values())} data={sorted(classes)}. "
            "Run native validation only with a checkpoint trained on this dataset."
        )
    try:
        results = model.val(
            data=str(data_path),
            split=split,
            imgsz=imgsz,
            conf=conf,
            iou=iou,
            device=None if device == "auto" else device,
            project=str(project),
            name=name,
            plots=plots,
            verbose=False,
        )
    except Exception as exc:
        raise NativeValidationError(f"Ultralytics validation failed: {exc}") from exc
    metrics = getattr(results, "results_dict", None)
    if not isinstance(metrics, dict) or not metrics:
        raise NativeValidationError("Ultralytics returned no metrics")
    box = getattr(results, "box", None)
    per_class: dict[str, dict[str, float | None]] = {}
    maps = list(getattr(box, "maps", []) or [])
    ap_class_index = list(getattr(box, "ap_class_index", []) or [])
    for position, class_id in enumerate(ap_class_index):
        name = model_names.get(int(class_id), str(class_id))
        per_class[name] = {
            "mAP50_95": _num(maps[position]) if position < len(maps) else None,
        }
    if per_class:
        metrics["per_class"] = per_class
    save_dir = Path(getattr(results, "save_dir", Path(project) / name))
    return NativeValidation(
        save_dir=save_dir,
        metrics={
            str(key): _num(value) if _num(value) is not None else value
            for key, value in metrics.items()
        },
        names=model_names,
        package_version=str(getattr(ultralytics, "__version__", "unknown")),
        weights=str(weight_path),
        weights_sha256=_sha256(weight_path),
    )


__all__ = ["NativeValidation", "NativeValidationError", "run_native_validation"]
