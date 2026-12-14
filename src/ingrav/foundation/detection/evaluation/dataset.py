"""Validation for a YOLO-format vehicle detection dataset.

The validator fabricates nothing: an empty dataset skeleton is reported as
``status: empty`` and accuracy stays NOT EVALUATED.  It checks decoded images,
label parsing, normalised boxes, class IDs, orphans, exact/near duplicates and
split leakage, and never alters a file.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp"})
DEFAULT_SPLITS = ("train", "val", "test")


class DatasetError(ValueError):
    """The dataset YAML or directory layout is invalid."""


@dataclass(frozen=True, slots=True)
class LabelBox:
    """One validated YOLO label row in normalised coordinates."""

    class_id: int
    x_center: float
    y_center: float
    width: float
    height: float


@dataclass(slots=True)
class DatasetReport:
    """Machine-readable validation outcome."""

    root: Path
    classes: tuple[str, ...]
    splits: dict[str, int] = field(default_factory=dict)
    images: int = 0
    labelled_images: int = 0
    empty_images: int = 0
    labels: int = 0
    class_counts: dict[str, int] = field(default_factory=dict)
    split_class_counts: dict[str, dict[str, int]] = field(default_factory=dict)
    duplicate_pairs: list[dict[str, str]] = field(default_factory=list)
    split_leakage: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def status(self) -> str:
        if self.images == 0:
            return "empty"
        if self.errors:
            return "invalid"
        return "ok"

    @property
    def ok(self) -> bool:
        return not self.errors

    def as_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "ok": self.ok,
            "accuracy": "NOT EVALUATED",
            "root": str(self.root),
            "classes": list(self.classes),
            "splits": self.splits,
            "images": self.images,
            "labelled_images": self.labelled_images,
            "empty_images": self.empty_images,
            "labels": self.labels,
            "class_counts": self.class_counts,
            "split_class_counts": self.split_class_counts,
            "duplicate_pairs": self.duplicate_pairs,
            "split_leakage": self.split_leakage,
            "errors": self.errors,
            "warnings": self.warnings,
        }

    def write_json(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.as_dict(), indent=2, sort_keys=True) + "\n", "utf-8")
        return target


def load_classes(dataset_yaml: str | Path) -> tuple[str, ...]:
    """Read the ordered class names from a YOLO ``dataset.yaml``."""
    path = Path(dataset_yaml)
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise DatasetError(f"dataset YAML not found: {path}") from None
    except yaml.YAMLError as exc:
        raise DatasetError(f"invalid dataset YAML {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise DatasetError(f"dataset YAML {path} must be a mapping")
    names = data.get("names")
    if isinstance(names, dict):
        try:
            ordered = [str(names[key]) for key in sorted(names, key=int)]
        except (TypeError, ValueError) as exc:
            raise DatasetError(f"dataset names must use integer ids: {exc}") from exc
    elif isinstance(names, list):
        ordered = [str(name) for name in names]
    else:
        raise DatasetError("dataset YAML must define 'names' as a list or id mapping")
    if not ordered or any(not name.strip() for name in ordered):
        raise DatasetError("dataset class names must not be blank")
    if len(set(ordered)) != len(ordered):
        raise DatasetError("dataset class names must be unique")
    return tuple(ordered)


def split_paths(dataset_yaml: Path, split: str) -> tuple[Path, Path]:
    """Resolve the images and labels directories for one split."""
    data = yaml.safe_load(dataset_yaml.read_text(encoding="utf-8"))
    root = dataset_yaml.parent
    if isinstance(data, dict) and isinstance(data.get("path"), str):
        configured = Path(data["path"]).expanduser()
        root = configured if configured.is_absolute() else (root / configured).resolve()
    images = root / "images" / split
    labels = root / "labels" / split
    return images, labels


def _image_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _dhash(image: np.ndarray) -> int:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    bits = resized[:, 1:] > resized[:, :-1]
    value = 0
    for bit in bits.flatten():
        value = (value << 1) | int(bool(bit))
    return value


def _hamming(left: int, right: int) -> int:
    return (left ^ right).bit_count()


def _parse_label(path: Path, class_count: int, report: DatasetReport) -> int:
    text = path.read_text(encoding="utf-8")
    count = 0
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        parts = line.split()
        where = f"{path}:{line_number}"
        if len(parts) != 5:
            report.errors.append(f"{where}: expected 5 fields, got {len(parts)}")
            continue
        try:
            class_id = int(parts[0])
            x_center, y_center, width, height = (float(value) for value in parts[1:])
        except ValueError:
            report.errors.append(f"{where}: non-numeric label")
            continue
        if not 0 <= class_id < class_count:
            report.errors.append(f"{where}: class id {class_id} outside 0..{class_count - 1}")
            continue
        if width <= 0 or height <= 0:
            report.errors.append(f"{where}: width/height must be positive")
            continue
        if not all(0.0 <= value <= 1.0 for value in (x_center, y_center, width, height)):
            report.errors.append(f"{where}: values must be normalised to [0, 1]")
            continue
        half_w = width / 2
        half_h = height / 2
        if x_center - half_w < -1e-6 or x_center + half_w > 1 + 1e-6:
            report.errors.append(f"{where}: box exceeds image width")
            continue
        if y_center - half_h < -1e-6 or y_center + half_h > 1 + 1e-6:
            report.errors.append(f"{where}: box exceeds image height")
            continue
        count += 1
    return count


def validate_dataset(root: str | Path, *, near_duplicate_distance: int = 4) -> DatasetReport:
    """Validate one YOLO dataset directory and return a report."""
    base = Path(root).expanduser().resolve()
    dataset_yaml = base / "dataset.yaml"
    classes = load_classes(dataset_yaml)
    report = DatasetReport(root=base, classes=classes)
    all_images: list[tuple[str, Path, str, int]] = []
    seen_stems: dict[str, Path] = {}

    for split in DEFAULT_SPLITS:
        images_dir, labels_dir = split_paths(dataset_yaml, split)
        report.splits[split] = 0
        report.split_class_counts[split] = {}
        if not images_dir.is_dir():
            report.warnings.append(f"{split}: images directory missing ({images_dir})")
            continue
        split_counts: Counter[int] = Counter()
        images = sorted(
            path
            for path in images_dir.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
        image_stems = {path.stem for path in images}
        if labels_dir.is_dir():
            for label in labels_dir.glob("*.txt"):
                if label.stem not in image_stems:
                    report.errors.append(f"{split}: label without image: {label.name}")
        elif images:
            report.warnings.append(f"{split}: labels directory missing ({labels_dir})")
        for path in images:
            report.images += 1
            report.splits[split] += 1
            seen_stems.setdefault(path.stem, path)
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None:
                report.errors.append(f"{split}: cannot decode image {path.name}")
                continue
            try:
                digest = _image_hash(path)
                hash_value = _dhash(image)
            except OSError as exc:
                report.errors.append(f"{split}: cannot read {path.name}: {exc}")
                continue
            all_images.append((split, path, digest, hash_value))
            label_path = labels_dir / f"{path.stem}.txt"
            if not label_path.is_file():
                report.empty_images += 1
                continue
            count = _parse_label(label_path, len(classes), report)
            if count:
                report.labelled_images += 1
                report.labels += count
            else:
                report.empty_images += 1
            for line in label_path.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) == 5:
                    try:
                        split_counts[int(parts[0])] += 1
                    except ValueError:
                        continue
        report.split_class_counts[split] = {
            classes[class_id]: count
            for class_id, count in sorted(split_counts.items())
            if 0 <= class_id < len(classes)
        }
        for class_id, count in split_counts.items():
            if 0 <= class_id < len(classes):
                name = classes[class_id]
                report.class_counts[name] = report.class_counts.get(name, 0) + count

    by_digest: dict[str, list[tuple[str, Path]]] = defaultdict(list)
    for split, path, digest, _ in all_images:
        by_digest[digest].append((split, path))
    for rows in by_digest.values():
        if len(rows) < 2:
            continue
        for index, (left_split, left) in enumerate(rows):
            for right_split, right in rows[index + 1 :]:
                report.duplicate_pairs.append(
                    {
                        "kind": "exact",
                        "left": f"{left_split}/{left.name}",
                        "right": f"{right_split}/{right.name}",
                    }
                )
                if left_split != right_split:
                    report.split_leakage.append(
                        f"exact duplicate across splits: {left_split}/{left.name} "
                        f"and {right_split}/{right.name}"
                    )

    for index, (left_split, left, _, left_hash) in enumerate(all_images):
        for right_split, right, _, right_hash in all_images[index + 1 :]:
            if left == right:
                continue
            distance = _hamming(left_hash, right_hash)
            if distance > near_duplicate_distance:
                continue
            if any(
                pair["left"] in {f"{left_split}/{left.name}", f"{right_split}/{right.name}"}
                and pair["right"] in {f"{left_split}/{left.name}", f"{right_split}/{right.name}"}
                for pair in report.duplicate_pairs
            ):
                continue
            report.duplicate_pairs.append(
                {
                    "kind": f"near:{distance}",
                    "left": f"{left_split}/{left.name}",
                    "right": f"{right_split}/{right.name}",
                }
            )
            if left_split != right_split:
                report.split_leakage.append(
                    f"near duplicate ({distance} bits) across splits: "
                    f"{left_split}/{left.name} and {right_split}/{right.name}"
                )

    groups: dict[str, set[str]] = defaultdict(set)
    grouped = False
    for split, path, _, _ in all_images:
        stem = path.stem
        if "__" in stem:
            grouped = True
        group = stem.split("__", 1)[0] if "__" in stem else stem
        groups[group].add(split)
    for group, splits in sorted(groups.items()):
        if len(splits) > 1:
            report.split_leakage.append(f"group {group!r} appears in {', '.join(sorted(splits))}")
    if not grouped and len({split for split, *_ in all_images}) > 1:
        report.warnings.append(
            "no '__' group separator in image names; recording/session/visit leakage "
            "cannot be checked automatically"
        )

    if report.images == 0:
        report.warnings.append(
            "dataset skeleton is empty; add representative owner footage before evaluation"
        )
    return report


__all__ = [
    "DEFAULT_SPLITS",
    "IMAGE_SUFFIXES",
    "DatasetError",
    "DatasetReport",
    "LabelBox",
    "load_classes",
    "split_paths",
    "validate_dataset",
]
