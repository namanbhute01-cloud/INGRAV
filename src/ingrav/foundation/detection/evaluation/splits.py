"""Freeze and verify the held-out test split.

Accuracy claims are only meaningful if the test split is fixed before tuning.
This module writes a SHA-256 manifest for every test image and label, rejects
group leakage and ungrouped filenames, and can later prove that the split has
not changed.  It never edits images, labels or the dataset YAML.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ingrav.foundation.detection.evaluation.dataset import (
    DEFAULT_SPLITS,
    IMAGE_SUFFIXES,
    DatasetError,
    split_paths,
)

MANIFEST_NAME = "test_split_manifest.json"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _images(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(
        path
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


def _dataset_root(dataset_yaml: Path) -> Path:
    images, _ = split_paths(dataset_yaml, "test")
    return images.parent.parent.resolve()


def _group(stem: str) -> str:
    return stem.split("__", 1)[0]


def _check_grouping(root: Path, dataset_yaml: Path) -> None:
    """Require the documented group separator and no cross-split group."""
    by_split: dict[str, set[str]] = {}
    ungrouped: list[str] = []
    for split in DEFAULT_SPLITS:
        images, _ = split_paths(dataset_yaml, split)
        groups: set[str] = set()
        for image in _images(images):
            if "__" not in image.stem:
                ungrouped.append(f"{split}/{image.name}")
                continue
            groups.add(_group(image.stem))
        by_split[split] = groups
    if ungrouped:
        sample = ", ".join(ungrouped[:5])
        raise DatasetError(
            "cannot freeze a split without recording/session/visit group names "
            f"(missing '__'): {sample}"
        )
    leaked = sorted(by_split["test"] & (by_split["train"] | by_split["val"]))
    if leaked:
        raise DatasetError(
            "test split shares a recording/session/visit group with train/val: " + ", ".join(leaked)
        )


def _image_entry(root: Path, image: Path, label: Path) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "path": image.relative_to(root).as_posix(),
        "sha256": _sha256(image),
        "bytes": image.stat().st_size,
    }
    if label.is_file():
        entry["label_path"] = label.relative_to(root).as_posix()
        entry["label_sha256"] = _sha256(label)
    else:
        entry["label_path"] = None
        entry["label_sha256"] = None
    return entry


def _split_digest(dataset_yaml_sha256: str, images: list[dict[str, Any]]) -> str:
    payload = {
        "dataset_yaml_sha256": dataset_yaml_sha256,
        "images": images,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def freeze_test_split(
    dataset: str | Path,
    *,
    out: str | Path | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Write a frozen manifest for the test split and return it.

    An empty test split is refused: a manifest with no images cannot support an
    accuracy claim.  The destination is not overwritten unless ``overwrite`` is
    explicitly requested.
    """
    dataset_yaml = Path(dataset).expanduser().resolve() / "dataset.yaml"
    if not dataset_yaml.is_file():
        raise DatasetError(f"dataset YAML not found: {dataset_yaml}")
    root = _dataset_root(dataset_yaml)
    _check_grouping(root, dataset_yaml)

    images_dir, labels_dir = split_paths(dataset_yaml, "test")
    images = _images(images_dir)
    if not images:
        raise DatasetError("test split is empty; collect and label owner footage before freezing")

    entries = [_image_entry(root, image, labels_dir / f"{image.stem}.txt") for image in images]
    dataset_yaml_sha256 = _sha256(dataset_yaml)
    manifest: dict[str, Any] = {
        "dataset": root.name,
        "split": "test",
        "frozen": True,
        "frozen_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "image_count": len(entries),
        "total_bytes": sum(int(entry["bytes"]) for entry in entries),
        "dataset_yaml_sha256": dataset_yaml_sha256,
        "test_split_sha256": _split_digest(dataset_yaml_sha256, entries),
        "groups": sorted({_group(image.stem) for image in images}),
        "images": entries,
        "accuracy": "NOT EVALUATED",
        "note": (
            "Freeze before tuning. Evaluate this exact manifest once; any change "
            "to an image, label or dataset.yaml invalidates the freeze."
        ),
    }

    target = Path(out).expanduser() if out is not None else root / MANIFEST_NAME
    if target.exists() and not overwrite:
        raise DatasetError(f"manifest already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    handle, temp_name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=target.parent
    )
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            stream.write(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_name, target)
    except BaseException:
        Path(temp_name).unlink(missing_ok=True)
        raise
    return manifest


@dataclass(frozen=True, slots=True)
class SplitVerification:
    """Comparison of a frozen manifest with the current test split."""

    manifest_path: Path
    checked: int
    missing: tuple[str, ...] = ()
    changed: tuple[str, ...] = ()
    extra: tuple[str, ...] = ()
    dataset_yaml_changed: bool = False
    manifest_digest_ok: bool = True

    @property
    def ok(self) -> bool:
        return (
            not self.missing
            and not self.changed
            and not self.extra
            and not self.dataset_yaml_changed
            and self.manifest_digest_ok
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "manifest": str(self.manifest_path),
            "checked": self.checked,
            "missing": list(self.missing),
            "changed": list(self.changed),
            "extra": list(self.extra),
            "dataset_yaml_changed": self.dataset_yaml_changed,
            "manifest_digest_ok": self.manifest_digest_ok,
        }


def verify_test_split(
    dataset: str | Path,
    *,
    manifest: str | Path | None = None,
) -> SplitVerification:
    """Check the current test split against a frozen manifest."""
    dataset_yaml = Path(dataset).expanduser().resolve() / "dataset.yaml"
    if not dataset_yaml.is_file():
        raise DatasetError(f"dataset YAML not found: {dataset_yaml}")
    root = _dataset_root(dataset_yaml)
    manifest_path = Path(manifest).expanduser() if manifest is not None else root / MANIFEST_NAME
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise DatasetError(f"cannot read manifest {manifest_path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise DatasetError(f"invalid manifest JSON {manifest_path}: {exc}") from exc
    if not isinstance(payload, dict) or payload.get("split") != "test":
        raise DatasetError(f"not a test-split manifest: {manifest_path}")
    raw_images = payload.get("images")
    if not isinstance(raw_images, list):
        raise DatasetError(f"manifest has no image list: {manifest_path}")

    expected: dict[str, dict[str, Any]] = {}
    for raw in raw_images:
        if not isinstance(raw, dict) or not isinstance(raw.get("path"), str):
            raise DatasetError(f"malformed image entry in {manifest_path}")
        expected[raw["path"]] = raw

    images_dir, labels_dir = split_paths(dataset_yaml, "test")
    current = {image.relative_to(root).as_posix(): image for image in _images(images_dir)}
    missing = sorted(set(expected) - set(current))
    extra = sorted(set(current) - set(expected))
    changed: list[str] = []
    for relative, image in current.items():
        raw = expected.get(relative)
        if raw is None:
            continue
        if _sha256(image) != raw.get("sha256"):
            changed.append(relative)
            continue
        label = labels_dir / f"{image.stem}.txt"
        current_label_hash = _sha256(label) if label.is_file() else None
        if current_label_hash != raw.get("label_sha256"):
            changed.append(relative)

    dataset_yaml_sha256 = _sha256(dataset_yaml)
    digest_ok = payload.get("dataset_yaml_sha256") == dataset_yaml_sha256
    entries = [expected[key] for key in sorted(expected)]
    digest_ok = digest_ok and payload.get("test_split_sha256") == _split_digest(
        dataset_yaml_sha256, entries
    )
    return SplitVerification(
        manifest_path=manifest_path,
        checked=len(current),
        missing=tuple(missing),
        changed=tuple(sorted(changed)),
        extra=tuple(extra),
        dataset_yaml_changed=payload.get("dataset_yaml_sha256") != dataset_yaml_sha256,
        manifest_digest_ok=bool(digest_ok),
    )


__all__ = [
    "MANIFEST_NAME",
    "SplitVerification",
    "freeze_test_split",
    "verify_test_split",
]
