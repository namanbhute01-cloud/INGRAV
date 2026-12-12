"""Storage environment contract tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from ingrav.runtime.storage_config import (
    StorageConfig,
    StorageConfigError,
    load_storage_config,
)


def test_defaults_follow_the_application_data_dir(tmp_path: Path) -> None:
    config = load_storage_config(data_dir=tmp_path, environ={})
    assert config.backend == "sqlite"
    assert config.enabled is True
    assert config.db_path == tmp_path / "industrial_vision.db"
    assert config.evidence_root == tmp_path / "events"
    assert config.export_root == tmp_path / "exports"
    assert config.image_format == "jpg"
    assert config.image_quality == 90
    assert config.detections_policy == "all"
    assert config.detection_image_mode == "first"
    assert config.detection_layout == "class_first"
    assert config.save_detection_crops is True
    assert config.save_annotated_frames is False
    assert config.capture_interval_s == 2.0
    assert config.max_images_per_track == 100
    assert config.csv_auto_export is False
    assert config.export_on_shutdown is True
    assert config.min_free_gb == 5.0


def test_explicit_paths_are_not_rewritten(tmp_path: Path) -> None:
    config = load_storage_config(
        data_dir=tmp_path / "data",
        environ={
            "STORAGE_BACKEND": "none",
            "STORAGE_DB_PATH": "/var/lib/ingrav/site.db",
            "STORAGE_EVIDENCE_ROOT": "/srv/events",
            "STORAGE_EXPORT_ROOT": "/srv/exports",
            "STORAGE_IMAGE_FORMAT": "jpeg",
            "STORAGE_IMAGE_QUALITY": "80",
            "STORAGE_DETECTIONS_POLICY": "off",
            "STORAGE_DETECTION_IMAGE_MODE": "all",
            "STORAGE_DETECTION_LAYOUT": "class_first",
            "STORAGE_SAVE_DETECTION_CROPS": "false",
            "STORAGE_SAVE_ANNOTATED_FRAMES": "true",
            "STORAGE_CAPTURE_INTERVAL_S": "0.5",
            "STORAGE_MAX_IMAGES_PER_TRACK": "25",
            "STORAGE_CSV_AUTO_EXPORT": "true",
            "STORAGE_EXPORT_ON_SHUTDOWN": "false",
            "STORAGE_MIN_FREE_GB": "1.5",
        },
    )
    assert config.enabled is False
    assert config.db_path == Path("/var/lib/ingrav/site.db")
    assert config.evidence_root == Path("/srv/events")
    assert config.export_root == Path("/srv/exports")
    assert config.image_format == "jpg"
    assert config.image_quality == 80
    assert config.detections_policy == "off"
    assert config.detection_image_mode == "all"
    assert config.save_detection_crops is False
    assert config.save_annotated_frames is True
    assert config.capture_interval_s == 0.5
    assert config.max_images_per_track == 25
    assert config.csv_auto_export is True
    assert config.export_on_shutdown is False
    assert config.min_free_gb == 1.5


def test_blank_values_fall_back_to_defaults(tmp_path: Path) -> None:
    config = load_storage_config(
        data_dir=tmp_path,
        environ={"STORAGE_DB_PATH": "   ", "STORAGE_IMAGE_QUALITY": ""},
    )
    assert config.db_path == tmp_path / "industrial_vision.db"
    assert config.image_quality == 90


@pytest.mark.parametrize(
    "environ",
    [
        {"STORAGE_BACKEND": "postgres"},
        {"STORAGE_IMAGE_FORMAT": "gif"},
        {"STORAGE_IMAGE_QUALITY": "101"},
        {"STORAGE_IMAGE_QUALITY": "zero"},
        {"STORAGE_DETECTIONS_POLICY": "everything"},
        {"STORAGE_DETECTION_IMAGE_MODE": "sometimes"},
        {"STORAGE_DETECTION_LAYOUT": "date_first"},
        {"STORAGE_SAVE_DETECTION_CROPS": "perhaps"},
        {"STORAGE_CAPTURE_INTERVAL_S": "0"},
        {"STORAGE_MAX_IMAGES_PER_TRACK": "0"},
        {"STORAGE_MIN_FREE_GB": "-1"},
    ],
)
def test_invalid_values_name_the_variable(environ: dict[str, str]) -> None:
    with pytest.raises(StorageConfigError):
        load_storage_config(environ=environ)


def test_dataclass_rejects_impossible_quality() -> None:
    with pytest.raises(StorageConfigError):
        StorageConfig(image_quality=0)
    with pytest.raises(StorageConfigError):
        StorageConfig(image_quality=101)


def test_dataclass_rejects_impossible_capture_policy() -> None:
    with pytest.raises(StorageConfigError):
        StorageConfig(capture_interval_s=0)
    with pytest.raises(StorageConfigError):
        StorageConfig(max_images_per_track=0)
    with pytest.raises(StorageConfigError):
        StorageConfig(detection_layout="date_first")  # type: ignore[arg-type]
    with pytest.raises(StorageConfigError):
        StorageConfig(detections_policy="everything")  # type: ignore[arg-type]
    with pytest.raises(StorageConfigError):
        StorageConfig(detection_image_mode="sometimes")  # type: ignore[arg-type]
    with pytest.raises(StorageConfigError):
        StorageConfig(backend="postgres")  # type: ignore[arg-type]
    with pytest.raises(StorageConfigError):
        StorageConfig(image_format="gif")  # type: ignore[arg-type]
