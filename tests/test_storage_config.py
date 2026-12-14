"""Storage environment contract tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from ingrav.runtime.storage_config import (
    DriveArchiveConfig,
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
    assert config.drive.enabled is False
    assert config.drive.credentials_file == tmp_path / "credentials" / "google_oauth_client.json"
    assert config.drive.token_file == tmp_path / "credentials" / "google_token.json"
    assert config.drive.root_folder_id == ""
    assert config.drive.account_email == "datastorage846@gmail.com"
    assert config.drive.upload_interval_s == 10.0
    assert config.drive.batch_size == 5
    assert config.drive.max_attempts == 12
    assert config.drive.lease_s == 300.0
    assert config.drive.backoff_base_s == 15.0
    assert config.drive.backoff_max_s == 3600.0
    assert config.drive.delete_local is False
    assert config.drive.timeout_s == 60.0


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
            "STORAGE_DRIVE_ENABLED": "true",
            "STORAGE_DRIVE_CREDENTIALS_FILE": "/etc/ingrav/google_client.json",
            "STORAGE_DRIVE_TOKEN_FILE": "/etc/ingrav/google_token.json",
            "STORAGE_DRIVE_ROOT_FOLDER_ID": "drive-root-123",
            "STORAGE_DRIVE_ACCOUNT_EMAIL": "archive@example.com",
            "STORAGE_DRIVE_UPLOAD_INTERVAL_S": "2.5",
            "STORAGE_DRIVE_BATCH_SIZE": "3",
            "STORAGE_DRIVE_MAX_ATTEMPTS": "7",
            "STORAGE_DRIVE_LEASE_S": "120",
            "STORAGE_DRIVE_BACKOFF_BASE_S": "5",
            "STORAGE_DRIVE_BACKOFF_MAX_S": "600",
            "STORAGE_DRIVE_DELETE_LOCAL": "false",
            "STORAGE_DRIVE_TIMEOUT_S": "30",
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
    assert config.drive.enabled is True
    assert config.drive.credentials_file == Path("/etc/ingrav/google_client.json")
    assert config.drive.token_file == Path("/etc/ingrav/google_token.json")
    assert config.drive.root_folder_id == "drive-root-123"
    assert config.drive.account_email == "archive@example.com"
    assert config.drive.upload_interval_s == 2.5
    assert config.drive.batch_size == 3
    assert config.drive.max_attempts == 7
    assert config.drive.lease_s == 120.0
    assert config.drive.backoff_base_s == 5.0
    assert config.drive.backoff_max_s == 600.0
    assert config.drive.delete_local is False
    assert config.drive.timeout_s == 30.0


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
        {"STORAGE_DRIVE_ENABLED": "yes"},
        {"STORAGE_DRIVE_ENABLED": "true"},
        {"STORAGE_DRIVE_UPLOAD_INTERVAL_S": "0"},
        {"STORAGE_DRIVE_BATCH_SIZE": "0"},
        {"STORAGE_DRIVE_BATCH_SIZE": "1.5"},
        {"STORAGE_DRIVE_MAX_ATTEMPTS": "0"},
        {"STORAGE_DRIVE_LEASE_S": "0"},
        {"STORAGE_DRIVE_BACKOFF_BASE_S": "0"},
        {"STORAGE_DRIVE_BACKOFF_MAX_S": "10", "STORAGE_DRIVE_BACKOFF_BASE_S": "20"},
        {"STORAGE_DRIVE_TIMEOUT_S": "0"},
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


def test_drive_config_requires_a_root_when_enabled() -> None:
    with pytest.raises(StorageConfigError):
        DriveArchiveConfig(enabled=True)
    with pytest.raises(StorageConfigError):
        DriveArchiveConfig(enabled=True, root_folder_id="root", account_email="")
    with pytest.raises(StorageConfigError):
        DriveArchiveConfig(enabled=True, root_folder_id="root", account_email="not-an-email")


def test_drive_config_rejects_impossible_limits() -> None:
    with pytest.raises(StorageConfigError):
        DriveArchiveConfig(upload_interval_s=0)
    with pytest.raises(StorageConfigError):
        DriveArchiveConfig(batch_size=0)
    with pytest.raises(StorageConfigError):
        DriveArchiveConfig(max_attempts=0)
    with pytest.raises(StorageConfigError):
        DriveArchiveConfig(lease_s=0)
    with pytest.raises(StorageConfigError):
        DriveArchiveConfig(backoff_base_s=0)
    with pytest.raises(StorageConfigError):
        DriveArchiveConfig(backoff_base_s=60, backoff_max_s=30)
    with pytest.raises(StorageConfigError):
        DriveArchiveConfig(timeout_s=0)
