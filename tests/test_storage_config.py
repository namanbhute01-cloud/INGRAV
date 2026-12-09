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
    assert config.detections_policy == "events_only"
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
