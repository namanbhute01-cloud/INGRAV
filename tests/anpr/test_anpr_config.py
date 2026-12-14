"""A-09: ANPR configuration loading and field-path validation."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from anpr_core.config import (
    AnprConfig,
    default_anpr_config_path,
    load_anpr_config,
)


def _write(path: Path, body: str) -> Path:
    path.write_text(body, encoding="utf-8")
    return path


def test_shipped_config_loads_with_safe_defaults() -> None:
    config = load_anpr_config(default_anpr_config_path())
    assert isinstance(config, AnprConfig)
    assert config.enabled is False
    assert config.profile == "standard"
    assert config.detector.backend == "fast_alpr"
    assert config.detector.imgsz_min == 320
    assert config.detector.imgsz_max == 640
    assert config.ocr.backend == "fast_plate_ocr"
    assert config.ocr.fallback is None
    assert config.ocr.fallback_below == pytest.approx(0.55)
    assert config.quality.min_width_px == 64
    assert config.quality.aspect == (1.5, 6.5)
    assert config.schedule.max_ocr_per_track == 15
    assert config.consensus.min_frames == 3
    assert config.registry.dedupe_window_s == 900
    assert config.privacy.log_plate_text is False


def test_overrides_are_loaded(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "anpr.yaml",
        """
anpr:
  enabled: true
  profile: lite
  detector:
    backend: fake
    conf: 0.2
    imgsz_min: 256
    imgsz_max: 416
  ocr:
    backend: fake
  search:
    vehicle_pad_pct: 0.1
    vertical_band: [0.3, 1.0]
  schedule:
    detect_every_n_samples: 2
    ocr_min_interval_s: 0.5
  evidence:
    jpeg_quality: 80
""",
    )
    config = load_anpr_config(path)
    assert config.enabled is True
    assert config.profile == "lite"
    assert config.detector.backend == "fake"
    assert config.detector.conf == pytest.approx(0.2)
    assert config.search.vertical_band == (0.3, 1.0)
    assert config.schedule.detect_every_n_samples == 2
    assert config.evidence.jpeg_quality == 80


@pytest.mark.parametrize(
    ("snippet", "fields"),
    [
        ("quality: {min_width_px: 0}", ("quality", "min_width_px")),
        ("quality: {aspect: [5.0, 1.0]}", ("quality", "aspect")),
        ("quality: {brightness: [220.0, 40.0]}", ("quality", "brightness")),
        ("schedule: {max_ocr_per_track: 0}", ("schedule", "max_ocr_per_track")),
        ("consensus: {min_frames: 0}", ("consensus", "min_frames")),
        ("consensus: {min_agreement: 1.5}", ("consensus", "min_agreement")),
        ("search: {vertical_band: [0.8, 0.2]}", ("search", "vertical_band")),
        ("privacy: {retention_days: 0}", ("privacy", "retention_days")),
        ("evidence: {jpeg_quality: 101}", ("evidence", "jpeg_quality")),
        ("quality: {unknown_field: 1}", ("quality", "unknown_field")),
    ],
)
def test_invalid_fields_name_their_path(
    tmp_path: Path, snippet: str, fields: tuple[str, str]
) -> None:
    path = _write(
        tmp_path / "anpr.yaml",
        f"""
anpr:
  detector: {{backend: fake}}
  ocr: {{backend: fake}}
  {snippet}
""",
    )
    with pytest.raises(ValidationError) as excinfo:
        load_anpr_config(path)
    message = str(excinfo.value)
    assert fields[0] in message
    assert fields[1] in message


def test_cross_field_imgsz_validation(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "anpr.yaml",
        """
anpr:
  detector: {backend: fake, imgsz_min: 640, imgsz_max: 320}
  ocr: {backend: fake}
""",
    )
    with pytest.raises(ValidationError, match="imgsz_min must be <= imgsz_max"):
        load_anpr_config(path)


@pytest.mark.parametrize(
    ("ocr", "message"),
    [
        (
            "{backend: fake, fallback: fake}",
            "fallback must differ from ocr.backend",
        ),
        (
            "{backend: fake, fallback: rapidocr, fallback_below: 0.3, fallback_min_conf: 0.5}",
            "fallback_min_conf must be <= ocr.fallback_below",
        ),
    ],
)
def test_ocr_fallback_cross_field_validation(tmp_path: Path, ocr: str, message: str) -> None:
    path = _write(
        tmp_path / "anpr.yaml",
        f"""
anpr:
  detector: {{backend: fake}}
  ocr: {ocr}
""",
    )
    with pytest.raises(ValidationError, match=message):
        load_anpr_config(path)


def test_required_sections(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "anpr.yaml",
        """
anpr:
  detector: {backend: fake}
""",
    )
    with pytest.raises(ValidationError) as excinfo:
        load_anpr_config(path)
    assert "ocr" in str(excinfo.value)


def test_file_level_errors(tmp_path: Path) -> None:
    missing = tmp_path / "missing.yaml"
    with pytest.raises(FileNotFoundError):
        load_anpr_config(missing)

    empty = _write(tmp_path / "empty.yaml", "")
    with pytest.raises(ValueError, match="empty"):
        load_anpr_config(empty)

    wrong_root = _write(tmp_path / "root.yaml", "- anpr\n")
    with pytest.raises(ValueError, match="mapping"):
        load_anpr_config(wrong_root)

    no_section = _write(tmp_path / "no.yaml", "other: {}\n")
    with pytest.raises(ValueError, match="missing required 'anpr'"):
        load_anpr_config(no_section)

    bad_section = _write(tmp_path / "bad.yaml", "anpr: nope\n")
    with pytest.raises(ValueError, match="'anpr' must be a mapping"):
        load_anpr_config(bad_section)


def test_config_is_frozen() -> None:
    config = load_anpr_config(default_anpr_config_path())
    with pytest.raises(ValidationError):
        config.enabled = True  # type: ignore[misc]
