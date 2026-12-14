"""Pydantic configuration for Module 02 (``config/anpr.yaml``).

Validation errors name the exact field path, for example
``quality.min_width_px``.  Unknown keys are rejected so a typo cannot silently
fall back to a default.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class DetectorConfig(_StrictModel):
    """Plate detector selection and input policy."""

    backend: str = Field(min_length=1)
    model: str | None = None
    conf: float = Field(default=0.30, ge=0.0, le=1.0)
    imgsz_min: int = Field(default=320, ge=32)
    imgsz_max: int = Field(default=640, ge=32)

    @model_validator(mode="after")
    def _check_imgsz(self) -> DetectorConfig:
        if self.imgsz_min > self.imgsz_max:
            raise ValueError("imgsz_min must be <= imgsz_max")
        return self


class OcrConfig(_StrictModel):
    """OCR backend selection.

    ``fallback`` is optional and runs only when the primary reading is empty,
    fails, or scores below ``fallback_below`` (see the ANPR cascade).  Both
    thresholds are provisional tuning knobs, not accuracy claims.
    """

    backend: str = Field(min_length=1)
    variant: str | None = None
    min_conf: float = Field(default=0.30, ge=0.0, le=1.0)
    fallback: str | None = None
    fallback_below: float = Field(default=0.55, ge=0.0, le=1.0)
    fallback_min_conf: float = Field(default=0.30, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _check_fallback(self) -> OcrConfig:
        if self.fallback is None:
            return self
        if self.fallback == self.backend:
            raise ValueError("ocr.fallback must differ from ocr.backend")
        if self.fallback_min_conf > self.fallback_below:
            raise ValueError("ocr.fallback_min_conf must be <= ocr.fallback_below")
        return self


class SearchConfig(_StrictModel):
    """Plate search region inside the vehicle box."""

    vehicle_pad_pct: float = Field(default=0.05, ge=0.0, le=0.5)
    vertical_band: tuple[float, float] | None = None

    @field_validator("vertical_band")
    @classmethod
    def _check_band(cls, value: tuple[float, float] | None) -> tuple[float, float] | None:
        if value is None:
            return None
        low, high = value
        if not 0.0 <= low < high <= 1.0:
            raise ValueError("vertical_band must satisfy 0 <= low < high <= 1")
        return value


class QualityConfig(_StrictModel):
    """Quality-gate thresholds (architecture §9.5)."""

    min_width_px: int = Field(default=64, ge=1)
    min_height_px: int = Field(default=16, ge=1)
    min_sharpness: float = Field(default=40.0, ge=0.0)
    brightness: tuple[float, float] = (40.0, 220.0)
    aspect: tuple[float, float] = (1.5, 6.5)

    @field_validator("brightness")
    @classmethod
    def _check_brightness(cls, value: tuple[float, float]) -> tuple[float, float]:
        low, high = value
        if not 0.0 <= low < high <= 255.0:
            raise ValueError("brightness must satisfy 0 <= low < high <= 255")
        return value

    @field_validator("aspect")
    @classmethod
    def _check_aspect(cls, value: tuple[float, float]) -> tuple[float, float]:
        low, high = value
        if not 0.0 < low <= high:
            raise ValueError("aspect must satisfy 0 < low <= high")
        return value


class ScheduleConfig(_StrictModel):
    """Detector and OCR compute budget."""

    detect_every_n_samples: int = Field(default=1, ge=1)
    ocr_min_interval_s: float = Field(default=0.3, ge=0.0)
    max_ocr_per_track: int = Field(default=15, ge=1)
    stop_after_confirmed_extra: int = Field(default=2, ge=0)


class ConsensusConfig(_StrictModel):
    """Temporal-vote confirmation thresholds."""

    min_frames: int = Field(default=3, ge=1)
    min_agreement: float = Field(default=0.60, ge=0.0, le=1.0)
    min_weight: float = Field(default=1.2, ge=0.0)
    char_vote: bool = True
    buffer_cap: int = Field(default=40, ge=1)
    stop_after_confirmed_extra: int = Field(default=2, ge=0)


class RegistryConfig(_StrictModel):
    """Plate-list dedupe rules."""

    dedupe_window_s: float = Field(default=900.0, ge=0.0)
    flag_edit_distance: int = Field(default=1, ge=0)


class EvidenceConfig(_StrictModel):
    """Evidence crops written by the application writer."""

    save_plate_crop: bool = True
    save_vehicle_crop: bool = True
    jpeg_quality: int = Field(default=90, ge=1, le=100)


class PrivacyConfig(_StrictModel):
    """Privacy controls; plate text is never logged at INFO by default."""

    log_plate_text: bool = False
    retention_days: int = Field(default=90, ge=1)


class AnprConfig(_StrictModel):
    """Top-level ``anpr`` section."""

    enabled: bool = False
    profile: Literal["lite", "standard", "accurate"] = "standard"
    detector: DetectorConfig
    ocr: OcrConfig
    search: SearchConfig = Field(default_factory=SearchConfig)
    quality: QualityConfig = Field(default_factory=QualityConfig)
    schedule: ScheduleConfig = Field(default_factory=ScheduleConfig)
    consensus: ConsensusConfig = Field(default_factory=ConsensusConfig)
    registry: RegistryConfig = Field(default_factory=RegistryConfig)
    evidence: EvidenceConfig = Field(default_factory=EvidenceConfig)
    privacy: PrivacyConfig = Field(default_factory=PrivacyConfig)


def load_anpr_config(path: str | Path) -> AnprConfig:
    """Load and validate one ``config/anpr.yaml`` file.

    Raises :class:`FileNotFoundError` for a missing file and pydantic's
    ``ValidationError`` (with field path) for invalid content.
    """
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if raw is None:
        raise ValueError(f"{config_path}: file is empty")
    if not isinstance(raw, dict):
        raise ValueError(f"{config_path}: top level must be a mapping")
    if "anpr" not in raw:
        raise ValueError(f"{config_path}: missing required 'anpr' section")
    section = raw["anpr"]
    if not isinstance(section, dict):
        raise ValueError(f"{config_path}: 'anpr' must be a mapping")
    return AnprConfig.model_validate(section)


def default_anpr_config_path() -> Path:
    """Repository-root default path for the shipped configuration."""
    return Path(__file__).resolve().parents[3] / "config" / "anpr.yaml"
