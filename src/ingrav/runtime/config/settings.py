"""YAML configuration models and loader with ``${ENV}`` substitution.

Validation failures are reported as :class:`ConfigError` with the file, field
path and a safe message.  Values (which may contain credentials) are never
echoed back in error text.
"""

from __future__ import annotations

import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, TypeVar
from urllib.parse import urlsplit, urlunsplit
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from ingrav.runtime.anpr_config import AnprConfig, load_anpr_config
from ingrav.runtime.model_registry import ModelRegistry, registry_path_for
from ingrav.runtime.roi import ROIConfig

_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")
_ModelT = TypeVar("_ModelT", bound=BaseModel)


class ConfigError(Exception):
    """Configuration could not be read, substituted or validated."""


class WebConfig(BaseModel):
    """HTTP server and preview settings."""

    model_config = ConfigDict(extra="forbid")

    host: str = Field(default="0.0.0.0", min_length=1)
    port: int = Field(default=8010, ge=1, le=65535)
    preview_fps: int = Field(default=10, ge=1, le=30)
    preview_width: int = Field(default=960, ge=160, le=3840)


class LoggingConfig(BaseModel):
    """Logging output settings."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    json_output: bool = Field(default=True, alias="json")


class AppConfig(BaseModel):
    """Contents of ``config/app.yaml``."""

    model_config = ConfigDict(extra="forbid")

    timezone: str = "Asia/Kolkata"
    data_dir: Path = Path("./data")
    web: WebConfig = Field(default_factory=WebConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)

    @field_validator("data_dir", mode="before")
    @classmethod
    def _non_empty_data_dir(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            raise ValueError("data_dir must not be empty")
        return value

    @field_validator("timezone")
    @classmethod
    def _known_timezone(cls, value: str) -> str:
        try:
            ZoneInfo(value)
        except (ZoneInfoNotFoundError, ValueError) as exc:
            raise ValueError(f"unknown timezone {value!r}") from exc
        return value


def mask_source(value: str | int | None) -> str:
    """Return a log-safe representation of a camera source.

    Usernames and passwords embedded in a URL are replaced with ``***``.
    """
    if value is None:
        return "<unset>"
    if isinstance(value, int):
        return str(value)
    if "://" not in value:
        return value
    try:
        parts = urlsplit(value)
        if parts.scheme not in {"rtsp", "rtsps", "http", "https"}:
            return value
        host = parts.hostname or ""
        if ":" in host:
            host = f"[{host}]"
        if parts.port is not None:
            host = f"{host}:{parts.port}"
        if parts.username is None and parts.password is None:
            return urlunsplit((parts.scheme, host, parts.path, parts.query, parts.fragment))
        host = f"***:***@{host}" if parts.password is not None else f"***@{host}"
        return urlunsplit((parts.scheme, host, parts.path, parts.query, parts.fragment))
    except ValueError:
        return "<invalid-url>"


class SourceConfig(BaseModel):
    """Camera source definition."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["rtsp", "file", "webcam", "image_dir", "url", "push"]
    url: str | int | None = None
    rtsp_transport: Literal["tcp", "udp"] = "tcp"
    stall_timeout_s: float = Field(default=5.0, gt=0)
    loop: bool = True
    pace: Literal["realtime", "max"] = "realtime"
    start_time: datetime | None = None

    @field_validator("url")
    @classmethod
    def _url_not_blank(cls, value: str | int | None) -> str | int | None:
        if isinstance(value, str) and not value.strip():
            raise ValueError("source.url must not be blank")
        return value

    @field_validator("start_time")
    @classmethod
    def _utc_start_time(cls, value: datetime | None) -> datetime | None:
        if value is None:
            return None
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)

    @model_validator(mode="after")
    def _source_requirements(self) -> SourceConfig:
        if self.type == "rtsp":
            if not isinstance(self.url, str):
                raise ValueError("rtsp source requires source.url")
            if not self.url.lower().startswith(("rtsp://", "rtsps://")):
                raise ValueError("rtsp source.url must start with rtsp:// or rtsps://")
        elif self.type == "file":
            if not isinstance(self.url, str) or not self.url.strip():
                raise ValueError("file source requires a path or URL in source.url")
        elif self.type == "image_dir":
            if not isinstance(self.url, str) or not self.url.strip():
                raise ValueError("image_dir source requires a directory in source.url")
        elif self.type == "url":
            if not isinstance(self.url, str) or "://" not in self.url:
                raise ValueError("url source requires an http/rtmp/udp/srt URL")
        elif self.type == "push":
            if self.url is not None:
                raise ValueError("push source receives frames in-process and takes no url")
        elif self.type == "webcam":
            if self.url is None:
                raise ValueError("webcam source requires an integer index in source.url")
            if isinstance(self.url, str):
                if not (self.url.isdigit() or self.url.startswith("/dev/video")):
                    raise ValueError("webcam source.url must be an integer index or /dev/videoN")
            elif self.url < 0:
                raise ValueError("webcam source.url index must be >= 0")
        # push sources receive frames in-process; no URL is required.
        return self

    @property
    def masked_source(self) -> str:
        """Log-safe source description."""
        return mask_source(self.url)


class DetectorConfig(BaseModel):
    """Detector/tracker settings; class names are resolved against model.names."""

    model_config = ConfigDict(extra="forbid")

    backend: Literal["none", "mirage", "yolo", "fake"] = Field(
        default="none",
        description="Live detection backend; config/cameras.yaml defaults to Mirage",
    )
    model: str = Field(default="models/yolo26n.pt", min_length=1)
    device: str = Field(default="auto", min_length=1)
    tracker_cfg: str = Field(default="config/bytetrack_v01.yaml", min_length=1)
    classes: list[str] = Field(default_factory=lambda: ["truck"], min_length=1)
    conf: float = Field(default=0.35, gt=0.0, lt=1.0)
    imgsz_min: int = Field(default=320, ge=32)
    imgsz_max: int = Field(default=960, ge=32)

    @field_validator("classes", mode="before")
    @classmethod
    def _split_classes(cls, value: object) -> object:
        if isinstance(value, str):
            return [part.strip() for part in value.split(",") if part.strip()]
        return value

    @field_validator("classes")
    @classmethod
    def _clean_classes(cls, value: list[str]) -> list[str]:
        cleaned = [name.strip() for name in value]
        if any(not name for name in cleaned):
            raise ValueError("class names must not be blank")
        if len(set(cleaned)) != len(cleaned):
            raise ValueError("class names must be unique")
        return cleaned

    @model_validator(mode="after")
    def _valid_imgsz_bounds(self) -> DetectorConfig:
        if self.imgsz_min % 32 or self.imgsz_max % 32:
            raise ValueError("imgsz_min and imgsz_max must be multiples of 32")
        if self.imgsz_min > self.imgsz_max:
            raise ValueError("imgsz_min must be <= imgsz_max")
        return self


class MotionGateConfig(BaseModel):
    """Cheap frame-difference gate for idle periods."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    min_area_pct: float = Field(default=0.5, gt=0.0, le=100.0)
    keepalive_s: float = Field(default=2.0, ge=0.0)


class SamplingConfig(BaseModel):
    """Frame sampling settings."""

    model_config = ConfigDict(extra="forbid")

    sample_fps: float = Field(default=5.0, ge=1.0, le=15.0)
    motion_gate: MotionGateConfig = Field(default_factory=MotionGateConfig)


class EventsConfig(BaseModel):
    """Confirmation, exit, merge and evidence thresholds."""

    model_config = ConfigDict(extra="forbid")

    confirm_hits: int = Field(default=3, ge=1)
    confirm_window: int = Field(default=5, ge=1)
    confirm_timeout_s: float = Field(default=2.0, gt=0)
    exit_frames: int = Field(default=3, ge=1)
    lost_timeout_s: float = Field(default=3.0, gt=0)
    merge_window_s: float = Field(default=3.0, ge=0)
    merge_iou: float = Field(default=0.3, ge=0.0, le=1.0)
    min_box_px: int = Field(default=40, ge=0)
    lap_ref: float = Field(default=100.0, gt=0)
    best_box_in_ref: float = Field(default=0.6, gt=0.0, le=1.0)
    evidence_crop_margin_pct: float = Field(default=0.10, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _valid_windows(self) -> EventsConfig:
        if self.confirm_hits > self.confirm_window:
            raise ValueError("confirm_hits must be <= confirm_window")
        return self


class PlateConfig(BaseModel):
    """Plate stage switch; implementation arrives in S5."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False


class CameraConfig(BaseModel):
    """One camera's source, detector, sampling, event and default ROI settings."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z][A-Za-z0-9_-]*$")
    name: str = Field(min_length=1)
    source: SourceConfig
    detector: DetectorConfig = Field(default_factory=DetectorConfig)
    sampling: SamplingConfig = Field(default_factory=SamplingConfig)
    events: EventsConfig = Field(default_factory=EventsConfig)
    default_roi: ROIConfig
    plate: PlateConfig = Field(default_factory=PlateConfig)


class CamerasConfig(BaseModel):
    """Contents of ``config/cameras.yaml``."""

    model_config = ConfigDict(extra="forbid")

    cameras: list[CameraConfig] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique_ids(self) -> CamerasConfig:
        ids = [camera.id for camera in self.cameras]
        duplicates = sorted({camera_id for camera_id in ids if ids.count(camera_id) > 1})
        if duplicates:
            raise ValueError(f"duplicate camera id(s): {', '.join(duplicates)}")
        return self

    def by_id(self, camera_id: str) -> CameraConfig:
        """Return a camera by id or raise ``KeyError``."""
        for camera in self.cameras:
            if camera.id == camera_id:
                return camera
        raise KeyError(f"unknown camera id: {camera_id}")


def _read_yaml(path: Path) -> dict[str, Any]:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"cannot read configuration file {path}: {exc.strerror or exc}") from exc
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        mark = getattr(exc, "problem_mark", None)
        problem = getattr(exc, "problem", None)
        where = f" at line {mark.line + 1}, column {mark.column + 1}" if mark is not None else ""
        detail = f": {problem}" if problem else ""
        raise ConfigError(f"invalid YAML in {path}{where}{detail}") from exc
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigError(f"invalid configuration in {path}: top level must be a mapping")
    return data


def _path_for(parent: str, key: object) -> str:
    key_text = str(key)
    return f"{parent}.{key_text}" if parent else key_text


def _substitute_env(value: Any, path: str = "") -> Any:
    if isinstance(value, str):

        def replace(match: re.Match[str]) -> str:
            name = match.group(1)
            default = match.group(2)
            if name in os.environ:
                return os.environ[name]
            if default is not None:
                return default
            location = path or "<root>"
            raise ConfigError(
                f"environment variable {name!r} is not set (referenced at {location})"
            )

        return _ENV_PATTERN.sub(replace, value)
    if isinstance(value, dict):
        return {key: _substitute_env(item, _path_for(path, key)) for key, item in value.items()}
    if isinstance(value, list):
        prefix = path or "<root>"
        return [_substitute_env(item, f"{prefix}[{index}]") for index, item in enumerate(value)]
    return value


def _validate_model(model_type: type[_ModelT], data: object, path: Path) -> _ModelT:
    try:
        return model_type.model_validate(data)
    except ValidationError as exc:
        lines: list[str] = []
        for error in exc.errors(include_url=False):
            location = ".".join(str(part) for part in error["loc"]) or "<root>"
            lines.append(f"  - {location}: {error['msg']}")
        details = "\n".join(lines)
        raise ConfigError(f"invalid configuration in {path}:\n{details}") from exc


def load_app_config(path: Path) -> AppConfig:
    """Load and validate ``app.yaml``."""
    raw = _read_yaml(path)
    return _validate_model(AppConfig, _substitute_env(raw), path)


def _apply_model_selection(cameras: CamerasConfig, config_path: Path) -> CamerasConfig:
    """Resolve ``DETECTION_MODEL=<registry id>`` from the editable ``.env``.

    A legacy weights path in ``DETECTION_MODEL`` keeps the old behaviour.  If
    a registry exists and the value looks like an id, an unknown id is a
    configuration error naming the variable, never a silent fallback.
    """
    selection = os.environ.get("DETECTION_MODEL", "").strip()
    registry_file = registry_path_for(config_path)
    if not selection or not registry_file.is_file():
        return cameras
    registry = ModelRegistry.load(registry_file)
    entry = registry.resolve(selection)
    if entry is None:
        return cameras
    if os.environ.get("DETECTION_BACKEND", "").strip().lower() == "none":
        return cameras
    env_classes = os.environ.get("DETECTION_CLASSES")
    env_conf = os.environ.get("DETECTION_CONF")
    env_imgsz = os.environ.get("DETECTION_IMGSZ")
    env_device = os.environ.get("DETECTION_DEVICE")
    updated: list[CameraConfig] = []
    for camera in cameras.cameras:
        detector = camera.detector
        env_class_list = (
            [part.strip() for part in env_classes.split(",") if part.strip()]
            if env_classes is not None and env_classes.strip()
            else []
        )
        classes = env_class_list or list(entry.classes_or_prompts) or detector.classes
        if env_conf is not None and env_conf.strip():
            conf = float(env_conf)
        elif entry.conf is not None:
            conf = entry.conf
        else:
            conf = detector.conf
        imgsz_max = entry.imgsz_max or entry.imgsz or detector.imgsz_max
        imgsz_min = entry.imgsz_min or detector.imgsz_min
        if entry.imgsz is not None and entry.imgsz_max is None and entry.imgsz_min is None:
            imgsz_max = entry.imgsz
            imgsz_min = min(imgsz_min, entry.imgsz)
        if env_imgsz is not None and env_imgsz.strip():
            value = int(env_imgsz)
            imgsz_max = value
            imgsz_min = min(imgsz_min, value)
        if imgsz_min > imgsz_max:
            imgsz_min = imgsz_max
        device = (
            env_device.strip()
            if env_device is not None and env_device.strip()
            else entry.device or detector.device
        )
        new_detector = detector.model_copy(
            update={
                "backend": entry.backend,
                "model": entry.weights or detector.model,
                "classes": classes,
                "conf": conf,
                "imgsz_min": imgsz_min,
                "imgsz_max": imgsz_max,
                "device": device,
            }
        )
        updated.append(camera.model_copy(update={"detector": new_detector}))
    return CamerasConfig(cameras=updated)


def load_cameras_config(path: Path) -> CamerasConfig:
    """Load, substitute and validate ``cameras.yaml`` then apply model selection."""
    raw = _read_yaml(path)
    config = _validate_model(CamerasConfig, _substitute_env(raw), path)
    return _apply_model_selection(config, path)


def load_configs(config_dir: Path) -> tuple[AppConfig, CamerasConfig]:
    """Load both configuration files from a directory."""
    return (
        load_app_config(config_dir / "app.yaml"),
        load_cameras_config(config_dir / "cameras.yaml"),
    )


def load_configs_with_anpr(config_dir: Path) -> tuple[AppConfig, CamerasConfig, AnprConfig]:
    """Load the application, camera and ANPR configuration from a directory."""
    app_config = load_app_config(config_dir / "app.yaml")
    cameras_config = load_cameras_config(config_dir / "cameras.yaml")
    anpr_config = load_anpr_config(config_dir / "anpr.yaml")
    return app_config, cameras_config, anpr_config
