"""Typed configuration for INGRAV.

The implementation lives in :mod:`ingrav.runtime.config.settings`.  Keeping the
package boundary lets source, validation and environment helpers grow without
turning one module into a second application.
"""

from __future__ import annotations

from ingrav.runtime.config.settings import (
    AppConfig,
    CameraConfig,
    CamerasConfig,
    DetectorConfig,
    EventsConfig,
    LoggingConfig,
    MotionGateConfig,
    MultiCameraConfig,
    PlateConfig,
    SamplingConfig,
    SourceConfig,
    WebConfig,
    load_app_config,
    load_cameras_config,
    load_configs,
    load_configs_with_anpr,
    mask_source,
)
from ingrav.runtime.config.sources import read_yaml
from ingrav.runtime.config.validate import ConfigError, substitute_env, validate_model

__all__ = [
    "AppConfig",
    "CameraConfig",
    "CamerasConfig",
    "ConfigError",
    "DetectorConfig",
    "EventsConfig",
    "LoggingConfig",
    "MotionGateConfig",
    "MultiCameraConfig",
    "PlateConfig",
    "SamplingConfig",
    "SourceConfig",
    "WebConfig",
    "load_app_config",
    "load_cameras_config",
    "load_configs",
    "load_configs_with_anpr",
    "mask_source",
    "read_yaml",
    "substitute_env",
    "validate_model",
]
