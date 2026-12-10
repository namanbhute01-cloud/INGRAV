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
    ConfigError,
    DetectorConfig,
    EventsConfig,
    LoggingConfig,
    MotionGateConfig,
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

__all__ = [
    "AppConfig",
    "CameraConfig",
    "CamerasConfig",
    "ConfigError",
    "DetectorConfig",
    "EventsConfig",
    "LoggingConfig",
    "MotionGateConfig",
    "PlateConfig",
    "SamplingConfig",
    "SourceConfig",
    "WebConfig",
    "load_app_config",
    "load_cameras_config",
    "load_configs",
    "load_configs_with_anpr",
    "mask_source",
]
