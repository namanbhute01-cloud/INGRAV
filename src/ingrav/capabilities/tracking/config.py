"""Validated local-tracker settings loaded from ``tracker_cfg`` YAML.

The configuration is deliberately small.  Values are expressed in **sampled
frames** for the track buffer because the live worker runs at ``sample_fps``
(5 fps by default), not video frame rate: a 25-30 fps default would keep a
track alive for a fraction of the intended wall-clock window.

Nothing here invents production thresholds.  The shipped values are
conservative starting points that must be re-measured on site footage.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

import yaml

TrackerKind = Literal["iou", "kalman_iou"]

_ALLOWED_KEYS = frozenset(
    {
        "kind",
        "iou_threshold",
        "low_iou_threshold",
        "high_conf",
        "new_track_threshold",
        "track_buffer_frames",
        "max_age_s",
        "process_noise",
    }
)


class TrackerConfigError(ValueError):
    """Raised when ``tracker_cfg`` is missing, empty or invalid."""


@dataclass(frozen=True, slots=True)
class TrackingSettings:
    """Settings for one camera-local tracker."""

    kind: TrackerKind = "kalman_iou"
    iou_threshold: float = 0.30
    low_iou_threshold: float = 0.20
    high_conf: float = 0.50
    new_track_threshold: float = 0.0
    track_buffer_frames: int = 15
    max_age_s: float = 120.0
    process_noise: float = 0.05

    def __post_init__(self) -> None:
        if self.kind not in ("iou", "kalman_iou"):
            raise TrackerConfigError(f"unknown tracker kind: {self.kind!r}")
        if not 0.0 < self.iou_threshold <= 1.0:
            raise TrackerConfigError("iou_threshold must be in (0, 1]")
        if not 0.0 < self.low_iou_threshold <= self.iou_threshold:
            raise TrackerConfigError("low_iou_threshold must be in (0, iou_threshold]")
        if not 0.0 < self.high_conf <= 1.0:
            raise TrackerConfigError("high_conf must be in (0, 1]")
        if not 0.0 <= self.new_track_threshold <= 1.0:
            raise TrackerConfigError("new_track_threshold must be in [0, 1]")
        if self.track_buffer_frames < 1:
            raise TrackerConfigError("track_buffer_frames must be >= 1")
        if self.max_age_s <= 0.0:
            raise TrackerConfigError("max_age_s must be > 0")
        if not 1e-6 <= self.process_noise <= 10.0:
            raise TrackerConfigError("process_noise must be in [1e-6, 10]")


def _number(raw: Mapping[str, object], key: str, default: float, *, source: str) -> float:
    value = raw.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TrackerConfigError(f"{source}: {key} must be a number")
    return float(value)


def _positive_int(raw: Mapping[str, object], key: str, default: int, *, source: str) -> int:
    value = raw.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int):
        raise TrackerConfigError(f"{source}: {key} must be an integer")
    return value


def parse_tracking_settings(raw: object, *, source: str = "<memory>") -> TrackingSettings:
    """Validate an already-parsed mapping."""
    if not isinstance(raw, Mapping):
        raise TrackerConfigError(f"{source}: tracker config must be a mapping")
    unknown = sorted(set(raw) - _ALLOWED_KEYS)
    if unknown:
        raise TrackerConfigError(f"{source}: unknown tracker keys: {', '.join(unknown)}")
    kind_raw = raw.get("kind", "kalman_iou")
    if not isinstance(kind_raw, str) or kind_raw not in ("iou", "kalman_iou"):
        raise TrackerConfigError(f"{source}: kind must be 'iou' or 'kalman_iou'")
    try:
        return TrackingSettings(
            kind=cast(TrackerKind, kind_raw),
            iou_threshold=_number(raw, "iou_threshold", 0.30, source=source),
            low_iou_threshold=_number(raw, "low_iou_threshold", 0.20, source=source),
            high_conf=_number(raw, "high_conf", 0.50, source=source),
            new_track_threshold=_number(raw, "new_track_threshold", 0.0, source=source),
            track_buffer_frames=_positive_int(raw, "track_buffer_frames", 15, source=source),
            max_age_s=_number(raw, "max_age_s", 120.0, source=source),
            process_noise=_number(raw, "process_noise", 0.05, source=source),
        )
    except TrackerConfigError:
        raise
    except (TypeError, ValueError) as exc:
        raise TrackerConfigError(f"{source}: invalid tracker value: {exc}") from exc


def load_tracking_settings(path: str | Path) -> TrackingSettings:
    """Load ``tracker_cfg``; an empty or malformed file is a configuration error."""
    config_path = Path(path)
    try:
        text = config_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise TrackerConfigError(f"cannot read tracker config {config_path}: {exc}") from exc
    if not text.strip():
        raise TrackerConfigError(f"tracker config is empty: {config_path}")
    try:
        raw = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise TrackerConfigError(f"invalid YAML in tracker config {config_path}: {exc}") from exc
    return parse_tracking_settings(raw, source=str(config_path))
