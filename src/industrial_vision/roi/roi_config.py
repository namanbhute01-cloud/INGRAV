"""ROI configuration value object and validation.

ROI coordinates are always normalised to the frame.  Pixel conversion happens
only in the ROI processor for the current frame.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from industrial_vision.core.geometry import normalised_to_pixels
from industrial_vision.core.types import NRect, PRect


class ROIConfig(BaseModel):
    """A validated axis-aligned trigger zone plus its trigger parameters.

    Validation rules (architecture section 4.2):
    ``0 <= x < 1``, ``0 <= y < 1``, ``x + w <= 1``, ``y + h <= 1`` and
    ``w, h >= 0.05``.  Exit thresholds must not exceed enter thresholds.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    x: float = Field(ge=0.0, lt=1.0, description="Normalised left edge")
    y: float = Field(ge=0.0, lt=1.0, description="Normalised top edge")
    w: float = Field(ge=0.05, le=1.0, description="Normalised width")
    h: float = Field(ge=0.05, le=1.0, description="Normalised height")
    pad_pct: float = Field(
        default=0.15,
        ge=0.0,
        le=1.0,
        description="Inference-crop padding as a fraction of the zone size",
    )
    enter_box_overlap: float = Field(
        default=0.10,
        ge=0.0,
        le=1.0,
        description="Enter when this fraction of the vehicle box is inside the zone",
    )
    enter_zone_cover: float = Field(
        default=0.25,
        ge=0.0,
        le=1.0,
        description="Enter when this fraction of the zone is covered by the vehicle",
    )
    exit_box_overlap: float = Field(
        default=0.02,
        ge=0.0,
        le=1.0,
        description="Exit requires box_in at or below this value",
    )
    exit_zone_cover: float = Field(
        default=0.02,
        ge=0.0,
        le=1.0,
        description="Exit also requires zone_cov at or below this value",
    )
    enabled: bool = Field(default=True, description="Whether detection is armed")
    shape: Literal["rect"] = Field(default="rect", description="Reserved for future polygons")

    @model_validator(mode="after")
    def _validate_geometry_and_hysteresis(self) -> ROIConfig:
        tolerance = 1e-9
        if self.x + self.w > 1.0 + tolerance:
            raise ValueError("x + w must be <= 1")
        if self.y + self.h > 1.0 + tolerance:
            raise ValueError("y + h must be <= 1")
        if self.exit_box_overlap > self.enter_box_overlap:
            raise ValueError("exit_box_overlap must be <= enter_box_overlap")
        if self.exit_zone_cover > self.enter_zone_cover:
            raise ValueError("exit_zone_cover must be <= enter_zone_cover")
        return self

    @property
    def nrect(self) -> NRect:
        """The zone as a normalised rectangle."""
        return NRect(x=self.x, y=self.y, w=self.w, h=self.h)

    def to_pixels(self, frame_w: int, frame_h: int) -> PRect:
        """Convert the zone to integer pixels for a frame size."""
        return normalised_to_pixels(self.nrect, frame_w, frame_h)

    @classmethod
    def from_nrect(cls, rect: NRect, **kwargs: Any) -> ROIConfig:
        """Build a config from a normalised rectangle plus optional parameters."""
        return cls(x=rect.x, y=rect.y, w=rect.w, h=rect.h, **kwargs)
