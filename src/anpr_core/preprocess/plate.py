"""Plate-crop preprocessing for OCR.

The steps follow architecture §9.6: margin crop (done by the pipeline from the
full frame), deskew when the estimated angle reaches 2°, optional two-line
split, resize to the OCR height and optional CLAHE.  Every function validates
its input and never mutates the caller's array.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import cv2
import numpy as np
from numpy.typing import NDArray

_NDArray = NDArray[np.uint8]


@dataclass(frozen=True, slots=True)
class PreprocessConfig:
    """Operator-tunable preprocessing parameters."""

    min_skew_deg: float = 2.0
    max_skew_deg: float = 12.0
    skew_step_deg: float = 0.5
    two_line_aspect: float = 2.8
    target_height: int = 48
    max_width: int = 320
    clahe: bool = False
    clahe_clip: float = 2.0
    clahe_grid: int = 8
    margin_pct: float = 0.08

    def __post_init__(self) -> None:
        if not 0.0 <= self.min_skew_deg <= self.max_skew_deg <= 45.0:
            raise ValueError("skew limits must satisfy 0 <= min <= max <= 45")
        if not 0.1 <= self.skew_step_deg <= 5.0:
            raise ValueError("skew_step_deg must be in [0.1, 5]")
        if self.two_line_aspect <= 1.0:
            raise ValueError("two_line_aspect must be > 1")
        if self.target_height < 8:
            raise ValueError("target_height must be >= 8")
        if self.max_width < self.target_height:
            raise ValueError("max_width must be >= target_height")
        if self.clahe_clip <= 0:
            raise ValueError("clahe_clip must be > 0")
        if self.clahe_grid < 1:
            raise ValueError("clahe_grid must be >= 1")
        if not 0.0 <= self.margin_pct <= 0.5:
            raise ValueError("margin_pct must be in [0, 0.5]")


@dataclass(frozen=True, slots=True)
class PreprocessResult:
    """The crop(s) handed to OCR plus the decisions that produced them."""

    crops: tuple[_NDArray, ...]
    angle: float
    two_line: bool
    clahe: bool

    def __post_init__(self) -> None:
        if not self.crops:
            raise ValueError("preprocess result must contain at least one crop")
        if any(crop.size == 0 for crop in self.crops):
            raise ValueError("preprocess crops must not be empty")


def _validate(image_bgr: _NDArray) -> None:
    if image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise ValueError(f"image must be (H, W, 3), got {image_bgr.shape}")
    if image_bgr.dtype != np.uint8:
        raise ValueError(f"image must be uint8, got {image_bgr.dtype}")
    if image_bgr.shape[0] <= 0 or image_bgr.shape[1] <= 0:
        raise ValueError("image dimensions must be > 0")


def crop_with_margin(
    image_bgr: _NDArray, box: tuple[int, int, int, int], margin_pct: float = 0.08
) -> _NDArray:
    """Crop ``(x0, y0, x1, y1)`` plus a relative margin, clamped to the image."""
    _validate(image_bgr)
    if not 0.0 <= margin_pct <= 0.5:
        raise ValueError("margin_pct must be in [0, 0.5]")
    x0, y0, x1, y1 = box
    if not x0 < x1 or not y0 < y1:
        raise ValueError("crop box must have x0 < x1 and y0 < y1")
    pad_x = round((x1 - x0) * margin_pct)
    pad_y = round((y1 - y0) * margin_pct)
    height, width = image_bgr.shape[:2]
    left = max(0, x0 - pad_x)
    top = max(0, y0 - pad_y)
    right = min(width, x1 + pad_x)
    bottom = min(height, y1 + pad_y)
    if right <= left or bottom <= top:
        raise ValueError("crop box does not overlap the image")
    return image_bgr[top:bottom, left:right]


def apply_clahe(image_bgr: _NDArray, *, clip_limit: float = 2.0, grid: int = 8) -> _NDArray:
    """Apply CLAHE to luminance in LAB space; colour is preserved."""
    _validate(image_bgr)
    if clip_limit <= 0:
        raise ValueError("clip_limit must be > 0")
    if grid < 1:
        raise ValueError("grid must be >= 1")
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    lightness, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(grid, grid))
    enhanced = clahe.apply(lightness)
    merged = cv2.merge((enhanced, a_channel, b_channel))
    return cast(_NDArray, cv2.cvtColor(merged, cv2.COLOR_LAB2BGR))


def rotate(image_bgr: _NDArray, angle_deg: float) -> _NDArray:
    """Rotate about the centre with edge replication, keeping the same size."""
    _validate(image_bgr)
    if not np.isfinite(angle_deg):
        raise ValueError("angle must be finite")
    height, width = image_bgr.shape[:2]
    centre = ((width - 1) / 2.0, (height - 1) / 2.0)
    matrix = cv2.getRotationMatrix2D(centre, angle_deg, 1.0)
    return cast(
        _NDArray,
        cv2.warpAffine(
            image_bgr,
            matrix,
            (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        ),
    )


def _ink_mask(image_bgr: _NDArray) -> _NDArray:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return cast(_NDArray, mask)


def estimate_skew_angle(
    image_bgr: _NDArray,
    *,
    max_angle: float = 12.0,
    step: float = 0.5,
) -> float:
    """Estimate the rotation that makes plate text horizontal.

    The score is the variance of the row projection of the ink mask: a
    horizontal line of text concentrates ink into a few rows.  The search is
    bounded to ``[-max_angle, max_angle]``; blank or saturated crops return 0.
    """
    _validate(image_bgr)
    if not 0.0 < max_angle <= 45.0:
        raise ValueError("max_angle must be in (0, 45]")
    if not 0.1 <= step <= 5.0:
        raise ValueError("step must be in [0.1, 5]")
    height, width = image_bgr.shape[:2]
    if height < 8 or width < 16:
        return 0.0

    mask = _ink_mask(image_bgr)
    border = max(1, round(0.03 * min(height, width)))
    if height > 2 * border and width > 2 * border:
        mask = mask[border : height - border, border : width - border]
    if mask.size == 0:
        return 0.0
    fraction = float(np.count_nonzero(mask)) / float(mask.size)
    if fraction < 0.005 or fraction > 0.60:
        return 0.0

    local_h, local_w = mask.shape
    centre = ((local_w - 1) / 2.0, (local_h - 1) / 2.0)
    best_angle = 0.0
    best_score = -1.0
    for angle in np.arange(-max_angle, max_angle + step * 0.5, step):
        matrix = cv2.getRotationMatrix2D(centre, float(angle), 1.0)
        rotated = cv2.warpAffine(
            mask,
            matrix,
            (local_w, local_h),
            flags=cv2.INTER_NEAREST,
            borderValue=0,
        )
        rows = rotated.sum(axis=1, dtype=np.float64)
        score = float(np.var(rows))
        if score > best_score:
            best_score = score
            best_angle = float(angle)
    return round(best_angle, 2)


def _row_projection_valley(image_bgr: _NDArray) -> int | None:
    mask = _ink_mask(image_bgr)
    rows = mask.sum(axis=1, dtype=np.float64)
    height = rows.shape[0]
    low = max(1, round(0.30 * height))
    high = min(height - 2, round(0.70 * height))
    if high <= low:
        return None
    index = int(np.argmin(rows[low:high])) + low
    if index <= 1 or index >= height - 2:
        return None
    return int(index)


def split_two_line(
    image_bgr: _NDArray, *, two_line_aspect: float = 2.8
) -> tuple[_NDArray, _NDArray] | None:
    """Split a two-line plate at the projection valley near the midline."""
    _validate(image_bgr)
    height, width = image_bgr.shape[:2]
    if height < 8 or width <= 0:
        return None
    if width / height >= two_line_aspect:
        return None
    split = _row_projection_valley(image_bgr)
    if split is None:
        split = height // 2
    if split < 3 or height - split < 3:
        return None
    top = image_bgr[:split]
    bottom = image_bgr[split:]
    if top.size == 0 or bottom.size == 0:
        return None
    return top, bottom


def resize_for_ocr(
    image_bgr: _NDArray,
    *,
    target_height: int = 48,
    max_width: int = 320,
) -> _NDArray:
    """Resize to ``target_height`` keeping aspect, then cap the width."""
    _validate(image_bgr)
    if target_height < 1 or max_width < 1:
        raise ValueError("target_height and max_width must be >= 1")
    height, width = image_bgr.shape[:2]
    scale = target_height / float(height)
    if width * scale > max_width:
        scale = max_width / float(width)
    new_width = max(1, round(width * scale))
    new_height = max(1, round(height * scale))
    if new_width == width and new_height == height:
        return image_bgr
    interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    return cast(
        _NDArray,
        cv2.resize(image_bgr, (new_width, new_height), interpolation=interpolation),
    )


def preprocess_plate(
    image_bgr: _NDArray,
    config: PreprocessConfig | None = None,
) -> PreprocessResult:
    """Run the full §9.6 preprocessing chain on one plate crop."""
    active = config or PreprocessConfig()
    _validate(image_bgr)

    angle = estimate_skew_angle(
        image_bgr,
        max_angle=active.max_skew_deg,
        step=active.skew_step_deg,
    )
    deskewed = image_bgr
    if abs(angle) >= active.min_skew_deg:
        deskewed = rotate(image_bgr, angle)

    contrast = deskewed
    if active.clahe:
        contrast = apply_clahe(deskewed, clip_limit=active.clahe_clip, grid=active.clahe_grid)

    height, width = contrast.shape[:2]
    two_line = width / float(height) < active.two_line_aspect
    parts: tuple[_NDArray, ...]
    if two_line:
        split = split_two_line(contrast, two_line_aspect=active.two_line_aspect)
        parts = split if split is not None else (contrast,)
    else:
        parts = (contrast,)

    crops = tuple(
        resize_for_ocr(
            part,
            target_height=active.target_height,
            max_width=active.max_width,
        )
        for part in parts
    )
    return PreprocessResult(
        crops=crops,
        angle=angle,
        two_line=len(crops) == 2,
        clahe=active.clahe,
    )
