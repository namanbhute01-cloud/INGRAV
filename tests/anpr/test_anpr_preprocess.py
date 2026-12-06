"""A-12: margin crop, deskew, two-line split, resize and CLAHE."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from anpr_core.preprocess.plate import (
    PreprocessConfig,
    PreprocessResult,
    apply_clahe,
    crop_with_margin,
    estimate_skew_angle,
    preprocess_plate,
    resize_for_ocr,
    rotate,
    split_two_line,
)


def _plate(lines: int = 1, width: int = 320, height: int = 80) -> np.ndarray:
    image = np.full((height, width, 3), 235, dtype=np.uint8)
    if lines == 1:
        cv2.putText(
            image,
            "MH12AB1234",
            (8, int(height * 0.70)),
            cv2.FONT_HERSHEY_SIMPLEX,
            height / 55.0,
            (20, 20, 20),
            max(1, height // 25),
            cv2.LINE_AA,
        )
    else:
        cv2.putText(
            image,
            "MH12",
            (8, int(height * 0.42)),
            cv2.FONT_HERSHEY_SIMPLEX,
            height / 70.0,
            (20, 20, 20),
            max(1, height // 30),
            cv2.LINE_AA,
        )
        cv2.putText(
            image,
            "AB1234",
            (8, int(height * 0.90)),
            cv2.FONT_HERSHEY_SIMPLEX,
            height / 70.0,
            (20, 20, 20),
            max(1, height // 30),
            cv2.LINE_AA,
        )
    return image


@pytest.mark.parametrize("tilt", [-10.0, -6.0, -3.0, 0.0, 3.0, 6.0, 10.0])
def test_skew_angle_recovery(tilt: float) -> None:
    rotated = rotate(_plate(), tilt)
    estimated = estimate_skew_angle(rotated, max_angle=12.0, step=0.5)
    assert estimated == pytest.approx(-tilt, abs=1.0)


def test_preprocess_deskews_and_reports_angle() -> None:
    result = preprocess_plate(rotate(_plate(), 8.0))
    assert result.angle == pytest.approx(-8.0, abs=1.0)
    assert len(result.crops) == 1
    assert result.crops[0].shape[0] == 48
    assert result.crops[0].dtype == np.uint8


def test_two_line_plate_is_split_and_concatenated_by_caller() -> None:
    image = _plate(lines=2, width=240, height=120)
    assert image.shape[1] / image.shape[0] < 2.8
    parts = split_two_line(image)
    assert parts is not None
    top, bottom = parts
    assert top.shape[0] + bottom.shape[0] == image.shape[0]
    assert 30 <= top.shape[0] <= 90

    result = preprocess_plate(image)
    assert result.two_line
    assert len(result.crops) == 2
    assert all(crop.shape[0] <= 48 for crop in result.crops)


def test_single_line_is_not_split() -> None:
    image = _plate(width=320, height=80)
    assert image.shape[1] / image.shape[0] >= 2.8
    assert split_two_line(image) is None
    result = preprocess_plate(image)
    assert not result.two_line
    assert len(result.crops) == 1


def test_resize_keeps_aspect_and_caps_width() -> None:
    image = np.zeros((80, 640, 3), dtype=np.uint8)
    resized = resize_for_ocr(image, target_height=48, max_width=320)
    assert resized.shape == (40, 320, 3)
    assert resized.dtype == np.uint8

    tall = np.zeros((40, 40, 3), dtype=np.uint8)
    assert resize_for_ocr(tall, target_height=48, max_width=320).shape == (48, 48, 3)
    assert resize_for_ocr(tall, target_height=1, max_width=320).shape[0] == 1
    with pytest.raises(ValueError, match="must be >= 1"):
        resize_for_ocr(tall, target_height=0, max_width=10)


def test_clahe_changes_contrast_but_preserves_shape() -> None:
    low_contrast = np.full((40, 100, 3), 128, dtype=np.uint8)
    low_contrast[:, 50:] = 132
    enhanced = apply_clahe(low_contrast, clip_limit=2.0, grid=8)
    assert enhanced.shape == low_contrast.shape
    assert enhanced.dtype == np.uint8
    assert not np.array_equal(enhanced, low_contrast)
    with pytest.raises(ValueError, match="clip_limit"):
        apply_clahe(low_contrast, clip_limit=0)
    with pytest.raises(ValueError, match="grid"):
        apply_clahe(low_contrast, grid=0)


def test_crop_with_margin_and_clamping() -> None:
    image = np.arange(100 * 100 * 3, dtype=np.uint32).reshape(100, 100, 3).astype(np.uint8)
    crop = crop_with_margin(image, (20, 30, 50, 60), 0.1)
    assert crop.shape == (36, 36, 3)  # 30 + 3 px margin each side
    assert np.array_equal(crop, image[27:63, 17:53])

    edge = crop_with_margin(image, (0, 0, 10, 10), 0.5)
    assert edge.shape == (15, 15, 3)
    with pytest.raises(ValueError, match="x0 < x1"):
        crop_with_margin(image, (10, 0, 10, 10))
    with pytest.raises(ValueError, match="margin_pct"):
        crop_with_margin(image, (1, 1, 5, 5), 0.6)


def test_blank_and_tiny_images_are_safe() -> None:
    black = np.zeros((40, 120, 3), dtype=np.uint8)
    white = np.full((40, 120, 3), 255, dtype=np.uint8)
    tiny = np.zeros((2, 2, 3), dtype=np.uint8)
    assert estimate_skew_angle(black) == 0.0
    assert estimate_skew_angle(white) == 0.0
    assert estimate_skew_angle(tiny) == 0.0
    assert split_two_line(tiny) is None
    assert preprocess_plate(black).crops
    assert preprocess_plate(tiny).crops


def test_preprocess_image_validation() -> None:
    for bad in (
        np.zeros((10, 10), dtype=np.uint8),
        np.zeros((10, 10, 3), dtype=np.float32),
        np.zeros((0, 10, 3), dtype=np.uint8),
    ):
        with pytest.raises(ValueError):
            estimate_skew_angle(bad)
        with pytest.raises(ValueError):
            preprocess_plate(bad)
    with pytest.raises(ValueError, match="max_angle"):
        estimate_skew_angle(_plate(), max_angle=0)
    with pytest.raises(ValueError, match="step"):
        estimate_skew_angle(_plate(), step=0)
    with pytest.raises(ValueError, match="finite"):
        rotate(_plate(), float("nan"))


def test_preprocess_config_and_result_validation() -> None:
    with pytest.raises(ValueError, match="skew limits"):
        PreprocessConfig(min_skew_deg=10, max_skew_deg=5)
    with pytest.raises(ValueError, match="two_line_aspect"):
        PreprocessConfig(two_line_aspect=1.0)
    with pytest.raises(ValueError, match="target_height"):
        PreprocessConfig(target_height=4)
    with pytest.raises(ValueError, match="max_width"):
        PreprocessConfig(target_height=48, max_width=10)
    with pytest.raises(ValueError, match="clahe_clip"):
        PreprocessConfig(clahe_clip=0)
    with pytest.raises(ValueError, match="clahe_grid"):
        PreprocessConfig(clahe_grid=0)
    with pytest.raises(ValueError, match="margin_pct"):
        PreprocessConfig(margin_pct=-0.1)

    with pytest.raises(ValueError, match="at least one crop"):
        PreprocessResult(crops=(), angle=0.0, two_line=False, clahe=False)
    with pytest.raises(ValueError, match="must not be empty"):
        PreprocessResult(
            crops=(np.zeros((0, 10, 3), dtype=np.uint8),),
            angle=0.0,
            two_line=False,
            clahe=False,
        )


def test_clahe_option_in_preprocess() -> None:
    plain = preprocess_plate(_plate(), PreprocessConfig(clahe=False))
    enhanced = preprocess_plate(_plate(), PreprocessConfig(clahe=True))
    assert not plain.clahe
    assert enhanced.clahe
    assert enhanced.crops[0].shape == plain.crops[0].shape
