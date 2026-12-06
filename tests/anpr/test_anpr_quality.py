"""A-04: quality metrics and the quality gate."""

from __future__ import annotations

import numpy as np
import pytest

from anpr_core.quality.gate import (
    QualityThresholds,
    default_thresholds,
    evaluate,
    gate_crop,
)
from anpr_core.quality.metrics import (
    PlateMetrics,
    laplacian_variance,
    mean_brightness,
    measure_plate,
    to_gray,
)


def _checkerboard(width: int = 120, height: int = 30) -> np.ndarray:
    y, x = np.indices((height, width))
    gray = ((x + y) % 2 * 255).astype(np.uint8)
    return np.repeat(gray[:, :, None], 3, axis=2)


def _flat(value: int, width: int = 120, height: int = 30) -> np.ndarray:
    return np.full((height, width, 3), value, dtype=np.uint8)


def test_metrics_shape_and_values() -> None:
    image = _checkerboard(120, 30)
    metrics = measure_plate(image)
    assert metrics.width_px == 120
    assert metrics.height_px == 30
    assert metrics.aspect == pytest.approx(4.0)
    assert metrics.brightness == pytest.approx(127.5)
    assert metrics.sharpness > 0
    assert to_gray(image).shape == (30, 120)
    assert mean_brightness(image) == pytest.approx(127.5)
    assert laplacian_variance(image) == pytest.approx(metrics.sharpness)


def test_flat_and_tiny_images_have_zero_sharpness() -> None:
    assert laplacian_variance(_flat(128)) == 0.0
    tiny = _flat(128, width=2, height=2)
    assert laplacian_variance(tiny) == 0.0


def test_metrics_reject_bad_images() -> None:
    with pytest.raises(ValueError, match="H, W, 3"):
        measure_plate(np.zeros((10, 10), dtype=np.uint8))
    with pytest.raises(ValueError, match="uint8"):
        measure_plate(np.zeros((10, 10, 3), dtype=np.float32))
    with pytest.raises(ValueError, match="dimensions"):
        measure_plate(np.zeros((0, 10, 3), dtype=np.uint8))


@pytest.mark.parametrize(
    ("metrics", "reasons", "passed"),
    [
        (PlateMetrics(80, 18, 40.0, 40.0, 1.5), (), True),
        (PlateMetrics(80, 18, 40.0, 220.0, 6.5), (), True),
        (PlateMetrics(79, 18, 40.0, 128.0, 4.0), ("too_small",), False),
        (PlateMetrics(80, 17, 40.0, 128.0, 4.0), ("too_small",), False),
        (PlateMetrics(80, 18, 39.9, 128.0, 4.0), ("blurry",), False),
        (PlateMetrics(80, 18, 40.0, 39.9, 4.0), ("dark",), False),
        (PlateMetrics(80, 18, 40.0, 220.1, 4.0), ("bright",), False),
        (PlateMetrics(80, 18, 40.0, 128.0, 1.49), ("aspect",), False),
        (PlateMetrics(80, 18, 40.0, 128.0, 6.51), ("aspect",), False),
        (PlateMetrics(10, 5, 0.0, 0.0, 2.0), ("too_small", "blurry", "dark"), False),
    ],
)
def test_gate_boundaries(metrics: PlateMetrics, reasons: tuple[str, ...], passed: bool) -> None:
    quality = evaluate(metrics, default_thresholds())
    assert quality.passed is passed
    assert quality.reasons == reasons
    assert quality.width_px == metrics.width_px
    assert quality.height_px == metrics.height_px


def test_gate_crop_accepts_sharp_mid_brightness_plate() -> None:
    quality = gate_crop(_checkerboard(), default_thresholds())
    assert quality.passed
    assert quality.reasons == ()


def test_gate_crop_rejects_flat_crop_as_blurry() -> None:
    quality = gate_crop(_flat(128), default_thresholds())
    assert not quality.passed
    assert "blurry" in quality.reasons


def test_plate_metrics_and_threshold_invariants() -> None:
    with pytest.raises(ValueError, match="dimensions"):
        PlateMetrics(-1, 10, 1.0, 128.0, 1.0)
    with pytest.raises(ValueError, match="sharpness"):
        PlateMetrics(10, 10, -1.0, 128.0, 1.0)
    with pytest.raises(ValueError, match="brightness"):
        PlateMetrics(10, 10, 1.0, 300.0, 1.0)
    with pytest.raises(ValueError, match="aspect"):
        PlateMetrics(10, 10, 1.0, 128.0, -1.0)

    with pytest.raises(ValueError, match="dimensions"):
        QualityThresholds(min_width_px=0)
    with pytest.raises(ValueError, match="sharpness"):
        QualityThresholds(min_sharpness=-1)
    with pytest.raises(ValueError, match="brightness range"):
        QualityThresholds(min_brightness=200, max_brightness=100)
    with pytest.raises(ValueError, match="aspect range"):
        QualityThresholds(min_aspect=0, max_aspect=6.5)
