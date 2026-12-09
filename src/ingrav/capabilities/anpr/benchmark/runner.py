"""Replay identical crops and frames through every ANPR candidate.

The runner never compares backends on different inputs.  It decodes each image
once, stores the BGR array, and replays the same crop through each OCR case and
the same frame through each detector case.  Accuracy is only reported when the
labels carry ground truth; the report itself says whether the labels are
representative.
"""

from __future__ import annotations

import json
import logging
import platform as platform_module
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from ingrav.capabilities.anpr.benchmark.accuracy import (
    AccuracyAccumulator,
    DetectionReport,
    TextMetrics,
    VoteAccumulator,
    VoteMetrics,
    match_boxes,
    normalise_read,
)
from ingrav.capabilities.anpr.benchmark.labels import PlateLabel, load_labels, resolve_label_file
from ingrav.capabilities.anpr.benchmark.performance import (
    LatencyStats,
    cpu_cores_mean,
    cpu_seconds,
    hardware_summary,
    peak_rss_mb,
    rss_mb,
)
from ingrav.capabilities.anpr.detect.base import PlateDetector
from ingrav.capabilities.anpr.ocr.base import PlateOcr
from ingrav.capabilities.anpr.preprocess.plate import (
    PreprocessConfig,
    crop_with_margin,
    preprocess_plate,
)
from ingrav.capabilities.anpr.search.region import SearchPolicy, clip_region_box, search_region
from ingrav.contracts.types import PRect

LOGGER = logging.getLogger(__name__)

FrameImage = NDArray[np.uint8]


@dataclass(frozen=True, slots=True)
class PlateSample:
    """One decoded image plus its label and OCR crop."""

    label: PlateLabel
    image: FrameImage
    path: Path
    crop_box: PRect
    is_frame: bool

    def __post_init__(self) -> None:
        image = self.image
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(f"benchmark image must be (H, W, 3), got {image.shape}")
        if image.dtype != np.uint8:
            raise ValueError(f"benchmark image must be uint8, got {image.dtype}")
        height, width = image.shape[:2]
        box = self.crop_box
        if box.x0 < 0 or box.y0 < 0 or box.x1 > width or box.y1 > height:
            raise ValueError(f"crop box {box} lies outside {self.path.name} ({width}x{height})")
        if self.is_frame != self.label.is_frame:
            raise ValueError("PlateSample.is_frame must match the label")


@dataclass(frozen=True, slots=True)
class OcrCase:
    """One OCR backend plus its preprocessing configuration."""

    name: str
    ocr: PlateOcr
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("OCR case name must not be empty")


@dataclass(frozen=True, slots=True)
class DetectorCase:
    """One plate detector plus its search-region policy."""

    name: str
    detector: PlateDetector
    policy: SearchPolicy = field(default_factory=SearchPolicy)

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("detector case name must not be empty")


@dataclass(frozen=True, slots=True)
class TooSmallReport:
    """Share of labelled passes whose best crop is below the width gate."""

    threshold_px: int
    labelled: int
    too_small: int

    def __post_init__(self) -> None:
        if self.threshold_px < 1:
            raise ValueError("threshold_px must be >= 1")
        if self.labelled < 0 or self.too_small < 0 or self.too_small > self.labelled:
            raise ValueError("invalid too-small counters")

    @property
    def share(self) -> float | None:
        return self.too_small / self.labelled if self.labelled else None

    def as_dict(self) -> dict[str, float | int | None]:
        return {
            "threshold_px": self.threshold_px,
            "labelled": self.labelled,
            "too_small": self.too_small,
            "share": round(self.share, 4) if self.share is not None else None,
        }


@dataclass(frozen=True, slots=True)
class OcrRun:
    """Everything measured for one OCR case."""

    case: str
    backend: str
    info: dict[str, object] | None
    cold_start_s: float
    preprocess_latency: LatencyStats
    ocr_latency: LatencyStats
    accuracy: TextMetrics
    post_vote: VoteMetrics | None
    too_small: TooSmallReport
    load_rss_mb: float | None
    peak_rss_mb: float | None
    cpu_cores_mean: float | None
    errors: tuple[str, ...] = ()
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None and not self.errors

    def as_dict(self) -> dict[str, Any]:
        return {
            "case": self.case,
            "backend": self.backend,
            "ok": self.ok,
            "error": self.error,
            "errors": list(self.errors),
            "info": self.info,
            "cold_start_s": round(self.cold_start_s, 3),
            "latency": {
                "preprocess": self.preprocess_latency.as_dict(),
                "ocr": self.ocr_latency.as_dict(),
            },
            "accuracy": self.accuracy.as_dict(),
            "post_vote": self.post_vote.as_dict() if self.post_vote else None,
            "too_small": self.too_small.as_dict(),
            "load_rss_mb": round(self.load_rss_mb, 1) if self.load_rss_mb is not None else None,
            "peak_rss_mb": round(self.peak_rss_mb, 1) if self.peak_rss_mb is not None else None,
            "cpu_cores_mean": (
                round(self.cpu_cores_mean, 2) if self.cpu_cores_mean is not None else None
            ),
        }


@dataclass(frozen=True, slots=True)
class DetectorRun:
    """Everything measured for one detector case."""

    case: str
    backend: str
    info: dict[str, object] | None
    cold_start_s: float
    latency: LatencyStats
    detection: DetectionReport
    samples: int
    skipped: int
    load_rss_mb: float | None
    peak_rss_mb: float | None
    cpu_cores_mean: float | None
    errors: tuple[str, ...] = ()
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None and not self.errors

    def as_dict(self) -> dict[str, Any]:
        return {
            "case": self.case,
            "backend": self.backend,
            "ok": self.ok,
            "error": self.error,
            "errors": list(self.errors),
            "info": self.info,
            "cold_start_s": round(self.cold_start_s, 3),
            "latency": self.latency.as_dict(),
            "detection": self.detection.as_dict(),
            "samples": self.samples,
            "skipped": self.skipped,
            "load_rss_mb": round(self.load_rss_mb, 1) if self.load_rss_mb is not None else None,
            "peak_rss_mb": round(self.peak_rss_mb, 1) if self.peak_rss_mb is not None else None,
            "cpu_cores_mean": (
                round(self.cpu_cores_mean, 2) if self.cpu_cores_mean is not None else None
            ),
        }


@dataclass(frozen=True, slots=True)
class AnprBenchmarkReport:
    """Complete Module 02 benchmark output."""

    created_at: str
    platform: str
    hardware: dict[str, Any]
    image_root: str
    labels_path: str
    samples: int
    crops: int
    frames: int
    min_width_px: int
    iou_threshold: float
    ocr_runs: tuple[OcrRun, ...]
    detector_runs: tuple[DetectorRun, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "module": "ingrav.capabilities.anpr",
            "created_at": self.created_at,
            "platform": self.platform,
            "hardware": self.hardware,
            "image_root": self.image_root,
            "labels": self.labels_path,
            "samples": self.samples,
            "crops": self.crops,
            "frames": self.frames,
            "min_width_px": self.min_width_px,
            "iou_threshold": self.iou_threshold,
            "ocr_cases": [run.as_dict() for run in self.ocr_runs],
            "detector_cases": [run.as_dict() for run in self.detector_runs],
        }

    def write_json(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.as_dict(), indent=2) + "\n", encoding="utf-8")
        return target

    def write_markdown(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.to_markdown(), encoding="utf-8")
        return target

    def to_markdown(self) -> str:
        """Render a compact Markdown report."""
        hardware = self.hardware
        lines = [
            "# Module 02 ANPR benchmark",
            "",
            f"Generated: {self.created_at}",
            "",
            f"- Platform: `{self.platform}`",
            f"- CPU: {hardware.get('processor') or 'unknown'} "
            f"({hardware.get('cpu_count_physical') or '?'} physical / "
            f"{hardware.get('cpu_count_logical') or '?'} logical cores)",
            f"- RAM: {hardware.get('ram_total_gb') or '?'} GB",
            f"- Python: {hardware.get('python')}",
            f"- Images: `{self.image_root}` "
            f"({self.crops} text-crop sample(s), {self.frames} detector sample(s))",
            f"- Labels: `{self.labels_path}`",
            f"- Legible width gate: {self.min_width_px} px; "
            f"detection IoU threshold: {self.iou_threshold}",
            "",
            "> Accuracy values are per-crop or post-vote results on the supplied labels. "
            "They become a deployment claim only when the labels come from representative "
            "owner footage; otherwise treat them as plumbing/qualitative evidence.",
            "",
            "> An em dash (—) in a text-accuracy column means no evaluated row carried a "
            "plate-text label; latency and resource numbers for that case are still valid.",
            "",
        ]
        if self.ocr_runs:
            lines.extend(
                [
                    "## OCR cases",
                    "",
                    "| Case | Samples | Exact | CER | Post-vote exact | too_small | "
                    "Preprocess p50/p95 (ms) | OCR p50/p95 (ms) | Cold start (s) | "
                    "RSS (MB) | CPU cores |",
                    "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for run in self.ocr_runs:
                post_vote = (
                    _ratio(run.post_vote.exact_match_rate) if run.post_vote is not None else "—"
                )
                too_small = _ratio(run.too_small.share)
                exact = _ratio(run.accuracy.exact_match_rate) if run.accuracy.samples else "—"
                cer = f"{run.accuracy.cer:.3f}" if run.accuracy.samples else "—"
                lines.append(
                    f"| {run.case} | {run.accuracy.samples} | "
                    f"{exact} | {cer} | "
                    f"{post_vote} | {too_small} | "
                    f"{run.preprocess_latency.p50_ms:.1f}/{run.preprocess_latency.p95_ms:.1f} | "
                    f"{run.ocr_latency.p50_ms:.1f}/{run.ocr_latency.p95_ms:.1f} | "
                    f"{run.cold_start_s:.2f} | {_optional(run.load_rss_mb, 0)} | "
                    f"{_optional(run.cpu_cores_mean, 2)} |"
                )
        if self.detector_runs:
            lines.extend(
                [
                    "",
                    "## Detector cases",
                    "",
                    "| Case | Frames | Legible | Detected | Recall | Predictions | "
                    "Precision | p50/p95 (ms) | Cold start (s) | RSS (MB) | CPU cores |",
                    "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for detector_run in self.detector_runs:
                detection = detector_run.detection
                lines.append(
                    f"| {detector_run.case} | {detector_run.samples} | {detection.legible} | "
                    f"{detection.detected} | {_ratio(detection.recall)} | "
                    f"{detection.predictions} | {_ratio(detection.precision)} | "
                    f"{detector_run.latency.p50_ms:.1f}/{detector_run.latency.p95_ms:.1f} | "
                    f"{detector_run.cold_start_s:.2f} | "
                    f"{_optional(detector_run.load_rss_mb, 0)} | "
                    f"{_optional(detector_run.cpu_cores_mean, 2)} |"
                )
        if self.ocr_runs or self.detector_runs:
            lines.extend(["", "## Configurations", ""])
            for run in self.ocr_runs:
                lines.append(f"- OCR `{run.case}`: {_case_info(run.info)}")
            for detector_run in self.detector_runs:
                lines.append(f"- Detector `{detector_run.case}`: {_case_info(detector_run.info)}")

        failures: list[tuple[str, str | None, tuple[str, ...]]] = [
            (run.case, run.error, run.errors) for run in self.ocr_runs if run.error or run.errors
        ]
        failures.extend(
            (run.case, run.error, run.errors)
            for run in self.detector_runs
            if run.error or run.errors
        )
        if failures:
            lines.extend(["", "## Errors", ""])
            for case_name, error, error_messages in failures:
                if error:
                    lines.append(f"- `{case_name}` failed to load: {error}")
                for message in error_messages:
                    lines.append(f"- `{case_name}`: {message}")

        lines.extend(
            [
                "",
                "Latency covers only the named stage; image decode, label parsing and "
                "coordinate mapping are excluded. RSS is process-wide: measure one backend "
                "per process when memory is the metric. `too_small` is a camera/ROI-placement "
                "signal, not an OCR failure. Near-match plates are never merged by the "
                "benchmark.",
                "",
            ]
        )
        return "\n".join(lines)


def _ratio(value: float | None) -> str:
    return "—" if value is None else f"{value:.3f}"


def _optional(value: float | None, digits: int) -> str:
    return "—" if value is None else f"{value:.{digits}f}"


def _case_info(info: dict[str, object] | None) -> str:
    if not info:
        return "no backend info"
    parts = [
        f"{key}={info[key]}"
        for key in ("kind", "model", "runtime_version", "device")
        if key in info and info[key] is not None
    ]
    return ", ".join(parts) or "no backend info"


def load_plate_samples(
    image_root: str | Path,
    labels_path: str | Path,
) -> tuple[PlateSample, ...]:
    """Decode every labelled image once, relative to ``image_root``."""
    root = Path(image_root).expanduser()
    if not root.is_dir():
        raise NotADirectoryError(f"image root not found: {root}")
    labels = load_labels(labels_path)
    samples: list[PlateSample] = []
    for label in labels:
        path = resolve_label_file(root, label)
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"cannot decode benchmark image: {path}")
        frame = np.asarray(image, dtype=np.uint8)
        height, width = frame.shape[:2]
        if label.plate_box is not None:
            box = label.plate_box
            if box.x1 > width or box.y1 > height:
                raise ValueError(
                    f"{path.name}: plate_box {box} lies outside the {width}x{height} frame"
                )
            crop_box = box
            is_frame = True
        else:
            crop_box = PRect(0, 0, width, height)
            is_frame = False
        samples.append(
            PlateSample(
                label=label,
                image=frame,
                path=path,
                crop_box=crop_box,
                is_frame=is_frame,
            )
        )
    return tuple(samples)


def benchmark_ocr(
    case: OcrCase,
    samples: Sequence[PlateSample],
    *,
    min_width_px: int = 80,
) -> OcrRun:
    """Measure one OCR case on the already-decoded crops."""
    if min_width_px < 1:
        raise ValueError("min_width_px must be >= 1")
    if not samples:
        raise ValueError("at least one sample is required")

    started = time.perf_counter()
    try:
        case.ocr.load()
    except Exception as exc:
        LOGGER.error("OCR case %s failed to load: %s", case.name, exc)
        return OcrRun(
            case=case.name,
            backend=case.ocr.name,
            info=None,
            cold_start_s=time.perf_counter() - started,
            preprocess_latency=LatencyStats.from_samples([]),
            ocr_latency=LatencyStats.from_samples([]),
            accuracy=TextMetrics(0, 0, 0, 0),
            post_vote=None,
            too_small=TooSmallReport(min_width_px, 0, 0),
            load_rss_mb=rss_mb(),
            peak_rss_mb=peak_rss_mb(),
            cpu_cores_mean=None,
            error=str(exc),
        )
    cold_start_s = time.perf_counter() - started
    load_rss = rss_mb()

    accuracy = AccuracyAccumulator()
    votes = VoteAccumulator()
    preprocess_latencies: list[float] = []
    ocr_latencies: list[float] = []
    too_small = 0
    labelled = 0
    errors: list[str] = []

    cpu_start = cpu_seconds()
    wall_start = time.perf_counter()
    for sample in samples:
        expected = sample.label.text_expected
        width = sample.label.measured_width() or round(sample.crop_box.w)
        if expected:
            labelled += 1
            if width < min_width_px:
                too_small += 1

        raw = ""
        confidence = 0.0
        try:
            crop = (
                crop_with_margin(
                    sample.image,
                    (
                        sample.crop_box.x0,
                        sample.crop_box.y0,
                        sample.crop_box.x1,
                        sample.crop_box.y1,
                    ),
                    case.preprocess.margin_pct,
                )
                if sample.is_frame
                else sample.image[
                    sample.crop_box.y0 : sample.crop_box.y1,
                    sample.crop_box.x0 : sample.crop_box.x1,
                ]
            )
            preprocess_started = time.perf_counter()
            prepared = preprocess_plate(crop, case.preprocess)
            preprocess_latencies.append((time.perf_counter() - preprocess_started) * 1000.0)

            ocr_started = time.perf_counter()
            results = []
            try:
                results = [case.ocr.recognize(part) for part in prepared.crops]
            finally:
                ocr_latencies.append((time.perf_counter() - ocr_started) * 1000.0)
            if results:
                raw = "".join(result.text for result in results)
                confidence = min(result.confidence for result in results)
        except Exception as exc:
            errors.append(f"{sample.path.name}: {exc}")
            LOGGER.warning("OCR case %s failed on %s: %s", case.name, sample.path.name, exc)

        actual = normalise_read(raw)
        # A negative label means "no readable plate"; it is excluded from
        # plate-text accuracy but still counts against detector precision.
        if expected:
            accuracy.add(expected, actual)
            if sample.label.vehicle_id:
                votes.add(sample.label.vehicle_id, expected, actual, confidence)

    wall_elapsed = time.perf_counter() - wall_start
    cpu_end = cpu_seconds()
    return OcrRun(
        case=case.name,
        backend=case.ocr.name,
        info=dict(case.ocr.info),
        cold_start_s=cold_start_s,
        preprocess_latency=LatencyStats.from_samples(preprocess_latencies),
        ocr_latency=LatencyStats.from_samples(ocr_latencies),
        accuracy=accuracy.report(),
        post_vote=votes.report(),
        too_small=TooSmallReport(min_width_px, labelled, too_small),
        load_rss_mb=load_rss,
        peak_rss_mb=peak_rss_mb(),
        cpu_cores_mean=cpu_cores_mean(cpu_start, cpu_end, wall_elapsed),
        errors=tuple(errors),
    )


def benchmark_detector(
    case: DetectorCase,
    samples: Sequence[PlateSample],
    *,
    min_width_px: int = 80,
    iou_threshold: float = 0.5,
) -> DetectorRun:
    """Measure one detector case on labelled full frames."""
    if min_width_px < 1:
        raise ValueError("min_width_px must be >= 1")
    if not 0.0 < iou_threshold <= 1.0:
        raise ValueError("iou_threshold must be in (0, 1]")

    selected = [
        sample
        for sample in samples
        if sample.label.plate_box is not None or sample.label.is_negative
    ]
    selected_count = len(selected)
    skipped = len(samples) - selected_count
    started = time.perf_counter()
    try:
        case.detector.load()
    except Exception as exc:
        LOGGER.error("detector case %s failed to load: %s", case.name, exc)
        return DetectorRun(
            case=case.name,
            backend=case.detector.name,
            info=None,
            cold_start_s=time.perf_counter() - started,
            latency=LatencyStats.from_samples([]),
            detection=DetectionReport(0, 0, 0, 0),
            samples=selected_count,
            skipped=skipped,
            load_rss_mb=rss_mb(),
            peak_rss_mb=peak_rss_mb(),
            cpu_cores_mean=None,
            error=str(exc),
        )
    cold_start_s = time.perf_counter() - started
    load_rss = rss_mb()

    latencies: list[float] = []
    errors: list[str] = []
    legible = 0
    detected = 0
    predictions = 0
    true_positives = 0

    cpu_start = cpu_seconds()
    wall_start = time.perf_counter()
    for sample in selected:
        label = sample.label
        height, width = sample.image.shape[:2]
        frame_rect = PRect(0, 0, width, height)
        vehicle_box = label.vehicle_box or frame_rect
        width_px = label.measured_width() or 0
        is_legible = bool(label.text_expected) and width_px >= min_width_px
        if is_legible:
            legible += 1
        boxes: list[PRect] = []
        try:
            region = search_region(
                vehicle_box,
                padded_roi=frame_rect,
                frame_w=width,
                frame_h=height,
                policy=case.policy,
            )
            if region is not None:
                detect_started = time.perf_counter()
                raw = case.detector.detect(region.crop(sample.image), imgsz=region.imgsz)
                latencies.append((time.perf_counter() - detect_started) * 1000.0)
                for detection in raw:
                    frame_box = clip_region_box(
                        detection.box,
                        region,
                        frame_w=width,
                        frame_h=height,
                    )
                    if frame_box is not None:
                        boxes.append(frame_box)
        except Exception as exc:
            errors.append(f"{sample.path.name}: {exc}")
            LOGGER.warning("detector case %s failed on %s: %s", case.name, sample.path.name, exc)

        matches = match_boxes(
            boxes,
            (label.plate_box,) if label.plate_box is not None else (),
            iou_threshold=iou_threshold,
        )
        predictions += len(boxes)
        true_positives += len(matches)
        if is_legible and matches:
            detected += 1

    wall_elapsed = time.perf_counter() - wall_start
    cpu_end = cpu_seconds()
    return DetectorRun(
        case=case.name,
        backend=case.detector.name,
        info=dict(case.detector.info),
        cold_start_s=cold_start_s,
        latency=LatencyStats.from_samples(latencies),
        detection=DetectionReport(
            legible=legible,
            detected=detected,
            predictions=predictions,
            true_positives=min(true_positives, predictions),
        ),
        samples=selected_count,
        skipped=skipped,
        load_rss_mb=load_rss,
        peak_rss_mb=peak_rss_mb(),
        cpu_cores_mean=cpu_cores_mean(cpu_start, cpu_end, wall_elapsed),
        errors=tuple(errors),
    )


def run_benchmark(
    samples: Sequence[PlateSample],
    *,
    ocr_cases: Sequence[OcrCase] = (),
    detector_cases: Sequence[DetectorCase] = (),
    image_root: str | Path = "",
    labels_path: str | Path = "",
    min_width_px: int = 80,
    iou_threshold: float = 0.5,
) -> AnprBenchmarkReport:
    """Replay identical samples through every supplied case and build a report."""
    if not samples:
        raise ValueError("at least one sample is required")
    if not ocr_cases and not detector_cases:
        raise ValueError("at least one OCR or detector case is required")
    if iou_threshold <= 0 or iou_threshold > 1:
        raise ValueError("iou_threshold must be in (0, 1]")

    ocr_runs: list[OcrRun] = []
    for case in ocr_cases:
        try:
            ocr_runs.append(benchmark_ocr(case, samples, min_width_px=min_width_px))
        finally:
            try:
                case.ocr.unload()
            except Exception as exc:
                LOGGER.warning("OCR case %s failed to unload: %s", case.name, exc)

    detector_runs: list[DetectorRun] = []
    for detector_case in detector_cases:
        try:
            detector_runs.append(
                benchmark_detector(
                    detector_case,
                    samples,
                    min_width_px=min_width_px,
                    iou_threshold=iou_threshold,
                )
            )
        finally:
            try:
                detector_case.detector.unload()
            except Exception as exc:
                LOGGER.warning("detector case %s failed to unload: %s", detector_case.name, exc)

    ocr_only = sum(
        1 for sample in samples if sample.label.text_expected and sample.label.plate_box is None
    )
    return AnprBenchmarkReport(
        created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        platform=platform_module.platform(),
        hardware=hardware_summary(),
        image_root=str(image_root),
        labels_path=str(labels_path),
        samples=len(samples),
        crops=ocr_only,
        frames=len(samples) - ocr_only,
        min_width_px=min_width_px,
        iou_threshold=iou_threshold,
        ocr_runs=tuple(ocr_runs),
        detector_runs=tuple(detector_runs),
    )
