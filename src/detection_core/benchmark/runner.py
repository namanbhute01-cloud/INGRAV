"""Benchmark runner: identical frames and crops for every backend.

The runner never compares detectors on different inputs.  It samples frames
once, stores them in memory, and replays the exact same BGR array and ROI crop
through each backend.  Accuracy is optional: when annotations are supplied the
runner reports precision, recall, F1 and mean IoU per scenario.
"""

from __future__ import annotations

import json
import logging
import platform as platform_module
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, cast

import cv2
import numpy as np
import psutil

from detection_core.benchmark.accuracy import (
    AccuracyAccumulator,
    AccuracyReport,
    GroundTruth,
    parse_ground_truth,
)
from detection_core.benchmark.performance import (
    LatencyStats,
    cpu_seconds,
    peak_rss_mb,
    rss_mb,
)
from detection_core.detection.base import BackendInfo, DetectionBackend
from detection_core.roi import crop_frame, map_detections_to_frame
from detection_core.types import DetectionResult, FrameImage, ROIConfig, ensure_bgr
from detection_core.video import SourceKind, VideoSourceError, open_source
from industrial_vision.core.geometry import choose_imgsz

LOGGER = logging.getLogger(__name__)

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass(frozen=True, slots=True)
class BenchmarkSample:
    """One frame replayed through every backend."""

    scenario: str
    label: str
    image: FrameImage
    roi: ROIConfig | None = None
    ground_truths: tuple[GroundTruth, ...] = ()
    media_time_s: float | None = None

    def __post_init__(self) -> None:
        if not self.scenario.strip():
            raise ValueError("sample scenario must not be empty")
        if not self.label.strip():
            raise ValueError("sample label must not be empty")
        ensure_bgr(self.image)


@dataclass(frozen=True, slots=True)
class ImageAnnotation:
    """Optional scenario metadata for one image file."""

    scenario: str | None = None
    roi: ROIConfig | None = None
    objects: tuple[GroundTruth, ...] = ()


@dataclass(frozen=True, slots=True)
class ScenarioStats:
    """Per-scenario latency and accuracy for one backend."""

    scenario: str
    frames: int
    detections: int
    latency: LatencyStats
    accuracy: AccuracyReport | None
    class_counts: dict[str, int] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        """JSON-friendly representation."""
        return {
            "scenario": self.scenario,
            "frames": self.frames,
            "detections": self.detections,
            "class_counts": self.class_counts,
            "latency": self.latency.as_dict(),
            "accuracy": self.accuracy.as_dict() if self.accuracy else None,
        }


@dataclass(frozen=True, slots=True)
class BackendRun:
    """Everything measured for one backend in one benchmark run."""

    backend: str
    info: BackendInfo | None
    cold_start_s: float
    first_inference_ms: float | None
    latency: LatencyStats
    load_rss_mb: float | None
    peak_rss_mb: float | None
    cpu_cores_mean: float | None
    accuracy: AccuracyReport | None
    scenarios: tuple[ScenarioStats, ...] = ()
    errors: tuple[str, ...] = ()
    error: str | None = None

    @property
    def ok(self) -> bool:
        """True when the backend loaded and no per-frame error occurred."""
        return self.error is None and not self.errors

    def as_dict(self) -> dict[str, Any]:
        """JSON-friendly representation."""
        return {
            "backend": self.backend,
            "ok": self.ok,
            "error": self.error,
            "errors": list(self.errors),
            "info": {
                "name": self.info.name,
                "model": self.info.model,
                "device": self.info.device,
                "classes": list(self.info.classes),
                "extra": self.info.extra,
            }
            if self.info
            else None,
            "cold_start_s": round(self.cold_start_s, 3),
            "first_inference_ms": (
                round(self.first_inference_ms, 2) if self.first_inference_ms is not None else None
            ),
            "latency": self.latency.as_dict(),
            "load_rss_mb": round(self.load_rss_mb, 1) if self.load_rss_mb is not None else None,
            "peak_rss_mb": round(self.peak_rss_mb, 1) if self.peak_rss_mb is not None else None,
            "cpu_cores_mean": (
                round(self.cpu_cores_mean, 2) if self.cpu_cores_mean is not None else None
            ),
            "accuracy": self.accuracy.as_dict() if self.accuracy else None,
            "scenarios": [scenario.as_dict() for scenario in self.scenarios],
        }


@dataclass(frozen=True, slots=True)
class BenchmarkReport:
    """Complete benchmark output for every backend."""

    created_at: str
    platform: str
    hardware: dict[str, Any]
    roi: dict[str, float]
    samples: int
    scenarios: tuple[str, ...]
    backends: tuple[BackendRun, ...]

    def as_dict(self) -> dict[str, Any]:
        """JSON-friendly representation."""
        return {
            "module": "detection_core",
            "created_at": self.created_at,
            "platform": self.platform,
            "hardware": self.hardware,
            "roi": self.roi,
            "samples": self.samples,
            "scenarios": list(self.scenarios),
            "backends": [backend.as_dict() for backend in self.backends],
        }

    def write_json(self, path: str | Path) -> Path:
        """Write the full report as JSON and return the path."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.as_dict(), indent=2) + "\n", encoding="utf-8")
        return target

    def write_markdown(self, path: str | Path) -> Path:
        """Write the human-readable report and return the path."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.to_markdown(), encoding="utf-8")
        return target

    def to_markdown(self) -> str:
        """Render a compact Markdown report suitable for ``docs/BENCHMARKS.md``."""
        hardware = self.hardware
        lines = [
            "# Module 01 detection benchmark",
            "",
            f"Generated: {self.created_at}",
            "",
            f"- Platform: `{self.platform}`",
            f"- CPU: {hardware.get('processor') or 'unknown'} "
            f"({hardware.get('cpu_count_physical') or '?'} physical / "
            f"{hardware.get('cpu_count_logical') or '?'} logical cores)",
            f"- RAM: {hardware.get('ram_total_gb') or '?'} GB",
            f"- Python: {hardware.get('python')}",
            f"- Samples: {self.samples} across {len(self.scenarios)} scenario(s)",
            f"- ROI: `{self.roi}`",
            "",
            "## Summary",
            "",
            "| Backend | Cold start (s) | First inference (ms) | p50 (ms) | p95 (ms) | "
            "Mean FPS | RSS load (MB) | Peak RSS (MB) | CPU cores | Precision | Recall | F1 | mIoU |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for backend in self.backends:
            if backend.error:
                lines.append(
                    f"| {backend.backend} | — | — | — | — | — | — | — | — | — | — | — | — |"
                )
                continue
            accuracy = backend.accuracy
            first = (
                f"{backend.first_inference_ms:.1f}"
                if backend.first_inference_ms is not None
                else "—"
            )
            lines.append(
                "| {name} | {cold:.2f} | {first} | {p50:.1f} | {p95:.1f} | {fps:.2f} | "
                "{rss} | {peak} | {cpu} | {precision} | {recall} | {f1} | {miou} |".format(
                    name=backend.backend,
                    cold=backend.cold_start_s,
                    first=first,
                    p50=backend.latency.p50_ms,
                    p95=backend.latency.p95_ms,
                    fps=backend.latency.fps,
                    rss="—" if backend.load_rss_mb is None else f"{backend.load_rss_mb:.0f}",
                    peak="—" if backend.peak_rss_mb is None else f"{backend.peak_rss_mb:.0f}",
                    cpu=(
                        "—" if backend.cpu_cores_mean is None else f"{backend.cpu_cores_mean:.2f}"
                    ),
                    precision=f"{accuracy.precision:.3f}" if accuracy else "—",
                    recall=f"{accuracy.recall:.3f}" if accuracy else "—",
                    f1=f"{accuracy.f1:.3f}" if accuracy else "—",
                    miou=f"{accuracy.mean_iou:.3f}" if accuracy else "—",
                )
            )

        scenario_rows = [
            (backend, scenario)
            for backend in self.backends
            for scenario in backend.scenarios
            if scenario.accuracy is not None
        ]
        detection_rows = [
            (backend, scenario)
            for backend in self.backends
            for scenario in backend.scenarios
            if scenario.frames > 0
        ]
        if detection_rows:
            lines.extend(
                [
                    "",
                    "## Per-scenario detections",
                    "",
                    "| Backend | Scenario | Frames | Detections | Classes | p50 (ms) | p95 (ms) |",
                    "|---|---|---:|---:|---|---:|---:|",
                ]
            )
            for backend, scenario in detection_rows:
                classes = (
                    ", ".join(f"{name} {count}" for name, count in scenario.class_counts.items())
                    or "—"
                )
                lines.append(
                    f"| {backend.backend} | {scenario.scenario} | {scenario.frames} | "
                    f"{scenario.detections} | {classes} | {scenario.latency.p50_ms:.1f} | "
                    f"{scenario.latency.p95_ms:.1f} |"
                )
        if scenario_rows:
            lines.extend(
                [
                    "",
                    "## Per-scenario accuracy",
                    "",
                    "| Backend | Scenario | Frames | Detections | Precision | Recall | F1 | mIoU |",
                    "|---|---|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for backend, scenario in scenario_rows:
                accuracy = scenario.accuracy
                assert accuracy is not None
                lines.append(
                    f"| {backend.backend} | {scenario.scenario} | {scenario.frames} | "
                    f"{scenario.detections} | {accuracy.precision:.3f} | "
                    f"{accuracy.recall:.3f} | {accuracy.f1:.3f} | "
                    f"{accuracy.mean_iou:.3f} |"
                )

        failed = [backend for backend in self.backends if backend.error or backend.errors]
        if failed:
            lines.extend(["", "## Errors", ""])
            for backend in failed:
                if backend.error:
                    lines.append(f"- `{backend.backend}` failed to load: {backend.error}")
                for message in backend.errors:
                    lines.append(f"- `{backend.backend}`: {message}")

        lines.extend(
            [
                "",
                "Latency covers only the backend inference call; frame decode, ROI crop and "
                "coordinate mapping are excluded so both backends are compared on the same "
                "work. Accuracy columns are present only when ground truth was supplied.",
                "",
            ]
        )
        return "\n".join(lines)


@dataclass
class _MutableScenario:
    frame_count: int = 0
    detection_count: int = 0
    latencies: list[float] = field(default_factory=list)
    class_counts: dict[str, int] = field(default_factory=dict)
    accuracy: AccuracyAccumulator | None = None


def hardware_summary() -> dict[str, Any]:
    """Collect stable machine facts for the report header."""
    memory = psutil.virtual_memory()
    return {
        "platform": platform_module.platform(),
        "machine": platform_module.machine(),
        "processor": platform_module.processor() or platform_module.machine(),
        "python": platform_module.python_version(),
        "cpu_count_logical": psutil.cpu_count(logical=True),
        "cpu_count_physical": psutil.cpu_count(logical=False),
        "ram_total_gb": round(memory.total / (1024.0**3), 1),
    }


def _parse_roi(value: object, *, where: str) -> ROIConfig:
    if isinstance(value, dict):
        try:
            return ROIConfig.from_dict(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{where}: invalid ROI: {exc}") from exc
    if isinstance(value, (list, tuple)) and len(value) == 4:
        try:
            x, y, w, h = (float(item) for item in value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{where}: ROI values must be numbers") from exc
        return ROIConfig(x=x, y=y, w=w, h=h)
    raise ValueError(f"{where}: ROI must be a mapping or [x, y, w, h]")


def load_annotations(path: str | Path) -> dict[str, ImageAnnotation]:
    """Load per-image scenarios, optional ROI overrides and ground truth.

    Accepted shape::

        {"images": {"truck.jpg": {"scenario": "truck fully visible",
                                   "roi": {"x": 0.1, "y": 0.2, "w": 0.5, "h": 0.5},
                                   "objects": [{"class": "truck",
                                                "box": [10, 20, 300, 240]}]}}}

    A bare list of objects, or a top-level mapping without ``images``, is also
    accepted.  The file is never required for a timing-only benchmark.
    """
    target = Path(path).expanduser()
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise
    except json.JSONDecodeError as exc:
        raise ValueError(f"{target}: invalid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"{target}: annotations must be a JSON object")
    entries = payload.get("images", payload)
    if not isinstance(entries, dict):
        raise ValueError(f"{target}: 'images' must be a mapping")
    annotations: dict[str, ImageAnnotation] = {}
    for name, raw in entries.items():
        if isinstance(raw, list):
            objects = parse_ground_truth(raw)
            annotations[str(name)] = ImageAnnotation(objects=tuple(objects))
            continue
        if not isinstance(raw, dict):
            raise ValueError(f"{target}: annotation for {name!r} must be an object or list")
        objects_raw = raw.get("objects", raw.get("ground_truth", []))
        if not isinstance(objects_raw, list):
            raise ValueError(f"{target}: 'objects' for {name!r} must be a list")
        scenario = raw.get("scenario")
        if scenario is not None and not isinstance(scenario, str):
            raise ValueError(f"{target}: 'scenario' for {name!r} must be a string")
        roi_raw = raw.get("roi")
        roi = _parse_roi(roi_raw, where=f"{target}:{name}") if roi_raw is not None else None
        annotations[str(name)] = ImageAnnotation(
            scenario=scenario,
            roi=roi,
            objects=tuple(parse_ground_truth(objects_raw)),
        )
    return annotations


def load_image_samples(
    directory: str | Path,
    *,
    scenario: str | None = None,
    annotations_path: str | Path | None = None,
) -> list[BenchmarkSample]:
    """Load a directory of still images as benchmark samples.

    The same image can appear in several scenarios by duplicating it under a
    different name; annotations are keyed by filename or stem.
    """
    root = Path(directory).expanduser()
    if not root.is_dir():
        raise NotADirectoryError(f"image directory not found: {root}")
    annotations = load_annotations(annotations_path) if annotations_path else {}
    paths = sorted(
        path for path in root.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if not paths:
        raise ValueError(f"no images with suffixes {sorted(IMAGE_SUFFIXES)} in {root}")
    samples: list[BenchmarkSample] = []
    for path in paths:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"cannot decode image: {path}")
        image = cast(FrameImage, image)
        annotation = annotations.get(path.name) or annotations.get(path.stem)
        sample_scenario = (
            annotation.scenario if annotation and annotation.scenario else scenario or path.stem
        )
        samples.append(
            BenchmarkSample(
                scenario=sample_scenario,
                label=path.name,
                image=image,
                roi=annotation.roi if annotation else None,
                ground_truths=annotation.objects if annotation else (),
            )
        )
    return samples


def load_video_samples(
    source: str | int,
    *,
    count: int = 5,
    scenario: str | None = None,
    kind: SourceKind = "auto",
) -> list[BenchmarkSample]:
    """Sample frames evenly across a recorded clip.

    All backends receive these same decoded frames.  When the container does
    not report a frame count, the first ``count`` frames are used.
    """
    if count <= 0:
        raise ValueError("count must be > 0")
    label = scenario or (f"webcam{source}" if isinstance(source, int) else Path(source).stem)
    wanted = count
    selected: list[BenchmarkSample] = []
    with open_source(source, kind=kind) as video:
        total = video.frame_count
        if total > 0:
            wanted = min(count, total)
            indices = sorted(set(np.linspace(0, total - 1, num=wanted, dtype=int).tolist()))
            targets = set(indices)
            last = indices[-1]
        else:
            targets = set(range(count))
            last = count - 1
        while True:
            packet = video.read()
            if packet is None:
                break
            if packet.index in targets:
                selected.append(
                    BenchmarkSample(
                        scenario=label,
                        label=f"{label}#{packet.index}",
                        image=packet.image,
                        media_time_s=packet.media_time_s,
                    )
                )
            if packet.index >= last:
                break
    if not selected:
        raise VideoSourceError(f"no frames could be read from {source!r}")
    return selected


def _aggregate_accuracy(reports: list[AccuracyReport]) -> AccuracyReport | None:
    if not reports:
        return None
    return AccuracyReport(
        true_positives=sum(report.true_positives for report in reports),
        false_positives=sum(report.false_positives for report in reports),
        false_negatives=sum(report.false_negatives for report in reports),
        iou_sum=sum(report.iou_sum for report in reports),
        frames=sum(report.frames for report in reports),
        iou_threshold=reports[0].iou_threshold,
    )


def _slug(text: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("._")
    return cleaned or "sample"


def benchmark_backend(
    backend: DetectionBackend,
    samples: Sequence[BenchmarkSample],
    *,
    roi: ROIConfig,
    warmup: int = 1,
    iou_threshold: float = 0.5,
    annotate_dir: str | Path | None = None,
) -> BackendRun:
    """Measure one backend on already-decoded samples."""
    if not samples:
        raise ValueError("at least one sample is required")
    if warmup < 0:
        raise ValueError("warmup must be >= 0")

    started = time.perf_counter()
    try:
        backend.load()
    except Exception as exc:
        LOGGER.error("backend %s failed to load: %s", backend.name, exc)
        return BackendRun(
            backend=backend.name,
            info=None,
            cold_start_s=time.perf_counter() - started,
            first_inference_ms=None,
            latency=LatencyStats.from_samples([]),
            load_rss_mb=rss_mb(),
            peak_rss_mb=peak_rss_mb(),
            cpu_cores_mean=None,
            accuracy=None,
            error=str(exc),
        )
    cold_start_s = time.perf_counter() - started
    load_rss = rss_mb()

    first_inference_ms: float | None = None
    if warmup > 0:
        first = samples[0]
        first_roi = first.roi or roi
        first_crop = crop_frame(first.image, first_roi)
        first_imgsz = choose_imgsz(first_crop.box)
        try:
            first_started = time.perf_counter()
            backend.detect(first_crop.image, imgsz=first_imgsz)
            first_inference_ms = (time.perf_counter() - first_started) * 1000.0
        except Exception as exc:
            LOGGER.warning("backend %s failed its warm-up: %s", backend.name, exc)
        for _ in range(1, warmup):
            try:
                backend.detect(first_crop.image, imgsz=first_imgsz)
            except Exception:
                break

    mutable: dict[str, _MutableScenario] = {}
    latencies: list[float] = []
    errors: list[str] = []
    annotation_root = Path(annotate_dir) if annotate_dir else None

    cpu_start = cpu_seconds()
    wall_start = time.perf_counter()
    for index, sample in enumerate(samples):
        sample_roi = sample.roi or roi
        stat = mutable.setdefault(sample.scenario, _MutableScenario())
        try:
            crop = crop_frame(sample.image, sample_roi)
            imgsz = choose_imgsz(crop.box)
            detect_started = time.perf_counter()
            raw = backend.detect(crop.image, imgsz=imgsz)
            latency_ms = (time.perf_counter() - detect_started) * 1000.0
            detections = map_detections_to_frame(raw, crop)
        except Exception as exc:
            errors.append(f"{sample.label}: {exc}")
            LOGGER.warning("backend %s failed on %s: %s", backend.name, sample.label, exc)
            continue

        latencies.append(latency_ms)
        stat.latencies.append(latency_ms)
        stat.frame_count += 1
        stat.detection_count += len(detections)
        for detection in detections:
            stat.class_counts[detection.class_name] = (
                stat.class_counts.get(detection.class_name, 0) + 1
            )
        if sample.ground_truths:
            if stat.accuracy is None:
                stat.accuracy = AccuracyAccumulator(iou_threshold=iou_threshold)
            stat.accuracy.add(detections, sample.ground_truths)

        if annotation_root is not None:
            from detection_core.visualization.renderer import render_result, save_image

            result = DetectionResult(
                backend=backend.name,
                detections=detections,
                latency_ms=latency_ms,
                imgsz=imgsz,
                crop_box=crop.box,
            )
            rendered = render_result(sample.image, sample_roi, result, title=sample.scenario)
            save_image(
                annotation_root / f"{index:03d}_{backend.name}_{_slug(sample.label)}.jpg",
                rendered,
            )
    wall_elapsed = time.perf_counter() - wall_start
    cpu_end = cpu_seconds()
    cpu_cores_mean: float | None = None
    if cpu_start is not None and cpu_end is not None and wall_elapsed > 0:
        cpu_cores_mean = ((cpu_end[0] - cpu_start[0]) + (cpu_end[1] - cpu_start[1])) / wall_elapsed

    scenarios = tuple(
        ScenarioStats(
            scenario=name,
            frames=stat.frame_count,
            detections=stat.detection_count,
            latency=LatencyStats.from_samples(stat.latencies),
            accuracy=stat.accuracy.report() if stat.accuracy else None,
            class_counts=dict(sorted(stat.class_counts.items())),
        )
        for name, stat in mutable.items()
    )
    accuracy = _aggregate_accuracy(
        [scenario.accuracy for scenario in scenarios if scenario.accuracy is not None]
    )
    return BackendRun(
        backend=backend.name,
        info=backend.info,
        cold_start_s=cold_start_s,
        first_inference_ms=first_inference_ms,
        latency=LatencyStats.from_samples(latencies),
        load_rss_mb=load_rss,
        peak_rss_mb=peak_rss_mb(),
        cpu_cores_mean=cpu_cores_mean,
        accuracy=accuracy,
        scenarios=scenarios,
        errors=tuple(errors),
    )


def run_benchmark(
    samples: Sequence[BenchmarkSample],
    backends: Sequence[DetectionBackend],
    *,
    roi: ROIConfig,
    warmup: int = 1,
    iou_threshold: float = 0.5,
    annotate_dir: str | Path | None = None,
) -> BenchmarkReport:
    """Replay identical samples through every backend and build a report."""
    if not samples:
        raise ValueError("at least one sample is required")
    if not backends:
        raise ValueError("at least one backend is required")
    scenario_order: list[str] = []
    for sample in samples:
        if sample.scenario not in scenario_order:
            scenario_order.append(sample.scenario)
    runs: list[BackendRun] = []
    for backend in backends:
        try:
            runs.append(
                benchmark_backend(
                    backend,
                    samples,
                    roi=roi,
                    warmup=warmup,
                    iou_threshold=iou_threshold,
                    annotate_dir=annotate_dir,
                )
            )
        finally:
            try:
                backend.unload()
            except Exception as exc:
                LOGGER.warning("backend %s failed to unload: %s", backend.name, exc)
    return BenchmarkReport(
        created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        platform=platform_module.platform(),
        hardware=hardware_summary(),
        roi=roi.to_dict(),
        samples=len(samples),
        scenarios=tuple(scenario_order),
        backends=tuple(runs),
    )
