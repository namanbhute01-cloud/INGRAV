"""Benchmark harness for Module 01 detection backends."""

from __future__ import annotations

from detection_core.benchmark.accuracy import (
    AccuracyAccumulator,
    AccuracyReport,
    GroundTruth,
    match_frame,
    parse_ground_truth,
)
from detection_core.benchmark.performance import LatencyStats, rss_mb
from detection_core.benchmark.runner import (
    BackendRun,
    BenchmarkReport,
    BenchmarkSample,
    ImageAnnotation,
    ScenarioStats,
    benchmark_backend,
    hardware_summary,
    load_annotations,
    load_image_samples,
    load_video_samples,
    run_benchmark,
)

__all__ = [
    "AccuracyAccumulator",
    "AccuracyReport",
    "BackendRun",
    "BenchmarkReport",
    "BenchmarkSample",
    "GroundTruth",
    "ImageAnnotation",
    "LatencyStats",
    "ScenarioStats",
    "benchmark_backend",
    "hardware_summary",
    "load_annotations",
    "load_image_samples",
    "load_video_samples",
    "match_frame",
    "parse_ground_truth",
    "rss_mb",
    "run_benchmark",
]
