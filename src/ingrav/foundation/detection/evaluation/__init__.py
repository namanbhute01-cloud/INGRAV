"""Benchmark harness for Module 01 detection backends."""

from __future__ import annotations

from ingrav.foundation.detection.evaluation.accuracy import (
    AccuracyAccumulator,
    AccuracyReport,
    GroundTruth,
    match_frame,
    parse_ground_truth,
)
from ingrav.foundation.detection.evaluation.performance import LatencyStats, rss_mb
from ingrav.foundation.detection.evaluation.runner import (
    BackendRun,
    BenchmarkReport,
    BenchmarkSample,
    ImageAnnotation,
    ScenarioStats,
    benchmark_backend,
    hardware_summary,
    load_annotations,
    load_image_samples,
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
    "match_frame",
    "parse_ground_truth",
    "rss_mb",
    "run_benchmark",
]
