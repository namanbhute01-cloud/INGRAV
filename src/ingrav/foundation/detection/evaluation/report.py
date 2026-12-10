"""Report shapes produced by the evaluation runner."""

from __future__ import annotations

from ingrav.foundation.detection.evaluation.runner import (
    BackendRun,
    BenchmarkReport,
    BenchmarkSample,
    ImageAnnotation,
    ScenarioStats,
    hardware_summary,
)

__all__ = [
    "BackendRun",
    "BenchmarkReport",
    "BenchmarkSample",
    "ImageAnnotation",
    "ScenarioStats",
    "hardware_summary",
]
