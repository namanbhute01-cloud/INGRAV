"""Benchmark support for Module 02.

The benchmark replays identical plate crops through every OCR candidate and
identical full frames through every detector candidate.  Reports are plumbing
and measurement output, never an accuracy claim on their own: the labels and
their provenance decide what the numbers mean.
"""

from __future__ import annotations

from .accuracy import (
    AccuracyAccumulator,
    DetectionReport,
    TextMetrics,
    VoteAccumulator,
    VoteMetrics,
    character_error_rate,
    exact_match,
    match_boxes,
    normalise_read,
    vote_text,
)
from .labels import PlateLabel, load_labels
from .performance import LatencyStats, cpu_cores_mean, hardware_summary, peak_rss_mb, rss_mb
from .runner import (
    AnprBenchmarkReport,
    DetectorCase,
    DetectorRun,
    OcrCase,
    OcrRun,
    PlateSample,
    TooSmallReport,
    benchmark_detector,
    benchmark_ocr,
    load_plate_samples,
    run_benchmark,
)

__all__ = [
    "AccuracyAccumulator",
    "AnprBenchmarkReport",
    "DetectionReport",
    "DetectorCase",
    "DetectorRun",
    "LatencyStats",
    "OcrCase",
    "OcrRun",
    "PlateLabel",
    "PlateSample",
    "TextMetrics",
    "TooSmallReport",
    "VoteAccumulator",
    "VoteMetrics",
    "benchmark_detector",
    "benchmark_ocr",
    "character_error_rate",
    "cpu_cores_mean",
    "exact_match",
    "hardware_summary",
    "load_labels",
    "load_plate_samples",
    "match_boxes",
    "normalise_read",
    "peak_rss_mb",
    "rss_mb",
    "run_benchmark",
    "vote_text",
]
