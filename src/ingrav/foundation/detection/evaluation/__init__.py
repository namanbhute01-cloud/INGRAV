"""Benchmark harness for Module 01 detection backends."""

from __future__ import annotations

from ingrav.foundation.detection.evaluation.benchmark import LatencyStats, rss_mb
from ingrav.foundation.detection.evaluation.dataset import (
    DatasetError,
    DatasetReport,
    load_classes,
    validate_dataset,
)
from ingrav.foundation.detection.evaluation.metrics import (
    AccuracyAccumulator,
    AccuracyReport,
    GroundTruth,
    match_frame,
    parse_ground_truth,
)
from ingrav.foundation.detection.evaluation.native import (
    NativeValidation,
    NativeValidationError,
    run_native_validation,
)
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
from ingrav.foundation.detection.evaluation.splits import (
    MANIFEST_NAME,
    SplitVerification,
    freeze_test_split,
    verify_test_split,
)
from ingrav.foundation.detection.evaluation.vehicle_eval import (
    EvaluationError,
    VehicleEvaluationReport,
    evaluate_vehicle_dataset,
)

__all__ = [
    "MANIFEST_NAME",
    "AccuracyAccumulator",
    "AccuracyReport",
    "BackendRun",
    "BenchmarkReport",
    "BenchmarkSample",
    "DatasetError",
    "DatasetReport",
    "EvaluationError",
    "GroundTruth",
    "ImageAnnotation",
    "LatencyStats",
    "NativeValidation",
    "NativeValidationError",
    "ScenarioStats",
    "SplitVerification",
    "VehicleEvaluationReport",
    "benchmark_backend",
    "evaluate_vehicle_dataset",
    "freeze_test_split",
    "hardware_summary",
    "load_annotations",
    "load_classes",
    "load_image_samples",
    "match_frame",
    "parse_ground_truth",
    "rss_mb",
    "run_benchmark",
    "run_native_validation",
    "validate_dataset",
    "verify_test_split",
]
