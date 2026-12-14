"""Command-line entry point for Module 01 — Universal Detection Core.

Examples::

    python -m ingrav.apps.detection_cli check
    python -m ingrav.apps.detection_cli preview --source clip.mp4 --backend yolo --frames 3
    python -m ingrav.apps.detection_cli benchmark --images frames/ --backend yolo --backend mirage \\
        --ground-truth annotations.json --json out/bench.json --markdown out/bench.md
    python -m ingrav.apps.detection_cli edit-roi --source clip.mp4 --output roi.json
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import logging
import os
import sys
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, cast

import cv2

from ingrav.apps.cli.video_samples import load_video_samples
from ingrav.foundation.detection import __version__
from ingrav.foundation.detection.backends import BackendError, create_backend
from ingrav.foundation.detection.engine import DetectionPipeline, PipelineConfig
from ingrav.foundation.detection.evaluation import (
    evaluate_vehicle_dataset,
    freeze_test_split,
    hardware_summary,
    load_image_samples,
    run_benchmark,
    run_native_validation,
    validate_dataset,
    verify_test_split,
)
from ingrav.foundation.detection.export import export_openvino
from ingrav.foundation.detection.regions import interactive_edit, load_roi, save_roi
from ingrav.foundation.detection.types import ROIConfig
from ingrav.foundation.detection.visualization import render_result, save_image
from ingrav.foundation.video_source.core import OpenCVVideoSource, VideoSourceError
from ingrav.runtime.env import load_env_file
from ingrav.runtime.model_registry import ModelEntry, ModelRegistry, ModelRegistryError

LOGGER = logging.getLogger(__name__)

BACKENDS = ("yolo", "mirage", "fake")
Transport = Literal["tcp", "udp"]


def _env(name: str, default: str | None = None) -> str | None:
    """Read an optional environment variable, returning ``default`` when unset."""
    value = os.environ.get(name)
    if value is None:
        return default
    value = value.strip()
    return value or default


def _env_float(name: str, default: float | None = None) -> float | None:
    """Read an optional float environment variable."""
    value = _env(name)
    if value is None:
        return default
    return float(value)


def _env_int(name: str, default: int | None = None) -> int | None:
    """Read an optional integer environment variable."""
    value = _env(name)
    if value is None:
        return default
    return int(value)


def _resolve_source(args: argparse.Namespace) -> str:
    """Resolve the feed source: CLI flag first, then ``$DETECTION_SOURCE``, then ``$CAM_01_SOURCE_URL``."""
    source = args.source or _env("DETECTION_SOURCE") or _env("CAM_01_SOURCE_URL")
    if not source:
        raise ValueError("no source: pass --source or set DETECTION_SOURCE / CAM_01_SOURCE_URL")
    return str(source)


def _resolve_rtsp_transport(args: argparse.Namespace) -> Transport:
    """Resolve the RTSP transport: CLI flag first, then ``$CAM_01_RTSP_TRANSPORT``."""
    transport = args.rtsp_transport or _env("CAM_01_RTSP_TRANSPORT") or "tcp"
    if transport not in {"tcp", "udp"}:
        raise ValueError("rtsp_transport must be 'tcp' or 'udp'")
    return cast(Transport, transport)


def _resolve_backends(args: argparse.Namespace) -> list[str]:
    """Resolve the backend list: repeated CLI flags first, then ``$DETECTION_BACKEND``."""
    if args.backends:
        return list(args.backends)
    name = _env("DETECTION_BACKEND") or "yolo"
    if name not in BACKENDS:
        raise ValueError(f"unknown backend {name!r}; expected one of {', '.join(BACKENDS)}")
    return [name]


def _add_source_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--source",
        default=None,
        help="RTSP URL, video file, webcam index, or $DETECTION_SOURCE",
    )
    parser.add_argument(
        "--rtsp-transport",
        default=None,
        choices=("tcp", "udp"),
        help="RTSP transport (default: $CAM_01_RTSP_TRANSPORT or tcp)",
    )


def _add_backend_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--backend",
        dest="backends",
        action="append",
        choices=BACKENDS,
        help="backend name; repeat for a benchmark (default: $DETECTION_BACKEND or yolo)",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="registry id or YOLO weights path (default: $DETECTION_MODEL)",
    )
    parser.add_argument(
        "--classes",
        default=None,
        help="comma-separated class names (default: $DETECTION_CLASSES or truck,bus,car)",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=None,
        help="confidence threshold (default: $DETECTION_CONF or 0.35)",
    )
    parser.add_argument(
        "--nms-iou",
        type=float,
        default=None,
        help="NMS IoU threshold (default: $DETECTION_IOU or 0.50)",
    )
    parser.add_argument(
        "--max-det",
        type=int,
        default=None,
        help="maximum detections per image (default: $DETECTION_MAX_DET or 300)",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=None,
        help="YOLO input size (multiple of 32; default: $DETECTION_IMGSZ or 640)",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="YOLO device, e.g. cpu or 0 (default: $DETECTION_DEVICE or auto)",
    )
    parser.add_argument("--mirage-weights", default=None, help="optional Mirage weights path")
    parser.add_argument("--max-objects", type=int, default=50, help="Mirage object cap")


def _add_roi_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--roi",
        default=None,
        help="normalised ROI as x,y,w,h (default: full frame)",
    )
    parser.add_argument("--roi-file", default=None, help="JSON/YAML ROI file")
    parser.add_argument("--pad", type=float, default=None, help="ROI padding fraction, e.g. 0.1")


def _parse_roi_argument(text: str) -> ROIConfig:
    parts = [part.strip() for part in text.split(",")]
    if len(parts) != 4:
        raise ValueError("--roi must be four comma-separated numbers: x,y,w,h")
    try:
        x, y, w, h = (float(part) for part in parts)
    except ValueError as exc:
        raise ValueError("--roi values must be numbers") from exc
    return ROIConfig(x=x, y=y, w=w, h=h)


def _resolve_roi(args: argparse.Namespace) -> ROIConfig:
    if args.roi_file:
        roi = load_roi(args.roi_file)
    elif args.roi:
        roi = _parse_roi_argument(args.roi)
    else:
        roi = ROIConfig()
    if args.pad is not None:
        roi = replace(roi, pad_pct=args.pad)
    return roi


def _classes(args: argparse.Namespace) -> tuple[str, ...]:
    raw = (
        args.classes if args.classes is not None else (_env("DETECTION_CLASSES") or "truck,bus,car")
    )
    return tuple(part.strip().lower() for part in str(raw).split(",") if part.strip())


def _build_backend(name: str, args: argparse.Namespace) -> Any:
    weights, entry = _resolve_model(args)
    env_conf = _env_float("DETECTION_CONF")
    env_iou = _env_float("DETECTION_IOU")
    env_max_det = _env_int("DETECTION_MAX_DET")
    env_imgsz = _env_int("DETECTION_IMGSZ")
    conf = (
        float(args.conf)
        if args.conf is not None
        else float(env_conf if env_conf is not None else (entry.conf if entry else None) or 0.35)
    )
    iou = (
        float(args.nms_iou)
        if args.nms_iou is not None
        else float(env_iou if env_iou is not None else (entry.iou if entry else None) or 0.50)
    )
    max_det = (
        int(args.max_det)
        if args.max_det is not None
        else int(
            env_max_det if env_max_det is not None else (entry.max_det if entry else None) or 300
        )
    )
    imgsz = (
        int(args.imgsz)
        if args.imgsz is not None
        else int(env_imgsz if env_imgsz is not None else (entry.imgsz if entry else None) or 640)
    )
    classes = (
        tuple(entry.classes)
        if args.classes is None and entry is not None and entry.classes
        else _classes(args)
    )
    device = (
        args.device
        or _env("DETECTION_DEVICE")
        or (entry.device if entry is not None else None)
        or "auto"
    )
    return create_backend(
        name,
        model=weights,
        classes=classes,
        conf=conf,
        iou=iou,
        max_det=max_det,
        imgsz=imgsz,
        device=device,
        mirage_weights=args.mirage_weights,
        mirage_max_objects=args.max_objects,
    )


def _module_version(module_name: str) -> str | None:
    try:
        module = importlib.import_module(module_name)
    except ImportError:
        return None
    return str(getattr(module, "__version__", "unknown"))


def _sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _resolve_model(args: argparse.Namespace) -> tuple[Path, ModelEntry | None]:
    """Resolve a registry id or weights path without guessing."""
    selection = args.model or _env("DETECTION_MODEL") or "vehicle_yolo26n"
    entry: ModelEntry | None = None
    registry_path = Path("models/registry.yaml")
    if registry_path.is_file():
        try:
            entry = ModelRegistry.load(registry_path).resolve(selection)
        except ModelRegistryError:
            entry = None
    if entry is not None and entry.weights:
        return Path(entry.weights).expanduser(), entry
    if entry is not None:
        raise ValueError(f"registry model {selection!r} has no weights path")
    return Path(selection).expanduser(), None


def _cmd_check(args: argparse.Namespace) -> int:
    root, entry = _resolve_model(args)
    digest = _sha256_file(root)
    expected = entry.sha256 if entry is not None else None
    payload: dict[str, Any] = {
        "module": "ingrav.foundation.detection",
        "version": __version__,
        "python": sys.version.split()[0],
        "opencv": cv2.__version__,
        "hardware": hardware_summary(),
        "selection": {
            "model_id": entry.model_id if entry is not None else None,
            "backend": entry.backend if entry is not None else _env("DETECTION_BACKEND"),
            "task": entry.task if entry is not None else None,
            "status": entry.status if entry is not None else None,
            "classes": list(entry.classes) if entry is not None else list(_classes(args)),
            "conf": (args.conf if args.conf is not None else entry.conf)
            if entry is not None
            else args.conf,
            "iou": (args.nms_iou if args.nms_iou is not None else entry.iou)
            if entry is not None
            else args.nms_iou,
            "max_det": (args.max_det if args.max_det is not None else entry.max_det)
            if entry is not None
            else args.max_det,
        },
        "models": {
            "yolo": {
                "package": _module_version("ultralytics"),
                "weights": str(root),
                "weights_present": root.is_file(),
                "sha256": digest,
                "sha256_expected": expected,
                "sha256_match": None if expected is None else digest == expected,
            },
            "mirage": {"package": _module_version("cactus")},
        },
    }
    print(json.dumps(payload, indent=2))
    return 0


def _cmd_preview(args: argparse.Namespace) -> int:
    names = _resolve_backends(args)
    if len(names) != 1:
        raise ValueError("preview accepts exactly one --backend")
    roi = _resolve_roi(args)
    backend = _build_backend(names[0], args)
    pipeline = DetectionPipeline(backend, PipelineConfig(roi=roi))
    output_dir = Path(args.out).expanduser() if args.out else None
    produced = 0
    try:
        with OpenCVVideoSource(
            _resolve_source(args),
            rtsp_transport=_resolve_rtsp_transport(args),
        ) as source:
            for _ in range(args.frames):
                packet = source.read()
                if packet is None:
                    break
                result = pipeline.detect_frame(packet.image)
                print(
                    f"frame {packet.index}: {result.count} detection(s), "
                    f"imgsz {result.imgsz}, {result.latency_ms:.1f} ms"
                )
                for detection in result.detections:
                    box = detection.box
                    print(
                        f"  {detection.class_name} {detection.conf:.3f} "
                        f"[{box.x0},{box.y0},{box.x1},{box.y1}]"
                    )
                if output_dir is not None:
                    rendered = render_result(
                        packet.image, roi, result, title=f"frame {packet.index}"
                    )
                    path = save_image(output_dir / f"frame_{packet.index:05d}.jpg", rendered)
                    print(f"  wrote {path}")
                produced += 1
    finally:
        backend.unload()
    if produced == 0:
        raise VideoSourceError(f"no frames could be read from {_resolve_source(args)!r}")
    return 0


def _cmd_benchmark(args: argparse.Namespace) -> int:
    if args.images:
        if args.source:
            raise ValueError("choose exactly one of --images or --source")
        samples = load_image_samples(
            args.images,
            scenario=args.scenario,
            annotations_path=args.ground_truth,
        )
    else:
        samples = load_video_samples(
            _resolve_source(args),
            count=args.frames,
            scenario=args.scenario,
        )
    roi = _resolve_roi(args)
    backends = [_build_backend(name, args) for name in _resolve_backends(args)]
    report = run_benchmark(
        samples,
        backends,
        roi=roi,
        warmup=args.warmup,
        iou_threshold=args.iou,
        annotate_dir=args.annotate,
    )
    if args.json:
        print(f"JSON report: {report.write_json(args.json)}")
    if args.markdown:
        print(f"Markdown report: {report.write_markdown(args.markdown)}")
    if not args.quiet:
        print(report.to_markdown())
    failures = [run for run in report.backends if run.error]
    if failures and args.strict:
        return 1
    return 0


def _run_directory(args: argparse.Namespace) -> Path:
    if args.out:
        target = Path(args.out).expanduser()
        if target.exists() and any(target.iterdir()):
            raise ValueError(f"output directory already has files: {target}")
        return target
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return Path("runs") / "detection" / "baseline" / stamp


def _cmd_evaluate(args: argparse.Namespace) -> int:
    names = _resolve_backends(args)
    if len(names) != 1:
        raise ValueError("evaluate accepts exactly one --backend")
    run_dir = _run_directory(args)
    backend = _build_backend(names[0], args)
    report = evaluate_vehicle_dataset(
        backend,
        args.dataset,
        split=args.split,
        roi=_resolve_roi(args),
        iou_threshold=args.match_iou,
        imgsz_min=args.imgsz_min,
        imgsz_max=args.imgsz_max,
        annotate_dir=run_dir / "annotated" if args.annotate else None,
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    report.write_json(run_dir / "report.json")
    report.write_markdown(run_dir / "report.md")
    report.write_predictions_csv(run_dir / "predictions.csv")
    report.write_config_snapshot(run_dir / "config_snapshot.yaml")
    overall = report.overall
    print(f"run directory: {run_dir}")
    print(
        f"images={report.images} gt={report.ground_truths} "
        f"predictions={report.predictions} precision={overall.precision:.3f} "
        f"recall={overall.recall:.3f} f1={overall.f1:.3f} miou={overall.mean_iou:.3f}"
    )
    return 0


def _cmd_native_validate(args: argparse.Namespace) -> int:
    weights, _ = _resolve_model(args)
    project = Path(args.out).expanduser() if args.out else Path("runs/detection/native")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    result = run_native_validation(
        weights,
        args.data,
        split=args.split,
        imgsz=args.imgsz or 640,
        conf=args.conf if args.conf is not None else 0.001,
        iou=args.nms_iou if args.nms_iou is not None else 0.6,
        device=args.device or _env("DETECTION_DEVICE") or "cpu",
        project=project,
        name=args.name or stamp,
        plots=not args.no_plots,
    )
    output = result.write_json(result.save_dir / "ingrav_native_validation.json")
    print(f"native validation: {output}")
    print(json.dumps(result.metrics, indent=2, sort_keys=True))
    return 0


def _cmd_export(args: argparse.Namespace) -> int:
    weights, entry = _resolve_model(args)
    result = export_openvino(
        weights,
        out=args.out,
        imgsz=args.imgsz,
        half=not args.no_half,
        dynamic=args.dynamic,
    )
    payload = result.as_dict()
    payload["model_id"] = entry.model_id if entry is not None else None
    if args.json:
        result.write_json(args.json)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


def _cmd_dataset_check(args: argparse.Namespace) -> int:
    report = validate_dataset(args.dataset)
    payload = report.as_dict()
    print(json.dumps(payload, indent=2, sort_keys=True))
    if args.json:
        report.write_json(args.json)
    return 0 if report.ok else 1


def _cmd_freeze_test(args: argparse.Namespace) -> int:
    manifest = freeze_test_split(
        args.dataset,
        out=args.out,
        overwrite=args.overwrite,
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


def _cmd_verify_test(args: argparse.Namespace) -> int:
    result = verify_test_split(args.dataset, manifest=args.manifest)
    print(json.dumps(result.as_dict(), indent=2, sort_keys=True))
    return 0 if result.ok else 1


def _cmd_classes(args: argparse.Namespace) -> int:
    names = _resolve_backends(args)
    if len(names) != 1:
        raise ValueError("classes accepts exactly one --backend")
    backend = _build_backend(names[0], args)
    try:
        backend.load()
        info = backend.info
        payload = {
            "backend": info.name,
            "model": info.model,
            "device": info.device,
            "configured_classes": list(info.classes),
            "resolved_class_ids": info.extra.get("resolved_class_ids", {}),
            "task": info.extra.get("task"),
            "ultralytics": info.extra.get("ultralytics"),
            "conf": info.extra.get("conf"),
            "iou": info.extra.get("iou"),
            "max_det": info.extra.get("max_det"),
        }
    finally:
        backend.unload()
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


def _cmd_edit_roi(args: argparse.Namespace) -> int:
    initial = load_roi(args.initial) if args.initial else None
    frame = None
    with OpenCVVideoSource(_resolve_source(args)) as source:
        for _ in range(args.frame_index + 1):
            packet = source.read()
            if packet is None:
                break
            frame = packet.image
    if frame is None:
        raise VideoSourceError(
            f"no frame {args.frame_index} could be read from {_resolve_source(args)!r}"
        )
    edited = interactive_edit(frame, initial)
    if edited is None:
        print("ROI edit cancelled", file=sys.stderr)
        return 1
    path = save_roi(args.output, edited)
    print(json.dumps({"roi_file": str(path), "roi": edited.to_dict()}, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser; exposed for tests."""
    parser = argparse.ArgumentParser(
        prog="detection-core",
        description="Module 01 — Universal Detection Core",
    )
    parser.add_argument("--verbose", action="store_true", help="enable debug logging")
    sub = parser.add_subparsers(dest="command", required=True)

    check = sub.add_parser("check", help="report module, runtime and model availability")
    _add_backend_options(check)
    check.set_defaults(func=_cmd_check)

    preview = sub.add_parser("preview", help="run one backend on a live/file source")
    preview.add_argument("--frames", type=int, default=1, help="frames to process")
    preview.add_argument("--out", default=None, help="directory for annotated frames")
    _add_source_options(preview)
    _add_roi_options(preview)
    _add_backend_options(preview)
    preview.set_defaults(func=_cmd_preview)

    bench = sub.add_parser("benchmark", help="compare backends on identical frames and crops")
    _add_source_options(bench)
    bench.add_argument("--images", default=None, help="directory of still images")
    bench.add_argument("--frames", type=int, default=5, help="frames sampled from a clip")
    bench.add_argument("--scenario", default=None, help="scenario label override")
    bench.add_argument("--ground-truth", default=None, help="JSON annotations for images")
    bench.add_argument("--warmup", type=int, default=1, help="timed warm-up calls per backend")
    bench.add_argument("--iou", type=float, default=0.5, help="IoU threshold for accuracy")
    bench.add_argument("--annotate", default=None, help="directory for annotated frames")
    bench.add_argument("--json", default=None, help="write the full JSON report")
    bench.add_argument("--markdown", default=None, help="write the Markdown report")
    bench.add_argument("--quiet", action="store_true", help="do not print the report")
    bench.add_argument("--strict", action="store_true", help="non-zero exit on backend failure")
    _add_roi_options(bench)
    _add_backend_options(bench)
    bench.set_defaults(func=_cmd_benchmark)

    evaluate = sub.add_parser(
        "evaluate",
        help="run the INGRAV pipeline on a labelled YOLO-format split",
    )
    evaluate.add_argument(
        "--dataset",
        default="datasets/vehicle_detection_v1",
        help="dataset root containing dataset.yaml, images/ and labels/",
    )
    evaluate.add_argument("--split", default="val", choices=("train", "val", "test"))
    evaluate.add_argument(
        "--match-iou",
        type=float,
        default=0.5,
        help="IoU threshold for prediction/label matching (default 0.5)",
    )
    evaluate.add_argument("--imgsz-min", type=int, default=320, help="minimum inference size")
    evaluate.add_argument("--imgsz-max", type=int, default=960, help="maximum inference size")
    evaluate.add_argument(
        "--out", default=None, help="run directory (default runs/detection/baseline/<utc>)"
    )
    evaluate.add_argument(
        "--annotate",
        action="store_true",
        help="write annotated evaluation images under <run>/annotated",
    )
    _add_roi_options(evaluate)
    _add_backend_options(evaluate)
    evaluate.set_defaults(func=_cmd_evaluate)

    native = sub.add_parser(
        "native-validate",
        help="run native Ultralytics validation on a dataset split",
    )
    _add_backend_options(native)
    native.add_argument(
        "--data",
        default="datasets/vehicle_detection_v1/dataset.yaml",
        help="dataset YAML",
    )
    native.add_argument("--split", default="val", choices=("train", "val", "test"))
    native.add_argument("--out", default=None, help="Ultralytics project directory")
    native.add_argument("--name", default=None, help="run name (default UTC timestamp)")
    native.add_argument("--no-plots", action="store_true", help="disable plot generation")
    native.set_defaults(func=_cmd_native_validate)

    export = sub.add_parser(
        "export",
        help="export a checkpoint to an OpenVINO IR directory for CPU inference",
    )
    export.add_argument(
        "--model",
        default=None,
        help="registry id or YOLO weights path (default: $DETECTION_MODEL)",
    )
    export.add_argument(
        "--out",
        default=None,
        help="destination directory (default: <weights-stem>_openvino_model)",
    )
    export.add_argument("--imgsz", type=int, default=640, help="export input size (multiple of 32)")
    export.add_argument(
        "--no-half",
        action="store_true",
        help="export FP32 instead of the default FP16",
    )
    export.add_argument("--dynamic", action="store_true", help="export dynamic input shapes")
    export.add_argument("--json", default=None, help="also write the export metadata JSON")
    export.set_defaults(func=_cmd_export)

    dataset_check = sub.add_parser(
        "dataset-check",
        help="validate images, labels, duplicates and split leakage",
    )
    dataset_check.add_argument(
        "--dataset",
        default="datasets/vehicle_detection_v1",
        help="dataset root",
    )
    dataset_check.add_argument("--json", default=None, help="write the report JSON")
    dataset_check.set_defaults(func=_cmd_dataset_check)

    freeze = sub.add_parser(
        "freeze-test",
        help="write a SHA-256 manifest for the held-out test split",
    )
    freeze.add_argument(
        "--dataset",
        default="datasets/vehicle_detection_v1",
        help="dataset root",
    )
    freeze.add_argument(
        "--out",
        default=None,
        help="manifest path (default: <dataset>/test_split_manifest.json)",
    )
    freeze.add_argument(
        "--overwrite",
        action="store_true",
        help="replace an existing manifest intentionally",
    )
    freeze.set_defaults(func=_cmd_freeze_test)

    verify = sub.add_parser(
        "verify-test",
        help="prove the test split still matches its frozen manifest",
    )
    verify.add_argument(
        "--dataset",
        default="datasets/vehicle_detection_v1",
        help="dataset root",
    )
    verify.add_argument(
        "--manifest",
        default=None,
        help="manifest path (default: <dataset>/test_split_manifest.json)",
    )
    verify.set_defaults(func=_cmd_verify_test)

    classes = sub.add_parser(
        "classes",
        help="load the model and print its verified class-id mapping",
    )
    _add_backend_options(classes)
    classes.set_defaults(func=_cmd_classes)

    editor = sub.add_parser("edit-roi", help="draw a normalised ROI with an OpenCV window")
    _add_source_options(editor)
    editor.add_argument("--frame-index", type=int, default=0, help="frame to display")
    editor.add_argument("--initial", default=None, help="existing JSON/YAML ROI to start from")
    editor.add_argument("--output", default="roi.json", help="output ROI file")
    editor.set_defaults(func=_cmd_edit_roi)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the CLI and return a process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    logging.getLogger("ultralytics").setLevel(logging.WARNING)
    try:
        load_env_file(Path(".env"))
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    try:
        return int(args.func(args))
    except (
        BackendError,
        VideoSourceError,
        FileNotFoundError,
        NotADirectoryError,
        ValueError,
        RuntimeError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
