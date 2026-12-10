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
import importlib
import json
import logging
import os
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal, cast

import cv2

from ingrav.apps.cli.video_samples import load_video_samples
from ingrav.foundation.detection import __version__
from ingrav.foundation.detection.backends import BackendError, create_backend
from ingrav.foundation.detection.engine import DetectionPipeline, PipelineConfig
from ingrav.foundation.detection.evaluation import (
    hardware_summary,
    load_image_samples,
    run_benchmark,
)
from ingrav.foundation.detection.regions import interactive_edit, load_roi, save_roi
from ingrav.foundation.detection.types import ROIConfig
from ingrav.foundation.detection.visualization import render_result, save_image
from ingrav.foundation.video_source.core import OpenCVVideoSource, VideoSourceError
from ingrav.runtime.env import load_env_file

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
        "--model", default=None, help="YOLO weights path (default: $DETECTION_MODEL or yolo26n.pt)"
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
    conf = (
        float(args.conf) if args.conf is not None else float(_env_float("DETECTION_CONF") or 0.35)
    )
    imgsz = int(args.imgsz) if args.imgsz is not None else int(_env_int("DETECTION_IMGSZ") or 640)
    return create_backend(
        name,
        model=args.model or _env("DETECTION_MODEL") or "yolo26n.pt",
        classes=_classes(args),
        conf=conf,
        imgsz=imgsz,
        device=args.device or _env("DETECTION_DEVICE") or "auto",
        mirage_weights=args.mirage_weights,
        mirage_max_objects=args.max_objects,
    )


def _module_version(module_name: str) -> str | None:
    try:
        module = importlib.import_module(module_name)
    except ImportError:
        return None
    return str(getattr(module, "__version__", "unknown"))


def _cmd_check(args: argparse.Namespace) -> int:
    root = Path(args.model or _env("DETECTION_MODEL") or "yolo26n.pt").expanduser()
    payload: dict[str, Any] = {
        "module": "ingrav.foundation.detection",
        "version": __version__,
        "python": sys.version.split()[0],
        "opencv": cv2.__version__,
        "hardware": hardware_summary(),
        "models": {
            "yolo": {
                "package": _module_version("ultralytics"),
                "weights": str(root),
                "weights_present": root.is_file(),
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
    check.add_argument("--model", default="yolo26n.pt", help="YOLO weights path to look for")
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
