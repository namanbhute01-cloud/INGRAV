"""Standalone Module 02 CLI.

Examples::

    python -m ingrav.capabilities.anpr.main check
    python -m ingrav.capabilities.anpr.main read --image plate.jpg --ocr fast_plate_ocr --json
    python -m ingrav.capabilities.anpr.main detect --image frame.jpg --out /tmp/anpr --detector fast_alpr
    python -m ingrav.capabilities.anpr.main run --source clip.mp4 --roi 0.1,0.2,0.7,0.6 --out /tmp/anpr
    python -m ingrav.capabilities.anpr.main benchmark --crops crops/ --labels labels.csv \\
        --ocr fast_plate_ocr --ocr rapidocr --json report.json --markdown report.md
    python -m ingrav.capabilities.anpr.main plates --db data/industrial_vision.db --format table
    python -m ingrav.capabilities.anpr.main export --db data/industrial_vision.db --format csv

``run`` uses one pseudo vehicle covering the operator ROI until the application
wires real vehicle tracks in P1.F.  It is a plate-list/plumbing command, not a
production association path.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import logging
import os
import sys
from contextlib import suppress
from datetime import datetime, timedelta, timezone
from importlib import metadata
from pathlib import Path
from typing import Any, cast

import cv2
import numpy as np
from numpy.typing import NDArray

from ingrav.capabilities.anpr import __version__
from ingrav.capabilities.anpr.aggregate.aggregator import ConsensusPolicy
from ingrav.capabilities.anpr.benchmark import (
    DetectorCase,
    OcrCase,
    hardware_summary,
    load_plate_samples,
    run_benchmark,
)
from ingrav.capabilities.anpr.config import AnprConfig, default_anpr_config_path, load_anpr_config
from ingrav.capabilities.anpr.detect.base import PlateDetector
from ingrav.capabilities.anpr.detect.registry import (
    available_plate_detectors,
    create_plate_detector,
)
from ingrav.capabilities.anpr.errors import AnprError
from ingrav.capabilities.anpr.factory import create_detector_from_config, create_ocr_from_config
from ingrav.capabilities.anpr.ocr.base import PlateOcr
from ingrav.capabilities.anpr.ocr.registry import available_plate_ocr, create_plate_ocr
from ingrav.capabilities.anpr.pipeline import AnprPipeline
from ingrav.capabilities.anpr.preprocess.plate import (
    PreprocessConfig,
    crop_with_margin,
    preprocess_plate,
)
from ingrav.capabilities.anpr.quality.gate import QualityThresholds, gate_crop
from ingrav.capabilities.anpr.registry.export import (
    export_plate_records,
    export_rows,
    list_plate_rows,
)
from ingrav.capabilities.anpr.scheduler import SchedulePolicy
from ingrav.capabilities.anpr.search.region import SearchPolicy, clip_region_box, search_region
from ingrav.capabilities.anpr.service import AnprService
from ingrav.capabilities.anpr.text.formats_in import correct_confusables
from ingrav.capabilities.anpr.text.state_codes import load_state_codes
from ingrav.capabilities.anpr.visualization import RenderPlate, render_anpr, save_image
from ingrav.contracts.types import FrameRef, PlateReading, PRect, TrackedVehicle

LOGGER = logging.getLogger(__name__)

CAMERA_ID = "anpr-cli"
_PACKAGES = {
    "fast-alpr": ("fast_alpr", "fast-alpr"),
    "open-image-models": ("open_image_models", "open-image-models"),
    "fast-plate-ocr": ("fast_plate_ocr", "fast-plate-ocr"),
    "rapidocr-onnxruntime": ("rapidocr_onnxruntime", "rapidocr-onnxruntime"),
    "cactus-compute": ("cactus", "cactus-compute"),
    "onnxruntime": ("onnxruntime", "onnxruntime"),
}
_RUN_COLUMNS = (
    "track_id",
    "text_final",
    "status",
    "confidence",
    "valid_format",
    "frames_used",
    "agreement",
    "first_seen",
    "last_seen",
)


def _package_version(distribution: str) -> str | None:
    try:
        return metadata.version(distribution)
    except metadata.PackageNotFoundError:
        return None


def _module_available(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, AttributeError, ValueError):
        return False


def _config_path(args: argparse.Namespace) -> str | None:
    value = getattr(args, "config", None)
    if value:
        return str(value)
    env = os.environ.get("ANPR_CONFIG")
    if env:
        return env
    default = default_anpr_config_path()
    return str(default) if default.is_file() else None


def _load_config(args: argparse.Namespace) -> AnprConfig | None:
    path = _config_path(args)
    if path is None:
        return None
    return load_anpr_config(path)


def _parse_roi(text: str) -> tuple[float, float, float, float]:
    parts = [part.strip() for part in text.split(",")]
    if len(parts) != 4:
        raise ValueError("--roi must be four comma-separated numbers: x,y,w,h")
    try:
        x, y, width, height = (float(part) for part in parts)
    except ValueError as exc:
        raise ValueError("--roi values must be numbers") from exc
    if not 0.0 <= x < 1.0 or not 0.0 <= y < 1.0:
        raise ValueError("--roi x and y must be in [0, 1)")
    if not 0.0 < width <= 1.0 or not 0.0 < height <= 1.0:
        raise ValueError("--roi w and h must be in (0, 1]")
    if x + width > 1.0 + 1e-9 or y + height > 1.0 + 1e-9:
        raise ValueError("--roi must lie inside the frame")
    return x, y, width, height


def _roi_pixels(text: str | None, frame_w: int, frame_h: int) -> PRect:
    if text is None:
        return PRect(0, 0, frame_w, frame_h)
    x, y, width, height = _parse_roi(text)
    box = PRect(
        round(x * frame_w),
        round(y * frame_h),
        round((x + width) * frame_w),
        round((y + height) * frame_h),
    )
    if box.w <= 0 or box.h <= 0:
        raise ValueError("--roi resolves to an empty pixel box")
    return box


def _parse_band(text: str) -> tuple[float, float]:
    parts = [part.strip() for part in text.split(",")]
    if len(parts) != 2:
        raise ValueError("--vertical-band must be low,high")
    try:
        low, high = (float(part) for part in parts)
    except ValueError as exc:
        raise ValueError("--vertical-band values must be numbers") from exc
    if not 0.0 <= low < high <= 1.0:
        raise ValueError("--vertical-band must satisfy 0 <= low < high <= 1")
    return low, high


def _build_detector(
    name: str,
    config: AnprConfig | None,
    *,
    model: str | None = None,
    conf: float | None = None,
) -> PlateDetector:
    if config is not None and config.detector.backend == name:
        return create_detector_from_config(config, model=model, conf=conf)
    threshold = conf if conf is not None else 0.30
    if name == "fast_alpr":
        return create_plate_detector(name, model=model, conf_thresh=threshold)
    if name == "mirage":
        return create_plate_detector(name, weights=model, conf=threshold)
    return create_plate_detector(name)


def _build_ocr(
    name: str,
    config: AnprConfig | None,
    *,
    variant: str | None = None,
) -> PlateOcr:
    if config is not None and config.ocr.backend == name:
        return create_ocr_from_config(config, variant=variant)
    if name == "rapidocr":
        return create_plate_ocr(name, text_score=0.30)
    return create_plate_ocr(name)


def _quality_from_config(
    config: AnprConfig | None,
    *,
    disabled: bool,
) -> QualityThresholds:
    if disabled:
        return QualityThresholds(
            min_width_px=1,
            min_height_px=1,
            min_sharpness=0.0,
            min_brightness=0.0,
            max_brightness=255.0,
            min_aspect=0.01,
            max_aspect=100.0,
        )
    if config is None:
        return QualityThresholds()
    quality = config.quality
    return QualityThresholds(
        min_width_px=quality.min_width_px,
        min_height_px=quality.min_height_px,
        min_sharpness=quality.min_sharpness,
        min_brightness=quality.brightness[0],
        max_brightness=quality.brightness[1],
        min_aspect=quality.aspect[0],
        max_aspect=quality.aspect[1],
    )


def _search_from_config(
    config: AnprConfig | None,
    *,
    band: tuple[float, float] | None = None,
) -> SearchPolicy:
    if config is None:
        return SearchPolicy(vertical_band=band)
    return SearchPolicy(
        vehicle_pad_pct=config.search.vehicle_pad_pct,
        vertical_band=band if band is not None else config.search.vertical_band,
        imgsz_min=config.detector.imgsz_min,
        imgsz_max=config.detector.imgsz_max,
    )


def _schedule_from_config(config: AnprConfig | None) -> SchedulePolicy:
    if config is None:
        return SchedulePolicy()
    return SchedulePolicy(
        detect_every_n_samples=config.schedule.detect_every_n_samples,
        ocr_min_interval_s=config.schedule.ocr_min_interval_s,
        max_ocr_per_track=config.schedule.max_ocr_per_track,
    )


def _consensus_from_config(config: AnprConfig | None) -> ConsensusPolicy:
    if config is None:
        return ConsensusPolicy()
    return ConsensusPolicy(
        min_frames=config.consensus.min_frames,
        min_agreement=config.consensus.min_agreement,
        min_weight=config.consensus.min_weight,
        char_vote=config.consensus.char_vote,
        buffer_cap=config.consensus.buffer_cap,
        stop_after_confirmed_extra=config.schedule.stop_after_confirmed_extra,
    )


def _read_image(path: str) -> NDArray[np.uint8]:
    image = cv2.imread(str(Path(path).expanduser()), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"cannot decode image: {path}")
    return cast(NDArray[np.uint8], image)


def _ocr_crop(
    ocr: PlateOcr,
    crop: NDArray[np.uint8],
    preprocess: PreprocessConfig,
) -> tuple[str, float, dict[str, object]]:
    prepared = preprocess_plate(crop, preprocess)
    results = [ocr.recognize(part) for part in prepared.crops]
    raw = "".join(result.text for result in results)
    confidence = min((result.confidence for result in results), default=0.0)
    return (
        raw,
        confidence,
        {
            "angle": round(prepared.angle, 2),
            "two_line": prepared.two_line,
            "clahe": prepared.clahe,
            "crops": len(prepared.crops),
        },
    )


def _cmd_check(args: argparse.Namespace) -> int:
    config_path = _config_path(args)
    config = _load_config(args)
    manifest = Path(__file__).resolve().parents[4] / "models" / "manifest.yaml"
    payload: dict[str, Any] = {
        "module": "ingrav.capabilities.anpr",
        "version": __version__,
        "python": sys.version.split()[0],
        "opencv": cv2.__version__,
        "hardware": hardware_summary(),
        "backends": {
            "detectors": list(available_plate_detectors()),
            "ocr": list(available_plate_ocr()),
        },
        "packages": {
            name: {
                "module_available": _module_available(module),
                "version": _package_version(distribution),
            }
            for name, (module, distribution) in _PACKAGES.items()
        },
        "config": (
            {
                "path": config_path,
                "enabled": config.enabled if config else None,
                "detector": config.detector.backend if config else None,
                "ocr": config.ocr.backend if config else None,
            }
            if config is not None
            else None
        ),
        "models_manifest": {
            "path": str(manifest),
            "present": manifest.is_file(),
        },
    }
    print(json.dumps(payload, indent=2))
    return 0


def _cmd_read(args: argparse.Namespace) -> int:
    image = _read_image(args.image)
    config = _load_config(args)
    name = args.ocr or (config.ocr.backend if config else "fake")
    ocr = _build_ocr(name, config, variant=args.variant)
    preprocess = PreprocessConfig(clahe=bool(args.clahe))
    codes = load_state_codes()
    try:
        ocr.load()
        raw, confidence, preprocess_info = _ocr_crop(ocr, image, preprocess)
        info = dict(ocr.info)
    finally:
        ocr.unload()
    correction = correct_confusables(raw, codes)
    payload = {
        "module": "ingrav.capabilities.anpr",
        "backend": ocr.name,
        "text_raw": raw,
        "text_normalised": correction.text,
        "valid_format": correction.format.kind,
        "corrected": correction.corrected,
        "confidence": round(confidence, 4),
        "preprocess": preprocess_info,
        "info": info,
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(correction.text)
    return 0


def _cmd_detect(args: argparse.Namespace) -> int:
    image = _read_image(args.image)
    height, width = image.shape[:2]
    config = _load_config(args)
    detector_name = args.detector or (config.detector.backend if config else "fake")
    ocr_name = args.ocr or (config.ocr.backend if config else "fake")
    detector = _build_detector(detector_name, config, model=args.model, conf=args.conf)
    ocr = None if ocr_name == "none" else _build_ocr(ocr_name, config)
    roi = _roi_pixels(args.roi, width, height)
    band = _parse_band(args.vertical_band) if args.vertical_band else None
    policy = _search_from_config(config, band=band)
    if band is None and args.roi is not None:
        policy = SearchPolicy(
            vehicle_pad_pct=0.0,
            vertical_band=None,
            imgsz_min=policy.imgsz_min,
            imgsz_max=policy.imgsz_max,
        )
    region = search_region(roi, padded_roi=roi, frame_w=width, frame_h=height, policy=policy)
    thresholds = _quality_from_config(config, disabled=bool(args.no_quality_gate))
    preprocess = PreprocessConfig(clahe=bool(args.clahe))
    codes = load_state_codes()

    plates: list[dict[str, object]] = []
    rendered: list[RenderPlate] = []
    try:
        detector.load()
        if ocr is not None:
            ocr.load()
        if region is not None:
            raw_detections = detector.detect(region.crop(image), imgsz=region.imgsz)
            for detection in raw_detections:
                frame_box = clip_region_box(
                    detection.box,
                    region,
                    frame_w=width,
                    frame_h=height,
                )
                if frame_box is None:
                    continue
                plate_crop = image[frame_box.y0 : frame_box.y1, frame_box.x0 : frame_box.x1]
                quality = gate_crop(plate_crop, thresholds)
                text = ""
                confidence = 0.0
                valid_format = "none"
                corrected = False
                if quality.passed and ocr is not None:
                    try:
                        ocr_crop = crop_with_margin(
                            image,
                            (frame_box.x0, frame_box.y0, frame_box.x1, frame_box.y1),
                            preprocess.margin_pct,
                        )
                    except ValueError:
                        ocr_crop = plate_crop
                    raw, confidence, _ = _ocr_crop(ocr, ocr_crop, preprocess)
                    correction = correct_confusables(raw, codes)
                    text = correction.text
                    valid_format = correction.format.kind
                    corrected = correction.corrected
                plates.append(
                    {
                        "box": [frame_box.x0, frame_box.y0, frame_box.x1, frame_box.y1],
                        "det_confidence": round(detection.confidence, 4),
                        "text_normalised": text,
                        "valid_format": valid_format,
                        "corrected": corrected,
                        "ocr_confidence": round(confidence, 4),
                        "quality": {
                            "passed": quality.passed,
                            "reasons": list(quality.reasons),
                            "width_px": quality.width_px,
                            "height_px": quality.height_px,
                            "sharpness": round(quality.sharpness, 2),
                            "brightness": round(quality.brightness, 2),
                        },
                    }
                )
                rendered.append(
                    RenderPlate(
                        box=frame_box,
                        text=text or None,
                        confidence=confidence,
                        status="detected" if quality.passed else "unreadable",
                    )
                )
    finally:
        if ocr is not None:
            with suppress(Exception):
                ocr.unload()
        with suppress(Exception):
            detector.unload()

    annotated = render_anpr(
        image,
        roi=roi,
        search_boxes=[region.rect] if region is not None else [],
        plates=rendered,
        title=f"{detector.name} + {ocr.name if ocr else 'detector-only'} | {len(plates)} plate(s)",
    )
    out = Path(args.out).expanduser() if args.out else None
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        save_image(out / "annotated.jpg", annotated)
        (out / "plates.json").write_text(
            json.dumps(
                {
                    "module": "ingrav.capabilities.anpr",
                    "image": str(Path(args.image).expanduser()),
                    "detector": detector_name,
                    "ocr": ocr_name,
                    "roi": [roi.x0, roi.y0, roi.x1, roi.y1],
                    "plates": plates,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    print(
        json.dumps(
            {
                "plates": len(plates),
                "passed_quality": sum(
                    1
                    for plate in plates
                    if isinstance(plate.get("quality"), dict)
                    and cast(dict[str, object], plate["quality"]).get("passed") is True
                ),
                "out": str(out) if out is not None else None,
            }
        )
    )
    return 0


def _source_value(source: str) -> str | int:
    text = source.strip()
    return int(text) if text.isdigit() else text


def _run_row(reading: PlateReading) -> dict[str, object]:
    return {
        "track_id": reading.track_id,
        "text_final": reading.text_final,
        "status": reading.status.value,
        "confidence": round(reading.confidence, 4),
        "valid_format": reading.valid_format,
        "frames_used": reading.frames_used,
        "agreement": round(reading.agreement, 4),
        "first_seen": reading.first_seen.isoformat() if reading.first_seen else "",
        "last_seen": reading.last_seen.isoformat() if reading.last_seen else "",
    }


def _write_run_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(_RUN_COLUMNS), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in _RUN_COLUMNS})


def _cmd_run(args: argparse.Namespace) -> int:
    if args.max_frames < 1:
        raise ValueError("--max-frames must be >= 1")
    if args.every < 1:
        raise ValueError("--every must be >= 1")
    config = _load_config(args)
    detector_name = args.detector or (config.detector.backend if config else "fake")
    ocr_name = args.ocr or (config.ocr.backend if config else "fake")
    if ocr_name == "none":
        raise ValueError("run requires an OCR backend")
    detector = _build_detector(detector_name, config, model=args.model, conf=args.conf)
    ocr = _build_ocr(ocr_name, config)

    source = _source_value(args.source)
    if isinstance(source, str) and source.startswith("rtsp://"):
        os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")
    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        capture.release()
        raise ValueError(f"cannot open source: {args.source}")
    codes = load_state_codes()
    processed = 0
    last_image: NDArray[np.uint8] | None = None
    readings: list[PlateReading] = []
    stats: dict[str, object] = {}
    frame_index = 0
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    if fps <= 0 or not np.isfinite(fps):
        fps = 10.0
    started = datetime.now(timezone.utc)
    roi: PRect | None = None
    service: AnprService | None = None
    try:
        while processed < args.max_frames:
            ok, frame = capture.read()
            if not ok or frame is None:
                break
            image = cast(NDArray[np.uint8], frame)
            height, width = image.shape[:2]
            if roi is None:
                roi = _roi_pixels(args.roi, width, height)
                pipeline = AnprPipeline(
                    detector,
                    ocr,
                    padded_roi=roi,
                    state_codes=codes,
                    quality=_quality_from_config(config, disabled=bool(args.no_quality_gate)),
                    search=_search_from_config(config),
                    preprocess=PreprocessConfig(clahe=bool(args.clahe)),
                    schedule=_schedule_from_config(config),
                )
                service = AnprService(
                    pipeline,
                    state_codes=codes,
                    consensus=_consensus_from_config(config),
                )
                service.pipeline.load()
            assert service is not None
            if frame_index % args.every == 0:
                ts = started + timedelta(seconds=processed / fps)
                frame_ref = FrameRef(
                    camera_id=CAMERA_ID,
                    frame_seq=frame_index,
                    ts=ts,
                    image_bgr=image,
                )
                vehicle = TrackedVehicle(
                    camera_id=CAMERA_ID,
                    frame_seq=frame_index,
                    ts=ts,
                    track_id=0,
                    class_name="vehicle",
                    confidence=1.0,
                    box=roi,
                )
                readings = list(service.process(frame_ref, [vehicle]))
                last_image = image
                processed += 1
            frame_index += 1
        if service is None:
            raise ValueError(f"no frames could be read from {args.source!r}")
        final_ts = started + timedelta(seconds=max(processed, 1) / fps)
        final = service.finalise_all(fallback_ts=final_ts)
        stats = service.stats.snapshot()
        readings = list(final)
    finally:
        if service is not None:
            service.pipeline.unload()
        capture.release()

    out = Path(args.out).expanduser() if args.out else None
    rows = [_run_row(reading) for reading in readings]
    payload = {
        "module": "ingrav.capabilities.anpr",
        "source": args.source,
        "detector": detector_name,
        "ocr": ocr_name,
        "roi": [roi.x0, roi.y0, roi.x1, roi.y1] if roi is not None else None,
        "frames_processed": processed,
        "readings": rows,
        "stats": stats,
        "note": "single ROI pseudo-track until the application wires vehicle tracks",
    }
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        (out / "plates.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        _write_run_csv(out / "plates.csv", rows)
        if last_image is not None and roi is not None:
            save_image(
                out / "last_frame.jpg", render_anpr(last_image, roi=roi, title="ANPR CLI run")
            )
    print(
        json.dumps(
            {
                "frames_processed": processed,
                "readings": len(rows),
                "out": str(out) if out is not None else None,
            }
        )
    )
    return 0


def _clahe_modes(value: str) -> tuple[bool, ...]:
    if value == "off":
        return (False,)
    if value == "on":
        return (True,)
    return (False, True)


def _band_modes(
    value: str,
    explicit: tuple[float, float] | None,
    config: AnprConfig | None,
) -> tuple[tuple[float, float] | None, ...]:
    configured = explicit or (config.search.vertical_band if config else None) or (0.3, 1.0)
    if value == "off":
        return (None,)
    if value == "on":
        return (configured,)
    return (None, configured)


def _cmd_benchmark(args: argparse.Namespace) -> int:
    config = _load_config(args)
    samples = load_plate_samples(args.crops, args.labels)
    band_explicit = _parse_band(args.vertical_band) if args.vertical_band else None
    ocr_names = args.ocr or [config.ocr.backend if config else "fake"]
    variants: list[str | None] = args.variant or [None]
    ocr_cases: list[OcrCase] = []
    for name in ocr_names:
        for variant in variants:
            for clahe in _clahe_modes(args.clahe):
                ocr = _build_ocr(name, config, variant=variant)
                model = str(ocr.info.get("model") or ocr.name)
                case_name = f"{ocr.name}[{model}]"
                if clahe:
                    case_name += "+clahe"
                ocr_cases.append(
                    OcrCase(
                        name=case_name,
                        ocr=ocr,
                        preprocess=PreprocessConfig(clahe=clahe),
                    )
                )
    detector_cases: list[DetectorCase] = []
    for name in args.detector:
        for band in _band_modes(args.band, band_explicit, config):
            detector = _build_detector(name, config)
            case_name = detector.name
            if band is not None:
                case_name += f"+band[{band[0]:g},{band[1]:g}]"
            detector_cases.append(
                DetectorCase(
                    name=case_name,
                    detector=detector,
                    policy=_search_from_config(config, band=band),
                )
            )

    report = run_benchmark(
        samples,
        ocr_cases=ocr_cases,
        detector_cases=detector_cases,
        image_root=args.crops,
        labels_path=args.labels,
        min_width_px=args.min_width_px,
        iou_threshold=args.iou,
    )
    if args.json:
        print(f"JSON report: {report.write_json(args.json)}")
    if args.markdown:
        print(f"Markdown report: {report.write_markdown(args.markdown)}")
    if not args.quiet:
        print(report.to_markdown())
    failed = [run for run in report.ocr_runs if run.error] + [
        run for run in report.detector_runs if run.error
    ]
    if failed and args.strict:
        return 1
    return 0


def _as_utc_iso(value: str | None, flag: str) -> str | None:
    if value is None:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"{flag} must be an ISO-8601 timestamp: {value}") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"{flag} must include a timezone offset")
    return parsed.astimezone(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _cmd_plates(args: argparse.Namespace) -> int:
    rows, next_cursor = list_plate_rows(
        args.db,
        statuses=tuple(args.status or ()),
        text_query=args.text,
        camera_id=args.camera,
        from_ts=_as_utc_iso(args.since, "--since"),
        to_ts=_as_utc_iso(args.until, "--until"),
        limit=args.limit,
        before_plate_id=args.before,
    )
    if args.format == "json":
        print(
            json.dumps(
                {
                    "module": "ingrav.capabilities.anpr",
                    "database": str(Path(args.db).expanduser()),
                    "plates": rows,
                    "next_before_plate_id": next_cursor,
                },
                indent=2,
            )
        )
        return 0
    if args.format == "csv":
        print(export_rows(rows, fmt="csv"), end="")
        return 0
    if not rows:
        print("no plates")
        return 0
    columns = (
        ("plate_id", "ID"),
        ("text_final", "PLATE"),
        ("camera_id", "CAMERA"),
        ("status", "STATUS"),
        ("confidence", "CONF"),
        ("sightings", "SEEN"),
        ("first_seen", "FIRST SEEN"),
        ("vehicle_class", "VEHICLE"),
    )
    widths = {
        key: max(len(label), *(len(str(row.get(key) or "")) for row in rows))
        for key, label in columns
    }
    print("  ".join(label.ljust(widths[key]) for key, label in columns))
    for row in rows:
        print("  ".join(str(row.get(key) or "").ljust(widths[key]) for key, _ in columns))
    if next_cursor is not None:
        print(f"next page: --before {next_cursor}")
    return 0


def _cmd_export(args: argparse.Namespace) -> int:
    text = export_plate_records(args.db, fmt=args.format)
    if args.out:
        target = Path(args.out).expanduser()
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
        print(f"wrote {target}")
    else:
        print(text, end="")
    return 0


def _add_common_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--config",
        default=None,
        help="Module 02 YAML config (default: $ANPR_CONFIG or config/anpr.yaml)",
    )


def _add_backend_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--detector", default=None, help="plate detector backend name")
    parser.add_argument("--ocr", default=None, help="OCR backend name ('none' for detect-only)")
    parser.add_argument("--model", default=None, help="detector model name or weights path")
    parser.add_argument("--conf", type=float, default=None, help="detector confidence threshold")
    parser.add_argument("--clahe", action="store_true", help="enable CLAHE in plate preprocessing")


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser; exposed for tests."""
    parser = argparse.ArgumentParser(prog="anpr-core", description="Module 02 — ANPR")
    parser.add_argument("--verbose", action="store_true", help="enable debug logging")
    sub = parser.add_subparsers(dest="command", required=True)

    check = sub.add_parser("check", help="report backends, packages, hardware and config")
    _add_common_options(check)
    check.set_defaults(func=_cmd_check)

    read = sub.add_parser("read", help="OCR and normalise one plate crop")
    _add_common_options(read)
    read.add_argument("--image", required=True, help="plate crop image")
    read.add_argument("--ocr", default=None, help="OCR backend name")
    read.add_argument("--variant", default=None, help="OCR model variant")
    read.add_argument("--clahe", action="store_true", help="enable CLAHE")
    read.add_argument("--json", action="store_true", help="emit the full JSON result")
    read.set_defaults(func=_cmd_read)

    detect = sub.add_parser("detect", help="detect and read every plate in a still")
    _add_common_options(detect)
    _add_backend_options(detect)
    detect.add_argument("--image", required=True, help="full frame image")
    detect.add_argument(
        "--out", default=None, help="output directory for annotated.jpg/plates.json"
    )
    detect.add_argument("--roi", default=None, help="search ROI as normalised x,y,w,h")
    detect.add_argument("--vertical-band", default=None, help="optional vertical prior low,high")
    detect.add_argument(
        "--no-quality-gate",
        action="store_true",
        help="disable the quality gate (plumbing/tests only)",
    )
    detect.set_defaults(func=_cmd_detect)

    run = sub.add_parser("run", help="process a clip into a plate list (pseudo-track)")
    _add_common_options(run)
    _add_backend_options(run)
    run.add_argument("--source", required=True, help="video file, RTSP URL or webcam index")
    run.add_argument("--out", default=None, help="output directory")
    run.add_argument("--roi", default=None, help="normalised x,y,w,h (default: full frame)")
    run.add_argument("--max-frames", type=int, default=300, help="frame cap (default: 300)")
    run.add_argument("--every", type=int, default=1, help="process every Nth frame")
    run.add_argument(
        "--no-quality-gate",
        action="store_true",
        help="disable the quality gate (plumbing/tests only)",
    )
    run.set_defaults(func=_cmd_run)

    bench = sub.add_parser("benchmark", help="compare OCR/detector cases on identical samples")
    _add_common_options(bench)
    bench.add_argument("--crops", required=True, help="image root referenced by labels")
    bench.add_argument("--labels", required=True, help="labels CSV")
    bench.add_argument(
        "--ocr",
        action="append",
        default=None,
        help="OCR backend name; repeat for a comparison",
    )
    bench.add_argument(
        "--detector",
        action="append",
        default=[],
        help="plate detector backend name; repeat for a comparison",
    )
    bench.add_argument(
        "--variant",
        action="append",
        default=None,
        help="OCR model variant; repeat for a comparison",
    )
    bench.add_argument("--clahe", choices=("off", "on", "both"), default="off", help="CLAHE A/B")
    bench.add_argument(
        "--band",
        choices=("off", "on", "both"),
        default="off",
        help="vertical-band A/B for detector cases",
    )
    bench.add_argument("--vertical-band", default=None, help="band low,high (default 0.3,1.0)")
    bench.add_argument("--min-width-px", type=int, default=64, help="legible width gate")
    bench.add_argument("--iou", type=float, default=0.5, help="detection match IoU threshold")
    bench.add_argument("--json", default=None, help="write the full JSON report")
    bench.add_argument("--markdown", default=None, help="write the Markdown report")
    bench.add_argument("--quiet", action="store_true", help="do not print the report")
    bench.add_argument("--strict", action="store_true", help="non-zero exit on load failure")
    bench.set_defaults(func=_cmd_benchmark)

    plates = sub.add_parser("plates", help="list plate_records with filters and paging")
    plates.add_argument("--db", default="data/industrial_vision.db", help="SQLite database path")
    plates.add_argument(
        "--status",
        action="append",
        choices=("confirmed", "provisional", "unreadable", "manual"),
        default=None,
        help="filter by status (repeatable)",
    )
    plates.add_argument("--camera", default=None, help="filter by camera id")
    plates.add_argument("--text", default=None, help="prefix search on the final plate text")
    plates.add_argument("--since", default=None, help="include plates last seen at/after ISO time")
    plates.add_argument(
        "--until", default=None, help="include plates first seen at/before ISO time"
    )
    plates.add_argument("--limit", type=int, default=50, help="page size (1..500)")
    plates.add_argument("--before", type=int, default=None, help="cursor: plate_id < value")
    plates.add_argument("--format", choices=("table", "json", "csv"), default="table")
    plates.set_defaults(func=_cmd_plates)

    export = sub.add_parser("export", help="export plate_records as CSV or JSONL")
    export.add_argument("--db", default="data/industrial_vision.db", help="SQLite database path")
    export.add_argument("--format", choices=("csv", "jsonl"), default="csv")
    export.add_argument("--out", default=None, help="output file (default: stdout)")
    export.set_defaults(func=_cmd_export)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the CLI and return a process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    logging.getLogger("open_image_models").setLevel(logging.WARNING)
    try:
        return int(args.func(args))
    except (
        AnprError,
        FileNotFoundError,
        NotADirectoryError,
        ValueError,
        RuntimeError,
        OSError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
