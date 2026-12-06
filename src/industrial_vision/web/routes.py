"""HTTP routes for live preview, ROI editing, plate list and camera health."""

from __future__ import annotations

import json
import logging
import queue
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path as FilePath
from typing import Annotated

from fastapi import APIRouter, HTTPException, Path, Query, Request, Response
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from anpr_core.types import PlateAuditEntry
from industrial_vision.anpr.store import PlateListFilters, PlateStoreError
from industrial_vision.detection.settings import MonitorConfig
from industrial_vision.engine import VisionEngine
from industrial_vision.roi.roi_config import ROIConfig
from industrial_vision.roi.roi_store import ROIState, ROIStoreError
from industrial_vision.web.mjpeg import mjpeg_response
from ingrav_contracts.types import PlateRecord, PlateStatus

LOGGER = logging.getLogger(__name__)

router = APIRouter()

CameraId = Annotated[str, Path(pattern=r"^[A-Za-z][A-Za-z0-9_-]*$")]
PlateId = Annotated[int, Path(ge=1)]
_PLATE_STATUSES = {status.value for status in PlateStatus}
_SSE_POLL_S = 15.0


class PlateCorrection(BaseModel):
    """Manual correction payload for one plate row."""

    model_config = ConfigDict(extra="forbid")

    text_final: str = Field(min_length=1, max_length=32)
    note: str | None = Field(default=None, max_length=500)


class PlateMerge(BaseModel):
    """Merge one plate row into another."""

    model_config = ConfigDict(extra="forbid")

    into: int = Field(gt=0)


def _engine(request: Request) -> VisionEngine:
    engine: VisionEngine = request.app.state.engine
    return engine


def _require_camera(engine: VisionEngine, camera_id: str) -> None:
    try:
        engine.camera_config(camera_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"unknown camera: {camera_id}") from exc


def _roi_payload(engine: VisionEngine, camera_id: str, state: ROIState) -> dict[str, object]:
    camera = engine.camera_config(camera_id)
    return {
        "camera_id": camera_id,
        "version": state.version,
        "roi": state.roi.model_dump(mode="json"),
        "default_roi": camera.default_roi.model_dump(mode="json"),
        "frame": {"width": state.frame_w, "height": state.frame_h},
        "updated_at": state.created_at,
    }


def _store_failure(camera_id: str, exc: ROIStoreError) -> HTTPException:
    LOGGER.error("ROI persistence failed: camera=%s error=%s", camera_id, exc)
    return HTTPException(status_code=503, detail="could not persist ROI configuration")


@router.get("/api/cameras")
def list_cameras(request: Request) -> JSONResponse:
    """List configured cameras and their connection state."""
    payload = _engine(request).camera_list()
    return JSONResponse(content=payload, headers={"Cache-Control": "no-store"})


@router.get("/api/health")
def health(request: Request) -> JSONResponse:
    """Return engine and camera health."""
    payload = _engine(request).health()
    return JSONResponse(content=payload, headers={"Cache-Control": "no-store"})


@router.get("/api/frame/{camera_id}.jpg")
def latest_frame(request: Request, camera_id: CameraId) -> Response:
    """Return the latest raw frame as a JPEG still."""
    engine = _engine(request)
    _require_camera(engine, camera_id)
    frame = engine.frame_jpeg(camera_id)
    if frame is None:
        raise HTTPException(status_code=503, detail="no frame available yet")
    return Response(
        content=frame.data,
        media_type="image/jpeg",
        headers={
            "Cache-Control": "no-store",
            "X-Frame-Seq": str(frame.seq),
            "X-Frame-Age-Ms": str(round(frame.age_s * 1000)),
        },
    )


@router.get("/stream/{camera_id}.mjpg")
def mjpeg(
    request: Request,
    camera_id: CameraId,
    overlay: Annotated[bool, Query(description="Draw ROI and crop overlays")] = True,
) -> StreamingResponse:
    """Stream the annotated preview as multipart MJPEG."""
    engine = _engine(request)
    _require_camera(engine, camera_id)
    return mjpeg_response(engine.mjpeg_stream(camera_id, overlay=overlay))


@router.get("/api/cameras/{camera_id}/roi")
def get_roi(request: Request, camera_id: CameraId) -> JSONResponse:
    """Return the active ROI plus its version and the camera default."""
    engine = _engine(request)
    _require_camera(engine, camera_id)
    payload = _roi_payload(engine, camera_id, engine.roi_state(camera_id))
    return JSONResponse(content=payload, headers={"Cache-Control": "no-store"})


@router.put("/api/cameras/{camera_id}/roi")
def put_roi(request: Request, camera_id: CameraId, roi: ROIConfig) -> JSONResponse:
    """Validate, version and hot-apply a new ROI."""
    engine = _engine(request)
    _require_camera(engine, camera_id)
    try:
        state = engine.apply_roi(camera_id, roi)
    except ROIStoreError as exc:
        raise _store_failure(camera_id, exc) from exc
    return JSONResponse(content=_roi_payload(engine, camera_id, state))


@router.post("/api/cameras/{camera_id}/roi/reset")
def reset_roi(request: Request, camera_id: CameraId) -> JSONResponse:
    """Restore the camera's configured default ROI as a new version."""
    engine = _engine(request)
    _require_camera(engine, camera_id)
    try:
        state = engine.reset_roi(camera_id)
    except ROIStoreError as exc:
        raise _store_failure(camera_id, exc) from exc
    return JSONResponse(content=_roi_payload(engine, camera_id, state))


@router.post("/api/cameras/{camera_id}/arm")
def arm(request: Request, camera_id: CameraId) -> JSONResponse:
    """Enable detection for a camera."""
    return _set_armed(request, camera_id, True)


@router.post("/api/cameras/{camera_id}/disarm")
def disarm(request: Request, camera_id: CameraId) -> JSONResponse:
    """Disable detection for a camera."""
    return _set_armed(request, camera_id, False)


def _set_armed(request: Request, camera_id: str, enabled: bool) -> JSONResponse:
    engine = _engine(request)
    _require_camera(engine, camera_id)
    try:
        state = engine.set_armed(camera_id, enabled)
    except ROIStoreError as exc:
        raise _store_failure(camera_id, exc) from exc
    return JSONResponse(content=_roi_payload(engine, camera_id, state))


@router.get("/api/cameras/{camera_id}/monitor")
def get_monitor(request: Request, camera_id: CameraId) -> JSONResponse:
    """Return the monitored classes and score floor for a camera."""
    engine = _engine(request)
    _require_camera(engine, camera_id)
    monitor = engine.monitor(camera_id)
    return JSONResponse(
        content={"camera_id": camera_id, "monitor": monitor.model_dump(mode="json")},
        headers={"Cache-Control": "no-store"},
    )


@router.put("/api/cameras/{camera_id}/monitor")
def put_monitor(
    request: Request,
    camera_id: CameraId,
    monitor: MonitorConfig,
) -> JSONResponse:
    """Validate and hot-apply the monitored classes and score floor."""
    engine = _engine(request)
    _require_camera(engine, camera_id)
    try:
        saved = engine.set_monitor(camera_id, monitor)
    except ROIStoreError as exc:
        raise _store_failure(camera_id, exc) from exc
    return JSONResponse(
        content={"camera_id": camera_id, "monitor": saved.model_dump(mode="json")},
        headers={"Cache-Control": "no-store"},
    )


@router.get("/api/cameras/{camera_id}/detections")
def get_detections(request: Request, camera_id: CameraId) -> JSONResponse:
    """Return the newest live detection snapshot for a camera."""
    engine = _engine(request)
    _require_camera(engine, camera_id)
    payload = engine.detection_state(camera_id).to_dict()
    payload["camera_id"] = camera_id
    return JSONResponse(content=payload, headers={"Cache-Control": "no-store"})


# -- plate list ---------------------------------------------------------
def _require_anpr(engine: VisionEngine) -> None:
    if not engine.anpr_enabled:
        raise HTTPException(status_code=404, detail="ANPR is disabled")


def _iso_utc(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _plate_payload(record: PlateRecord) -> dict[str, object]:
    return {
        "plate_id": record.plate_id,
        "camera_id": record.camera_id,
        "text_auto": record.text_auto,
        "text_final": record.text_final,
        "status": record.status.value,
        "confidence": round(record.confidence, 4),
        "sightings": record.sightings,
        "track_ids": list(record.track_ids),
        "first_seen": _iso_utc(record.first_seen),
        "last_seen": _iso_utc(record.last_seen),
        "vehicle_class": record.vehicle_class,
        "event_id": record.event_id,
        "alternatives": [
            {"text": text, "confidence": round(confidence, 4)}
            for text, confidence in record.alternatives
        ],
        "plate_crop_url": (
            f"/api/plates/{record.plate_id}/plate.jpg" if record.best_plate_crop else None
        ),
        "vehicle_crop_url": (
            f"/api/plates/{record.plate_id}/vehicle.jpg" if record.best_vehicle_crop else None
        ),
        "possible_duplicate_of": record.possible_duplicate_of,
        "merged_into": record.merged_into,
        "corrected_by": record.corrected_by,
        "corrected_at": _iso_utc(record.corrected_at) if record.corrected_at else None,
    }


def _audit_payload(entry: PlateAuditEntry) -> dict[str, object]:
    return {
        "action": entry.action,
        "old_value": entry.old_value,
        "new_value": entry.new_value,
        "actor": entry.actor,
        "ts": _iso_utc(entry.ts),
    }


def _parse_timestamp(value: str | None, field: str) -> datetime | None:
    if value is None or not value.strip():
        return None
    text = value.strip()
    if text.endswith("Z"):
        text = f"{text[:-1]}+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError as exc:
        raise HTTPException(
            status_code=422, detail=f"{field} must be an ISO-8601 timestamp"
        ) from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _parse_statuses(values: list[str] | None) -> tuple[PlateStatus, ...]:
    parsed: list[PlateStatus] = []
    for value in values or ():
        for part in value.split(","):
            name = part.strip().lower()
            if not name:
                continue
            if name not in _PLATE_STATUSES:
                raise HTTPException(status_code=422, detail=f"unknown plate status: {name}")
            status = PlateStatus(name)
            if status not in parsed:
                parsed.append(status)
    return tuple(parsed)


def _plate_http_error(exc: PlateStoreError) -> HTTPException:
    message = str(exc)
    if "not found" in message:
        return HTTPException(status_code=404, detail=message)
    return HTTPException(status_code=409, detail=message)


@router.get("/api/plates")
def list_plates(
    request: Request,
    status: Annotated[list[str] | None, Query(description="repeatable or comma-separated")] = None,
    q: Annotated[str | None, Query(max_length=32)] = None,
    from_ts: Annotated[str | None, Query(alias="from")] = None,
    to_ts: Annotated[str | None, Query(alias="to")] = None,
    camera: Annotated[str | None, Query()] = None,
    limit: Annotated[int, Query(ge=1, le=500)] = 50,
    before: Annotated[int | None, Query(ge=1)] = None,
) -> JSONResponse:
    """List and filter plate rows, newest first."""
    engine = _engine(request)
    _require_anpr(engine)
    if camera is not None:
        _require_camera(engine, camera)
    filters = PlateListFilters(
        status=_parse_statuses(status),
        text_query=q.strip() if q and q.strip() else None,
        camera_id=camera,
        from_ts=_parse_timestamp(from_ts, "from"),
        to_ts=_parse_timestamp(to_ts, "to"),
        limit=limit,
        before_plate_id=before,
    )
    try:
        result = engine.list_plates(filters)
    except PlateStoreError as exc:
        raise HTTPException(status_code=503, detail="plate registry unavailable") from exc
    payload = {
        "items": [_plate_payload(record) for record in result.rows],
        "next_before_plate_id": result.next_before_plate_id,
    }
    return JSONResponse(content=payload, headers={"Cache-Control": "no-store"})


@router.get("/api/plates/export.csv")
def export_plates_csv(request: Request) -> Response:
    """Export every plate row as CSV."""
    engine = _engine(request)
    _require_anpr(engine)
    try:
        content = engine.export_plates("csv")
    except (PlateStoreError, OSError, ValueError) as exc:
        LOGGER.error("Plate CSV export failed: %s", exc)
        raise HTTPException(status_code=503, detail="plate registry unavailable") from exc
    return Response(
        content=content,
        media_type="text/csv",
        headers={
            "Content-Disposition": 'attachment; filename="plates.csv"',
            "Cache-Control": "no-store",
        },
    )


@router.get("/api/plates/export.jsonl")
def export_plates_jsonl(request: Request) -> Response:
    """Export every plate row as JSON Lines."""
    engine = _engine(request)
    _require_anpr(engine)
    try:
        content = engine.export_plates("jsonl")
    except (PlateStoreError, OSError, ValueError) as exc:
        LOGGER.error("Plate JSONL export failed: %s", exc)
        raise HTTPException(status_code=503, detail="plate registry unavailable") from exc
    return Response(
        content=content,
        media_type="application/x-ndjson",
        headers={
            "Content-Disposition": 'attachment; filename="plates.jsonl"',
            "Cache-Control": "no-store",
        },
    )


@router.get("/api/stream/plates")
def stream_plates(request: Request) -> StreamingResponse:
    """Stream live plate updates as Server-Sent Events."""
    engine = _engine(request)
    _require_anpr(engine)
    bus = engine.event_bus
    if bus is None:
        raise HTTPException(status_code=404, detail="ANPR is disabled")
    try:
        channel = bus.subscribe()
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail="too many plate stream subscribers") from exc

    def events() -> Iterator[bytes]:
        try:
            while True:
                try:
                    event = channel.queue.get(timeout=_SSE_POLL_S)
                except queue.Empty:
                    yield b": keepalive\n\n"
                    continue
                if event is None:
                    return
                data = json.dumps(event.payload, separators=(",", ":"), default=str)
                yield (f"id: {event.seq}\nevent: {event.event_name}\ndata: {data}\n\n".encode())
        finally:
            bus.unsubscribe(channel)
            channel.close()

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )


@router.get("/api/anpr/health")
def anpr_health(request: Request) -> JSONResponse:
    """Return ANPR queue, reject and registry health."""
    engine = _engine(request)
    _require_anpr(engine)
    return JSONResponse(content=engine.anpr_health(), headers={"Cache-Control": "no-store"})


@router.get("/api/plates/{plate_id}")
def get_plate(request: Request, plate_id: PlateId) -> JSONResponse:
    """Return one plate row with alternatives, evidence URLs and audit trail."""
    engine = _engine(request)
    _require_anpr(engine)
    try:
        record = engine.get_plate(plate_id)
        audit = engine.audit_plates(plate_id) if record is not None else ()
    except PlateStoreError as exc:
        raise HTTPException(status_code=503, detail="plate registry unavailable") from exc
    if record is None:
        raise HTTPException(status_code=404, detail="plate not found")
    payload = _plate_payload(record)
    payload["audit"] = [_audit_payload(entry) for entry in audit]
    return JSONResponse(content=payload, headers={"Cache-Control": "no-store"})


@router.patch("/api/plates/{plate_id}")
def correct_plate(
    request: Request,
    plate_id: PlateId,
    correction: PlateCorrection,
) -> JSONResponse:
    """Apply an operator correction, preserving the automatic text."""
    engine = _engine(request)
    _require_anpr(engine)
    try:
        record = engine.manual_correction(
            plate_id,
            correction.text_final,
            actor="operator",
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except PlateStoreError as exc:
        raise _plate_http_error(exc) from exc
    return JSONResponse(content=_plate_payload(record))


@router.post("/api/plates/{plate_id}/merge")
def merge_plate(
    request: Request,
    plate_id: PlateId,
    merge: PlateMerge,
) -> JSONResponse:
    """Merge this row into another row chosen by the reviewer."""
    engine = _engine(request)
    _require_anpr(engine)
    try:
        record = engine.merge_plates(plate_id, merge.into, actor="operator")
    except PlateStoreError as exc:
        raise _plate_http_error(exc) from exc
    return JSONResponse(content=_plate_payload(record))


@router.post("/api/plates/{plate_id}/unmerge")
def unmerge_plate(request: Request, plate_id: PlateId) -> JSONResponse:
    """Split a merged row back into its source records."""
    engine = _engine(request)
    _require_anpr(engine)
    try:
        record = engine.unmerge_plates(plate_id)
    except PlateStoreError as exc:
        raise _plate_http_error(exc) from exc
    return JSONResponse(content=_plate_payload(record))


def _evidence_path(engine: VisionEngine, plate_id: int, kind: str) -> FilePath:
    record = engine.get_plate(plate_id)
    if record is None:
        raise HTTPException(status_code=404, detail="plate not found")
    raw = record.best_plate_crop if kind == "plate" else record.best_vehicle_crop
    if not raw:
        raise HTTPException(status_code=404, detail="evidence not available")
    root = engine.plate_evidence_directory.resolve()
    path = FilePath(raw).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise HTTPException(status_code=404, detail="evidence not available")
    return path


def _serve_evidence(engine: VisionEngine, plate_id: int, kind: str) -> FileResponse:
    _require_anpr(engine)
    try:
        path = _evidence_path(engine, plate_id, kind)
    except PlateStoreError as exc:
        raise HTTPException(status_code=503, detail="plate registry unavailable") from exc
    return FileResponse(
        path,
        media_type="image/jpeg",
        headers={"Cache-Control": "no-store"},
    )


@router.get("/api/plates/{plate_id}/plate.jpg")
def plate_crop(request: Request, plate_id: PlateId) -> FileResponse:
    """Serve the best plate crop for one row."""
    return _serve_evidence(_engine(request), plate_id, "plate")


@router.get("/api/plates/{plate_id}/vehicle.jpg")
def vehicle_crop(request: Request, plate_id: PlateId) -> FileResponse:
    """Serve the best vehicle crop for one row."""
    return _serve_evidence(_engine(request), plate_id, "vehicle")
