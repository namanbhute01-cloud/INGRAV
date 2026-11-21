"""HTTP routes for live preview, ROI editing and camera health."""

from __future__ import annotations

import logging
from typing import Annotated

from fastapi import APIRouter, HTTPException, Path, Query, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse

from industrial_vision.detection.settings import MonitorConfig
from industrial_vision.engine import VisionEngine
from industrial_vision.roi.roi_config import ROIConfig
from industrial_vision.roi.roi_store import ROIState, ROIStoreError
from industrial_vision.web.mjpeg import mjpeg_response

LOGGER = logging.getLogger(__name__)

router = APIRouter()

CameraId = Annotated[str, Path(pattern=r"^[A-Za-z][A-Za-z0-9_-]*$")]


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
