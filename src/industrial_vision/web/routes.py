"""HTTP routes for live preview and camera health."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, HTTPException, Path, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse

from industrial_vision.engine import VisionEngine
from industrial_vision.web.mjpeg import mjpeg_response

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
def mjpeg(request: Request, camera_id: CameraId) -> StreamingResponse:
    """Stream the annotated preview as multipart MJPEG."""
    engine = _engine(request)
    _require_camera(engine, camera_id)
    return mjpeg_response(engine.mjpeg_stream(camera_id))
