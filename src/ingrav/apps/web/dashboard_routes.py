"""Read-only HTTP API for the separate INGRAV operator dashboard.

The dashboard is a distinct frontend.  These endpoints expose the storage that
already exists — detections, inbound records, evidence and model runs — without
adding write paths, inventing values or changing the live camera API.
"""

from __future__ import annotations

import mimetypes
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi import Path as ApiPath
from fastapi.responses import FileResponse, JSONResponse

from ingrav.apps.engine import VisionEngine
from ingrav.contracts.records import EvidenceFile, Record
from ingrav.foundation.storage.database.detections import (
    DetectionRepository,
    DetectionRow,
    ModelRun,
    ModelRunRepository,
)
from ingrav.foundation.storage.database.records import RecordStore
from ingrav.foundation.storage.evidence.writer import EvidenceRepository
from ingrav.usecases.inbound_goods.pipeline import RECORD_TYPE

router = APIRouter(prefix="/api/dashboard")

_VERIFICATION_STATES = {"open", "closed"}


def _engine(request: Request) -> VisionEngine:
    engine: VisionEngine = request.app.state.engine
    return engine


def _store(engine: VisionEngine) -> RecordStore:
    store = engine.record_store
    if store is None:
        raise HTTPException(
            status_code=503,
            detail="storage is not available; detection persistence is disabled",
        )
    return store


def _iso(value: datetime | None) -> str | None:
    if value is None:
        return None
    return value.astimezone(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _camera_names(engine: VisionEngine) -> dict[str, str]:
    return {
        str(camera["id"]): str(camera["name"])
        for camera in engine.camera_list()
        if camera.get("id") is not None
    }


def _detection_payload(row: DetectionRow, names: dict[str, str]) -> dict[str, object]:
    evidence = None
    if row.evidence_id is not None:
        stored = row.evidence_status == "stored"
        evidence = {
            "id": row.evidence_id,
            "status": row.evidence_status,
            "path": row.evidence_path,
            "url": (
                f"/api/dashboard/evidence/{row.evidence_id}/file"
                if stored and row.evidence_path
                else None
            ),
        }
    return {
        "id": row.detection_id,
        "label": f"DET-{row.detection_id:06d}",
        "class_name": row.class_name,
        "original_class_name": row.original_class_name,
        "confidence": row.confidence,
        "camera_id": row.camera_id,
        "camera_name": names.get(row.camera_id or "", row.camera_id),
        "track_id": row.track_id,
        "frame_id": row.frame_id,
        "captured_at": _iso(row.captured_at),
        "record_id": row.record_id,
        "box": (
            {
                "x0": row.box.x0,
                "y0": row.box.y0,
                "x1": row.box.x1,
                "y1": row.box.y1,
            }
            if row.box is not None
            else None
        ),
        "model": {
            "id": row.model_id,
            "version": row.model_version,
            "backend": row.backend,
            "run_id": row.model_run_id,
        },
        "evidence": evidence,
    }


def _evidence_payload(item: EvidenceFile, names: dict[str, str]) -> dict[str, object]:
    return {
        "id": item.evidence_id,
        "record_id": item.record_id,
        "detection_id": item.detection_id,
        "camera_id": item.camera_id,
        "camera_name": names.get(item.camera_id or "", item.camera_id),
        "role": item.role,
        "kind": item.kind,
        "status": item.status.value,
        "class_name": item.class_name,
        "rel_path": item.rel_path,
        "width": item.width,
        "height": item.height,
        "size": item.size,
        "captured_at": _iso(item.captured_at),
        "created_at": _iso(item.created_at),
        "error": item.error,
        "url": (
            f"/api/dashboard/evidence/{item.evidence_id}/file"
            if item.status.value == "stored"
            else None
        ),
    }


def _nested(document: dict[str, Any], *keys: str) -> Any:
    value: Any = document
    for key in keys:
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    return value


def _record_payload(record: Record, names: dict[str, str]) -> dict[str, object]:
    document = dict(record.doc)
    camera_evidence = document.get("camera_evidence", {})
    if not isinstance(camera_evidence, dict):
        camera_evidence = {}
    camera_ids = [
        str(slot["camera_id"])
        for slot in camera_evidence.values()
        if isinstance(slot, dict) and slot.get("camera_id")
    ]
    primary_camera = camera_ids[0] if camera_ids else None
    return {
        "id": record.record_id,
        "state": record.state,
        "status": record.status.value if record.status else None,
        "created_at": _iso(record.created_at),
        "updated_at": _iso(record.updated_at),
        "closed_at": _iso(record.closed_at),
        "entry": _nested(document, "times", "entry"),
        "exit": _nested(document, "times", "exit"),
        "plate": _nested(document, "truck", "plate", "value"),
        "plate_status": _nested(document, "truck", "plate", "status"),
        "vehicle_class": _nested(document, "truck", "vehicle_class", "value"),
        "vehicle_type_label": _nested(document, "truck", "vehicle_type_label", "value"),
        "material_expected": _nested(document, "material", "expected", "value"),
        "weight_net_kg": _nested(document, "weight", "net_kg"),
        "weight_status": _nested(document, "weight", "status"),
        "checklist": document.get("checklist", {}),
        "camera_ids": camera_ids,
        "camera_id": primary_camera,
        "camera_name": names.get(primary_camera or "", primary_camera),
    }


def _model_run_payload(run: ModelRun) -> dict[str, object]:
    return {
        "id": run.model_run_id,
        "model_id": run.model_id,
        "backend": run.backend,
        "version": run.version,
        "sha256": run.sha256,
        "device": run.device,
        "imgsz": run.imgsz,
        "started_at": _iso(run.started_at),
        "ended_at": _iso(run.ended_at),
        "config": dict(run.config or {}),
    }


@router.get("/overview")
def overview(request: Request) -> JSONResponse:
    """One read for the overview cards, recent rows and storage counts."""
    engine = _engine(request)
    cameras = engine.camera_list()
    names = _camera_names(engine)
    connected = sum(1 for camera in cameras if camera.get("connected"))
    store = engine.record_store

    detections: dict[str, object] = {
        "available": False,
        "total": 0,
        "by_class": {},
        "last_captured_at": None,
    }
    inbound: dict[str, object] = {
        "available": False,
        "total": 0,
        "by_state": {},
        "by_status": {},
    }
    evidence: dict[str, object] = {"available": False, "total": 0, "by_status": {}}
    recent_detections: list[dict[str, object]] = []
    recent_visits: list[dict[str, object]] = []

    if store is not None:
        detection_repo = DetectionRepository(store)
        evidence_repo = EvidenceRepository(store)
        detections = {
            "available": True,
            "total": detection_repo.count(),
            "by_class": detection_repo.class_counts(),
            "last_captured_at": _iso(detection_repo.last_captured_at()),
        }
        inbound = {
            "available": True,
            **store.record_counts(RECORD_TYPE),
        }
        evidence = {
            "available": True,
            "total": evidence_repo.count(),
            "by_status": evidence_repo.count_by_status(),
        }
        recent_detections = [
            _detection_payload(row, names) for row in detection_repo.query(limit=8)
        ]
        recent_visits = [
            _record_payload(record, names)
            for record in store.list_records(record_type=RECORD_TYPE, limit=6)
        ]

    return JSONResponse(
        content={
            "generated_at": _iso(datetime.now(timezone.utc)),
            "cameras": {
                "total": len(cameras),
                "connected": connected,
                "items": cameras,
            },
            "detections": detections,
            "inbound": inbound,
            "evidence": evidence,
            "recent_detections": recent_detections,
            "recent_visits": recent_visits,
            "storage": engine.storage_health(),
        },
        headers={"Cache-Control": "no-store"},
    )


@router.get("/detections")
def detections(
    request: Request,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
    camera: Annotated[str | None, Query(max_length=64)] = None,
    class_name: Annotated[str | None, Query(alias="class", max_length=64)] = None,
    record: Annotated[str | None, Query(max_length=64)] = None,
    q: Annotated[str | None, Query(max_length=64)] = None,
) -> JSONResponse:
    """Filtered detection rows, newest first."""
    engine = _engine(request)
    store = _store(engine)
    if camera is not None:
        try:
            engine.camera_config(camera)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=f"unknown camera: {camera}") from exc
    repo = DetectionRepository(store)
    rows = repo.query(
        limit=limit,
        offset=offset,
        camera_id=camera,
        record_id=record,
        class_name=class_name,
        q=q,
    )
    names = _camera_names(engine)
    return JSONResponse(
        content={
            "items": [_detection_payload(row, names) for row in rows],
            "total": repo.count(
                camera_id=camera,
                record_id=record,
                class_name=class_name,
                q=q,
            ),
            "limit": limit,
            "offset": offset,
        },
        headers={"Cache-Control": "no-store"},
    )


@router.get("/visits")
def visits(
    request: Request,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
    state: Annotated[str | None, Query(max_length=32)] = None,
) -> JSONResponse:
    """Inbound-goods records, newest first."""
    engine = _engine(request)
    store = _store(engine)
    if state is not None and state not in _VERIFICATION_STATES:
        raise HTTPException(
            status_code=422,
            detail="state must be 'open' or 'closed'",
        )
    records = store.list_records(
        record_type=RECORD_TYPE,
        state=state,
        limit=limit,
        offset=offset,
    )
    counts = store.record_counts(RECORD_TYPE)
    total = int(counts["by_state"].get(state, 0)) if state else int(counts["total"])
    names = _camera_names(engine)
    return JSONResponse(
        content={
            "items": [_record_payload(record, names) for record in records],
            "total": total,
            "limit": limit,
            "offset": offset,
        },
        headers={"Cache-Control": "no-store"},
    )


@router.get("/evidence")
def evidence(
    request: Request,
    limit: Annotated[int, Query(ge=1, le=100)] = 24,
    offset: Annotated[int, Query(ge=0)] = 0,
    status: Annotated[str | None, Query(max_length=16)] = None,
    class_name: Annotated[str | None, Query(alias="class", max_length=64)] = None,
    camera: Annotated[str | None, Query(max_length=64)] = None,
    q: Annotated[str | None, Query(max_length=64)] = None,
) -> JSONResponse:
    """Evidence rows and their inline file URLs, newest first."""
    engine = _engine(request)
    store = _store(engine)
    repo = EvidenceRepository(store)
    items = repo.query(
        limit=limit,
        offset=offset,
        status=status,
        class_name=class_name,
        camera_id=camera,
        q=q,
    )
    names = _camera_names(engine)
    return JSONResponse(
        content={
            "items": [_evidence_payload(item, names) for item in items],
            "total": repo.count(
                status=status,
                class_name=class_name,
                camera_id=camera,
                q=q,
            ),
            "limit": limit,
            "offset": offset,
        },
        headers={"Cache-Control": "no-store"},
    )


@router.get("/models")
def models(request: Request) -> JSONResponse:
    """Configured detectors, recent model runs and ANPR availability."""
    engine = _engine(request)
    cameras = engine.camera_list()
    store = engine.record_store
    runs: list[dict[str, object]] = []
    if store is not None:
        runs = [_model_run_payload(run) for run in ModelRunRepository(store).list_recent(limit=20)]
    return JSONResponse(
        content={
            "cameras": [
                {
                    "id": camera["id"],
                    "name": camera["name"],
                    "role": camera.get("role"),
                    "enabled": camera.get("enabled"),
                    "state": camera.get("state"),
                    "detector": camera.get("detector"),
                    "monitor": camera.get("monitor"),
                }
                for camera in cameras
            ],
            "model_runs": runs,
            "anpr": engine.anpr_health(),
            "storage": engine.storage_health(),
        },
        headers={"Cache-Control": "no-store"},
    )


@router.get("/logs")
def logs(
    request: Request,
    limit: Annotated[int, Query(ge=1, le=100)] = 30,
) -> JSONResponse:
    """Newest record-log entries for the diagnostics page."""
    store = _store(_engine(request))
    entries = store.list_recent_log(limit=limit)
    return JSONResponse(
        content={
            "items": [
                {
                    "seq": entry.seq,
                    "record_id": entry.record_id,
                    "message_id": entry.message_id,
                    "kind": entry.kind,
                    "source": entry.source,
                    "camera_id": entry.camera_id,
                    "observed_at": _iso(entry.observed_at),
                    "received_at": _iso(entry.received_at),
                    "keys": dict(entry.keys),
                    "payload": dict(entry.payload),
                }
                for entry in entries
            ]
        },
        headers={"Cache-Control": "no-store"},
    )


def _evidence_root(engine: VisionEngine) -> Path:
    config = engine.storage_config
    if config is None:
        raise HTTPException(status_code=503, detail="storage is not configured")
    return config.evidence_root.resolve()


@router.get("/evidence/{evidence_id}/file")
def evidence_file(
    request: Request,
    evidence_id: Annotated[str, ApiPath(min_length=1, max_length=128)],
) -> FileResponse:
    """Serve one stored evidence image without exposing absolute paths."""
    engine = _engine(request)
    store = _store(engine)
    item = EvidenceRepository(store).get(evidence_id)
    if item is None:
        raise HTTPException(status_code=404, detail="evidence not found")
    if item.status.value != "stored":
        raise HTTPException(status_code=409, detail=f"evidence is {item.status.value}")
    root = _evidence_root(engine)
    candidate = (root / item.rel_path).resolve()
    if not candidate.is_relative_to(root):
        raise HTTPException(status_code=404, detail="evidence not found")
    if not candidate.is_file():
        raise HTTPException(status_code=404, detail="evidence file is missing")
    media_type, _ = mimetypes.guess_type(candidate.name)
    return FileResponse(
        candidate,
        media_type=media_type or "application/octet-stream",
        headers={"Cache-Control": "private, max-age=3600"},
    )


@router.get("/detections/export.csv")
def detections_export(request: Request) -> FileResponse:
    """Serve the generated combined detection CSV, when it exists."""
    engine = _engine(request)
    config = engine.storage_config
    if config is None:
        raise HTTPException(status_code=404, detail="storage is not configured")
    path = (config.evidence_root / "detections" / "detections.csv").resolve()
    if not path.is_file():
        raise HTTPException(
            status_code=404,
            detail="the combined detection CSV has not been generated yet",
        )
    return FileResponse(
        path,
        media_type="text/csv",
        filename="detections.csv",
        headers={"Cache-Control": "no-store"},
    )
