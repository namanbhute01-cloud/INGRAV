"""FastAPI application factory and lifespan wiring."""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from ingrav.apps.engine import VisionEngine
from ingrav.apps.web.dashboard_routes import router as dashboard_router
from ingrav.apps.web.routes import router

STATIC_DIR = Path(__file__).resolve().parent / "static"
DEFAULT_DASHBOARD_ORIGINS = (
    "http://localhost:8080,http://127.0.0.1:8080,"
    "http://localhost:8081,http://127.0.0.1:8081,"
    "http://localhost:4173,http://127.0.0.1:4173"
)


def _dashboard_origins() -> list[str]:
    raw = os.environ.get("INGRAV_DASHBOARD_ORIGINS", DEFAULT_DASHBOARD_ORIGINS)
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


@asynccontextmanager
async def _lifespan(app: FastAPI) -> AsyncIterator[None]:
    engine: VisionEngine = app.state.engine
    engine.start()
    try:
        yield
    finally:
        engine.stop()


def create_app(engine: VisionEngine) -> FastAPI:
    """Build the web application for an engine instance."""
    app = FastAPI(
        title="Industrial Vision",
        version=engine.version,
        description="V0.1 ROI-based vehicle detection and plate logging",
        lifespan=_lifespan,
    )
    app.state.engine = engine
    origins = _dashboard_origins()
    if origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=origins,
            allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
            allow_headers=["*"],
        )
    app.include_router(router)
    app.include_router(dashboard_router)
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html", media_type="text/html")

    return app
