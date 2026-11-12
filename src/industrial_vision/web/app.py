"""FastAPI application factory and lifespan wiring."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from industrial_vision.engine import VisionEngine
from industrial_vision.web.routes import router

STATIC_DIR = Path(__file__).resolve().parent / "static"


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
    app.include_router(router)
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html", media_type="text/html")

    return app
