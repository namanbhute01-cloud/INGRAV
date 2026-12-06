"""Command-line entry point for the V0.1 application."""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

import uvicorn

from detection_core.env import load_env_file
from industrial_vision import __version__
from industrial_vision.config import ConfigError, load_configs_with_anpr
from industrial_vision.core.logging import configure_logging
from industrial_vision.engine import VisionEngine
from industrial_vision.roi.roi_store import DATABASE_FILENAME, ROIStore, ROIStoreError
from industrial_vision.web.app import create_app

LOGGER = logging.getLogger(__name__)
DEFAULT_CONFIG_DIR = Path("config")


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="industrial-vision",
        description="V0.1 ROI-based vehicle detection",
    )
    parser.add_argument(
        "--config-dir",
        type=Path,
        default=DEFAULT_CONFIG_DIR,
        help="directory containing app.yaml and cameras.yaml (default: ./config)",
    )
    parser.add_argument(
        "--check-config",
        action="store_true",
        help="validate configuration and exit",
    )
    parser.add_argument(
        "--host",
        default=None,
        help="override web.host from app.yaml",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="override web.port from app.yaml",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return a process exit code."""
    args = build_parser().parse_args(argv)
    configure_logging("INFO", json_output=True)
    try:
        load_env_file(Path(".env"))
    except ValueError as exc:
        LOGGER.error("Environment file error: %s", exc)
        return 2

    try:
        app_config, cameras_config, anpr_config = load_configs_with_anpr(args.config_dir)
    except ConfigError as exc:
        LOGGER.error("Configuration error: %s", exc)
        return 2

    configure_logging(app_config.logging.level, app_config.logging.json_output)
    camera_ids = ", ".join(camera.id for camera in cameras_config.cameras)

    if args.check_config:
        LOGGER.info(
            "Configuration valid: %d camera(s) [%s]; timezone=%s; data_dir=%s",
            len(cameras_config.cameras),
            camera_ids,
            app_config.timezone,
            app_config.data_dir,
        )
        return 0

    host = args.host or app_config.web.host
    port = args.port if args.port is not None else app_config.web.port
    if not 1 <= port <= 65535:
        LOGGER.error("Port must be between 1 and 65535 (got %s)", port)
        return 2

    db_path = app_config.data_dir / DATABASE_FILENAME
    try:
        roi_store = ROIStore(db_path)
    except ROIStoreError as exc:
        LOGGER.error("Cannot open ROI database: %s", exc)
        return 2

    engine = VisionEngine(
        app_config,
        cameras_config,
        roi_store=roi_store,
        anpr_config=anpr_config,
    )
    app = create_app(engine)
    LOGGER.info(
        "Starting Industrial Vision %s on http://%s:%d (%d camera(s): %s)",
        __version__,
        host,
        port,
        len(cameras_config.cameras),
        camera_ids,
    )
    try:
        uvicorn.run(
            app,
            host=host,
            port=port,
            log_config=None,
            access_log=False,
        )
    except KeyboardInterrupt:
        LOGGER.info("Interrupted; shutting down")
    finally:
        roi_store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
