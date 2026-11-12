"""Command-line entry point.

S0 supports configuration validation.  The server and camera pipeline are
added in later stages.
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

from industrial_vision import __version__
from industrial_vision.config import ConfigError, load_configs
from industrial_vision.core.logging import configure_logging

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
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return a process exit code."""
    args = build_parser().parse_args(argv)
    configure_logging("INFO", json_output=True)

    if args.check_config:
        try:
            app_config, cameras_config = load_configs(args.config_dir)
        except ConfigError as exc:
            LOGGER.error("Configuration check failed: %s", exc)
            return 2
        configure_logging(app_config.logging.level, app_config.logging.json_output)
        camera_ids = ", ".join(camera.id for camera in cameras_config.cameras)
        LOGGER.info(
            "Configuration valid: %d camera(s) [%s]; timezone=%s; data_dir=%s",
            len(cameras_config.cameras),
            camera_ids,
            app_config.timezone,
            app_config.data_dir,
        )
        return 0

    LOGGER.info(
        "S0 scaffold only. Use --check-config; the camera pipeline and web UI arrive in S1."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
