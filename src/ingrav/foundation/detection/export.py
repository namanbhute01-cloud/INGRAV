"""Export a YOLO checkpoint to an OpenVINO IR directory for CPU inference.

The export is a build step, not an accuracy result.  It records the source
checkpoint SHA-256 and the runtime versions so a later evaluation report can
prove which artefact was measured.  The source weights are copied to a staging
directory first: the exporter never rewrites the canonical checkpoint.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class ExportError(RuntimeError):
    """The checkpoint could not be exported to OpenVINO."""


@dataclass(frozen=True, slots=True)
class ExportResult:
    """Provenance for one exported OpenVINO model directory."""

    source_weights: Path
    source_sha256: str
    output_dir: Path
    imgsz: int
    half: bool
    dynamic: bool
    package_version: str
    created_at: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "format": "openvino",
            "precision": "FP16" if self.half else "FP32",
            "device": "cpu",
            "source_weights": str(self.source_weights),
            "source_sha256": self.source_sha256,
            "output_dir": str(self.output_dir),
            "imgsz": self.imgsz,
            "dynamic": self.dynamic,
            "ultralytics": self.package_version,
            "created_at": self.created_at,
            "accuracy": "NOT EVALUATED",
            "note": "Export is not an accuracy measurement; evaluate the exported directory.",
        }

    def write_json(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.as_dict(), indent=2, sort_keys=True) + "\n", "utf-8")
        return target


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def export_openvino(
    weights: str | Path,
    *,
    out: str | Path | None = None,
    imgsz: int = 640,
    half: bool = True,
    dynamic: bool = False,
) -> ExportResult:
    """Export ``weights`` to an OpenVINO IR directory.

    ``half=True`` requests FP16.  OpenVINO may report a CPU plugin limitation;
    the caller must record the actual runtime result rather than assuming a
    speed-up.  The destination must not exist, so an export can never overwrite
    a previous artefact silently.
    """
    source = Path(weights).expanduser().resolve()
    if not source.is_file():
        raise ExportError(f"checkpoint not found: {source}")
    if imgsz <= 0 or imgsz % 32:
        raise ExportError("imgsz must be a positive multiple of 32")

    output = (
        Path(out).expanduser().resolve()
        if out is not None
        else source.parent / f"{source.stem}_openvino_model"
    )
    if output.exists():
        raise ExportError(f"output already exists: {output}")

    try:
        import ultralytics
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ExportError('ultralytics is not installed; run pip install -e ".[detect]"') from exc

    version = str(getattr(ultralytics, "__version__", "unknown"))
    created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    staging_root = Path(tempfile.mkdtemp(prefix="ingrav-openvino-"))
    staged_weights = staging_root / source.name
    try:
        shutil.copy2(source, staged_weights)
        try:
            exported = ultralytics.YOLO(str(staged_weights)).export(  # type: ignore[attr-defined]
                format="openvino",
                imgsz=imgsz,
                half=half,
                dynamic=dynamic,
                device="cpu",
            )
        except Exception as exc:
            raise ExportError(
                "OpenVINO export failed: "
                f"{type(exc).__name__}: {exc}. "
                "Install the runtime with `pip install openvino` if it is missing."
            ) from exc

        exported_dir = Path(str(exported)).expanduser().resolve()
        if not exported_dir.is_dir() or not any(exported_dir.glob("*.xml")):
            raise ExportError(f"exporter did not produce an OpenVINO IR directory: {exported_dir}")
        output.parent.mkdir(parents=True, exist_ok=True)
        if output.exists():
            raise ExportError(f"output already exists: {output}")
        shutil.move(str(exported_dir), str(output))
    finally:
        shutil.rmtree(staging_root, ignore_errors=True)

    result = ExportResult(
        source_weights=source,
        source_sha256=_sha256(source),
        output_dir=output,
        imgsz=imgsz,
        half=half,
        dynamic=dynamic,
        package_version=version,
        created_at=created_at,
    )
    result.write_json(output / "export.json")
    return result


__all__ = ["ExportError", "ExportResult", "export_openvino"]
