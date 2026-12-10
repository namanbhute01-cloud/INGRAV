"""Evidence path construction and traversal protection."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from ingrav.foundation.storage.database.records import utc_now

DEFAULT_PATH_TEMPLATE = "{yyyy}/{mm}/{dd}/{record_id}/{role}/{name}.{ext}"
UNASSIGNED_TEMPLATE = "_unassigned/{yyyy}-{mm}-{dd}/{camera_id}/{name}.{ext}"


class PathError(ValueError):
    """An evidence path escaped its root or contained an unsafe component."""


def safe_component(value: str, *, field: str) -> str:
    """Sanitise one path component, rejecting dot segments."""
    if not value or value in {".", ".."}:
        raise PathError(f"{field} must not be empty or a dot segment")
    cleaned = "".join(
        character if character.isalnum() or character in "._-" else "_"
        for character in value.strip()
    )
    if not cleaned or cleaned in {".", ".."}:
        raise PathError(f"{field} contains no safe characters")
    return cleaned[:120]


@dataclass(frozen=True, slots=True)
class EvidencePath:
    """Absolute destination and the relative path stored in SQLite."""

    relative: str
    absolute: Path


class PathManager:
    """The only component that turns record/role/name into an evidence path."""

    def __init__(self, root: str | Path, *, template: str = DEFAULT_PATH_TEMPLATE) -> None:
        self.root = Path(root).expanduser().resolve()
        self.template = template

    def ensure_root(self) -> None:
        """Create the evidence root if it does not exist."""
        self.root.mkdir(parents=True, exist_ok=True)

    def build(
        self,
        *,
        record_id: str,
        role: str,
        name: str,
        ext: str = "jpg",
        captured_at: datetime | None = None,
        class_name: str | None = None,
    ) -> EvidencePath:
        """Build a record-owned path and reject traversal.

        When *class_name* is given, the class becomes its own directory
        segment immediately before the file name, so detection evidence for
        one class only lives in that class folder.
        """
        when = (captured_at or utc_now()).astimezone(timezone.utc)
        fields = {
            "yyyy": f"{when:%Y}",
            "mm": f"{when:%m}",
            "dd": f"{when:%d}",
            "record_id": safe_component(record_id, field="record_id"),
            "role": safe_component(role, field="role"),
            "name": safe_component(name, field="name"),
            "ext": safe_component(ext.lstrip("."), field="ext"),
        }
        relative = self.template.format(**fields)
        if class_name is not None:
            relative = self._insert_class(relative, class_name)
        return self._checked(relative)

    def build_unassigned(
        self,
        *,
        camera_id: str,
        name: str,
        ext: str = "jpg",
        captured_at: datetime | None = None,
        class_name: str | None = None,
    ) -> EvidencePath:
        """Build a path for evidence that has no record yet.

        When *class_name* is given, the class becomes its own directory
        segment immediately before the file name.
        """
        when = (captured_at or utc_now()).astimezone(timezone.utc)
        relative = UNASSIGNED_TEMPLATE.format(
            yyyy=f"{when:%Y}",
            mm=f"{when:%m}",
            dd=f"{when:%d}",
            camera_id=safe_component(camera_id, field="camera_id"),
            name=safe_component(name, field="name"),
            ext=safe_component(ext.lstrip("."), field="ext"),
        )
        if class_name is not None:
            relative = self._insert_class(relative, class_name)
        return self._checked(relative)

    @staticmethod
    def _insert_class(relative: str, class_name: str) -> str:
        """Insert a sanitized class directory before the file name."""
        parts = relative.split("/")
        class_component = safe_component(class_name, field="class_name")
        parts.insert(len(parts) - 1, class_component)
        return "/".join(parts)

    def _checked(self, relative: str) -> EvidencePath:
        candidate = (self.root / relative).resolve()
        if not candidate.is_relative_to(self.root):
            raise PathError(f"evidence path escapes root: {relative!r}")
        return EvidencePath(relative=Path(relative).as_posix(), absolute=candidate)

    def resolve(self, relative: str) -> Path:
        """Resolve a stored relative path, rejecting absolute/traversal input."""
        path = Path(relative)
        if path.is_absolute():
            raise PathError("evidence path must be relative")
        return self._checked(path.as_posix()).absolute


__all__ = [
    "DEFAULT_PATH_TEMPLATE",
    "UNASSIGNED_TEMPLATE",
    "EvidencePath",
    "PathError",
    "PathManager",
    "safe_component",
]
