"""Generic evidence storage: paths, staged writes, manifests and sweeping.

The database stores facts and relative pointers; bytes live on the filesystem.
A write is visible only after the file is atomically renamed and the row is
marked ``stored``.  Failures leave a ``failed`` row and never claim that
evidence exists.
"""

from __future__ import annotations

import os as os  # legacy attribute used by tests/tools patching os.replace

from ingrav.foundation.storage.evidence.checksum import sha256_bytes, sha256_file
from ingrav.foundation.storage.evidence.manifest import build_manifest
from ingrav.foundation.storage.evidence.path_manager import (
    DEFAULT_PATH_TEMPLATE,
    UNASSIGNED_TEMPLATE,
    EvidencePath,
    PathError,
    PathManager,
    safe_component,
)
from ingrav.foundation.storage.evidence.sweeper import find_orphans, sweep_pending
from ingrav.foundation.storage.evidence.writer import EvidenceRepository, EvidenceWriter

__all__ = [
    "DEFAULT_PATH_TEMPLATE",
    "UNASSIGNED_TEMPLATE",
    "EvidencePath",
    "EvidenceRepository",
    "EvidenceWriter",
    "PathError",
    "PathManager",
    "build_manifest",
    "find_orphans",
    "safe_component",
    "sha256_bytes",
    "sha256_file",
    "sweep_pending",
]
