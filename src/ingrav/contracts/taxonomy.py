"""Canonical detector class names and alias matching.

Backends report their own vocabulary (``lorry``, ``sports car`` …).  This pure
module maps those labels onto the small canonical set used by the rest of the
platform.  It performs no I/O and imports no model runtime.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

UNKNOWN_CLASS = "unknown"

DETECTION_FOLDER_ALIASES: dict[str, str] = {
    "car": "cars",
    "truck": "trucks",
    "bus": "buses",
    "motorcycle": "motorcycles",
    "licence_plate": "licence_plates",
    UNKNOWN_CLASS: UNKNOWN_CLASS,
}

CLASS_ALIASES: dict[str, tuple[str, ...]] = {
    "truck": (
        "truck",
        "lorry",
        "semi",
        "semi truck",
        "trailer",
        "tipper",
        "tanker",
        "dump truck",
        "delivery truck",
        "fire truck",
    ),
    "bus": ("bus", "coach", "minibus"),
    "car": ("car", "suv", "sedan", "hatchback", "van", "pickup", "taxi"),
    "motorcycle": ("motorcycle", "motorbike", "bike", "scooter"),
    "licence_plate": ("licence_plate", "license_plate", "number plate", "plate"),
}


def canonical_class(raw_name: str, classes: Sequence[str] | None = None) -> str | None:
    """Map a backend label onto a configured canonical class.

    Matching is case-insensitive and substring-based, so open-vocabulary
    prompts such as ``delivery truck`` map to ``truck``.  With no configured
    classes the trimmed lower-case label is returned unchanged.
    """
    name = raw_name.strip().lower()
    if not name:
        return None
    targets = [target.strip().lower() for target in (classes or ()) if target.strip()]
    if not targets:
        return name
    for target in targets:
        aliases = CLASS_ALIASES.get(target, (target,))
        if name == target or any(alias in name for alias in aliases):
            return target
    return None


def class_directory_name(raw_name: str | None) -> str:
    """Return a safe, canonical class folder name for detection evidence.

    Known aliases map onto the canonical taxonomy labels (``lorry`` →
    ``truck``, ``motorbike`` → ``motorcycle``).  A label that is not in the
    taxonomy keeps its lower-case spelling, so a future custom class such as
    ``forklift`` gets its own folder without a code change.  Missing, empty,
    path-like or otherwise unsafe labels fall back to ``unknown``.

    This is a storage decision only: the model's original label is preserved
    separately for audit.
    """
    if raw_name is None:
        return UNKNOWN_CLASS
    name = raw_name.strip().lower()
    if not name or name in {".", ".."} or "/" in name or "\\" in name:
        return UNKNOWN_CLASS
    canonical = canonical_class(name, tuple(CLASS_ALIASES))
    if canonical is not None:
        return canonical
    cleaned = "".join(
        character if character.isalnum() or character in "._-" else "_" for character in name
    ).strip("._-")
    return cleaned[:64] or UNKNOWN_CLASS


def detection_folder_name(raw_name: str | None) -> str:
    """Return the human-friendly detection folder for one class.

    Detection crops live in plural class folders (``cars``, ``trucks``,
    ``buses``) so an operator can find them at a glance, while the database
    keeps the singular canonical class.  A custom class keeps its canonical
    safe name and a missing/unsafe class becomes ``unknown``.
    """
    canonical = class_directory_name(raw_name)
    return DETECTION_FOLDER_ALIASES.get(canonical, canonical)


def detection_folder_names(raw_names: Iterable[str] | None = None) -> tuple[str, ...]:
    """Return one deduplicated detection folder name per configured class.

    ``None`` returns the built-in taxonomy folders.  An explicit iterable maps
    each class through :func:`detection_folder_name`, so the folder set follows
    the configured detector classes (for example ``forklift`` -> ``forklift``).
    A comma-separated string is accepted as a convenience for environment values.
    """
    if raw_names is None:
        return tuple(sorted(set(DETECTION_FOLDER_ALIASES.values())))
    items: Iterable[str] = raw_names.split(",") if isinstance(raw_names, str) else raw_names
    names = {detection_folder_name(str(name)) for name in items if str(name).strip()}
    return tuple(sorted(names))


__all__ = [
    "CLASS_ALIASES",
    "DETECTION_FOLDER_ALIASES",
    "UNKNOWN_CLASS",
    "canonical_class",
    "class_directory_name",
    "detection_folder_name",
    "detection_folder_names",
]
