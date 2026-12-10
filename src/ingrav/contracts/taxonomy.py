"""Canonical detector class names and alias matching.

Backends report their own vocabulary (``lorry``, ``sports car`` …).  This pure
module maps those labels onto the small canonical set used by the rest of the
platform.  It performs no I/O and imports no model runtime.
"""

from __future__ import annotations

from collections.abc import Sequence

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


__all__ = ["CLASS_ALIASES", "canonical_class"]
