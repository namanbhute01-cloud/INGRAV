"""Pure identifier formatting helpers.

The template belongs to the use case; storage only allocates the sequence.
"""

from __future__ import annotations

ALLOWED_ID_FIELDS = frozenset({"year", "month", "seq", "site", "namespace"})


def format_id(template: str, *, year: int, seq: int, **extra: object) -> str:
    """Render an ID template such as ``INV-{year}-{seq:05d}``.

    Only the documented fields are accepted so a template cannot read process
    state accidentally.
    """
    if seq < 0:
        raise ValueError("seq must be >= 0")
    values: dict[str, object] = {"year": year, "seq": seq}
    for key, value in extra.items():
        if key not in ALLOWED_ID_FIELDS:
            raise ValueError(f"unsupported id field: {key}")
        values[key] = value
    try:
        rendered = template.format(**values)
    except (KeyError, ValueError, IndexError) as exc:
        raise ValueError(f"invalid id template {template!r}: {exc}") from exc
    if not rendered or "/" in rendered or "\\" in rendered:
        raise ValueError("rendered id must be non-empty and path-safe")
    return rendered


__all__ = ["ALLOWED_ID_FIELDS", "format_id"]
