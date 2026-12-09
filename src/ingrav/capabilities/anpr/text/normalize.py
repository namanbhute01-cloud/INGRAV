"""Text normalisation for number plates.

Normalisation is deliberately small and byte-clean: uppercase ASCII letters,
drop every character outside ``[A-Z0-9]``.  It never performs OCR correction;
that is a separate, validity-checked step in :mod:`ingrav.capabilities.anpr.text.formats_in`.
"""

from __future__ import annotations

_ALLOWED = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")


def normalise_text(raw: str) -> str:
    """Return uppercase ``[A-Z0-9]`` text.

    The function is idempotent, never lengthens its input and is safe for any
    Unicode string: non-ASCII characters are discarded rather than transliterated,
    so a plate cannot grow or acquire unexpected symbols.
    """
    if not isinstance(raw, str):
        raise TypeError("plate text must be a string")
    output: list[str] = []
    for char in raw:
        if "a" <= char <= "z":
            char = char.upper()
        if char in _ALLOWED:
            output.append(char)
    return "".join(output)


def is_normalised(text: str) -> bool:
    """True when *text* is already exactly normalised."""
    return text == normalise_text(text) and bool(text)
