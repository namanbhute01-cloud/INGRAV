"""Bus message envelope and topic classes.

The envelope is pure data.  The bus implementation lives in
:mod:`ingrav.runtime.bus`; capabilities and use cases publish these shapes.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal

MessageKind = Literal["lossy", "lossless"]

LOSSLESS_PREFIXES = ("vehicle.", "event.", "plate.", "record.", "weight.", "operator.")


@dataclass(frozen=True, slots=True)
class MessageEnvelope:
    """One event on the in-process bus or the durable outbox."""

    message_id: str
    topic: str
    kind: MessageKind
    source: str
    observed_at: datetime
    received_at: datetime
    camera_id: str | None = None
    keys: Mapping[str, Any] = field(default_factory=dict)
    payload: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.message_id:
            raise ValueError("MessageEnvelope.message_id must not be empty")
        if not self.topic:
            raise ValueError("MessageEnvelope.topic must not be empty")
        for name in ("observed_at", "received_at"):
            value = getattr(self, name)
            if value.tzinfo is None or value.utcoffset() is None:
                raise ValueError(f"MessageEnvelope.{name} must be timezone-aware")


def default_kind(topic: str) -> MessageKind:
    """Business events are lossless; preview/frame topics are lossy."""
    return "lossless" if topic.startswith(LOSSLESS_PREFIXES) else "lossy"


__all__ = ["LOSSLESS_PREFIXES", "MessageEnvelope", "MessageKind", "default_kind"]
