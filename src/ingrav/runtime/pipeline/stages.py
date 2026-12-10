"""Stage protocol for pipeline workers."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class Stage(Protocol):
    """One transform in a pipeline; implementations may be sync or queued."""

    name: str

    def start(self) -> None: ...

    def stop(self) -> None: ...

    def health(self) -> dict[str, Any]: ...


__all__ = ["Stage"]
