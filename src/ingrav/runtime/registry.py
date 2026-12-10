"""Small runtime plugin registry.

Entry points can be added later; the in-process decorator is enough for tests
and first-party adapters.  Duplicate names are rejected rather than silently
overwriting an adapter.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Generic, TypeVar, cast

T = TypeVar("T")


class RegistryError(LookupError):
    """A plugin name is missing, duplicated or invalid."""


class Registry(Generic[T]):
    """A name → factory/instance registry with one kind label."""

    def __init__(self, kind: str) -> None:
        if not kind:
            raise ValueError("registry kind must not be empty")
        self.kind = kind
        self._items: dict[str, T] = {}

    def register(self, name: str, value: T) -> T:
        """Register *value* under *name*; reject an accidental overwrite."""
        key = name.strip()
        if not key:
            raise RegistryError(f"{self.kind} name must not be empty")
        if key in self._items:
            raise RegistryError(f"{self.kind} {key!r} is already registered")
        self._items[key] = value
        return value

    def decorator(self, name: str) -> Callable[[T], T]:
        """Return a class/function decorator that registers its value."""

        def wrap(value: T) -> T:
            return self.register(name, value)

        return wrap

    def get(self, name: str) -> T:
        """Look up one item or raise :class:`RegistryError`."""
        try:
            return self._items[name]
        except KeyError as exc:
            available = ", ".join(sorted(self._items)) or "<empty>"
            raise RegistryError(f"unknown {self.kind} {name!r}; available: {available}") from exc

    def create(self, name: str, *args: object, **kwargs: object) -> T:
        """Instantiate a registered factory."""
        factory = cast(Callable[..., T], self.get(name))
        return factory(*args, **kwargs)

    def names(self) -> tuple[str, ...]:
        """Sorted registered names."""
        return tuple(sorted(self._items))

    def __contains__(self, name: object) -> bool:
        return isinstance(name, str) and name in self._items

    def __len__(self) -> int:
        return len(self._items)


__all__ = ["Registry", "RegistryError"]
