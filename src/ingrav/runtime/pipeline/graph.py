"""Declarative stage graph for capture → detect → store pipelines.

The graph is pure configuration: it validates stage ids, dependencies and
cycles.  Worker construction belongs to the application layer.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any


class PipelineConfigError(ValueError):
    """The stage graph is malformed (duplicate, missing dependency or cycle)."""


@dataclass(frozen=True, slots=True)
class StageSpec:
    """One named stage."""

    id: str
    uses: str
    enabled: bool = True
    depends_on: tuple[str, ...] = ()
    options: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.id:
            raise ValueError("stage id must not be empty")
        if not self.uses:
            raise ValueError(f"stage {self.id!r} must name a module")


class PipelineGraph:
    """A validated directed acyclic graph of enabled stages."""

    def __init__(self, stages: Iterable[StageSpec]) -> None:
        specs = list(stages)
        if not specs:
            raise PipelineConfigError("pipeline needs at least one stage")
        ids = [spec.id for spec in specs]
        if len(ids) != len(set(ids)):
            raise PipelineConfigError("stage ids must be unique")
        by_id = {spec.id: spec for spec in specs}
        for spec in specs:
            missing = [dep for dep in spec.depends_on if dep not in by_id]
            if missing:
                raise PipelineConfigError(
                    f"stage {spec.id!r} depends on unknown stage(s): {', '.join(missing)}"
                )
            if spec.id in spec.depends_on:
                raise PipelineConfigError(f"stage {spec.id!r} depends on itself")
        self._specs = {spec.id: spec for spec in specs}
        self._order = self._topological()

    def _topological(self) -> tuple[str, ...]:
        visiting: set[str] = set()
        visited: set[str] = set()
        order: list[str] = []

        def visit(stage_id: str) -> None:
            if stage_id in visited:
                return
            if stage_id in visiting:
                raise PipelineConfigError(f"pipeline cycle at stage {stage_id!r}")
            visiting.add(stage_id)
            for dependency in self._specs[stage_id].depends_on:
                visit(dependency)
            visiting.remove(stage_id)
            visited.add(stage_id)
            order.append(stage_id)

        for stage_id in self._specs:
            visit(stage_id)
        return tuple(order)

    @property
    def order(self) -> tuple[str, ...]:
        """Enabled stages in dependency order."""
        return tuple(stage_id for stage_id in self._order if self._specs[stage_id].enabled)

    def get(self, stage_id: str) -> StageSpec:
        """Return one stage or raise ``KeyError``."""
        return self._specs[stage_id]

    @classmethod
    def from_mapping(cls, document: Mapping[str, Any]) -> PipelineGraph:
        """Build from ``pipeline: {stages: [...]}`` YAML-shaped data."""
        pipeline = document.get("pipeline", document)
        raw_stages = pipeline.get("stages", []) if isinstance(pipeline, Mapping) else []
        stages: list[StageSpec] = []
        for item in raw_stages:
            if not isinstance(item, Mapping):
                raise PipelineConfigError("every stage must be a mapping")
            depends = item.get("depends_on", ())
            if isinstance(depends, str):
                depends = (depends,)
            stages.append(
                StageSpec(
                    id=str(item.get("id", "")),
                    uses=str(item.get("uses", "")),
                    enabled=bool(item.get("enabled", True)),
                    depends_on=tuple(str(value) for value in depends),
                    options={
                        key: value
                        for key, value in item.items()
                        if key not in {"id", "uses", "enabled", "depends_on"}
                    },
                )
            )
        return cls(stages)


__all__ = ["PipelineConfigError", "PipelineGraph", "StageSpec"]
