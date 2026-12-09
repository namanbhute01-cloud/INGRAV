"""Runtime monitoring policy: which object names to keep and at what score."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, field_validator


class MonitorConfig(BaseModel):
    """Per-camera class filter and confidence threshold.

    An empty ``classes`` list is intentional: it monitors every object Mirage
    names.  Names are open-vocabulary, so the operator can type any label the
    model may return, or use the vehicle aliases defined by Module 01.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    classes: list[str] = Field(
        default_factory=lambda: ["truck", "bus", "car"],
        max_length=50,
        description="Canonical object names to keep; empty means monitor all",
    )
    conf: float = Field(
        default=0.10,
        gt=0.0,
        lt=1.0,
        description="Minimum detection score kept by the live tracker",
    )

    @field_validator("classes", mode="before")
    @classmethod
    def _split_comma_string(cls, value: object) -> object:
        if isinstance(value, str):
            return [part.strip() for part in value.split(",") if part.strip()]
        return value

    @field_validator("classes")
    @classmethod
    def _clean_classes(cls, value: list[str]) -> list[str]:
        cleaned: list[str] = []
        for name in value:
            text = name.strip().lower()
            if not text:
                continue
            if len(text) > 80:
                raise ValueError("class names must be 80 characters or fewer")
            cleaned.append(text)
        if len(set(cleaned)) != len(cleaned):
            raise ValueError("class names must be unique")
        return cleaned

    @property
    def label(self) -> str:
        """Compact UI label."""
        return ", ".join(self.classes) if self.classes else "all objects"
