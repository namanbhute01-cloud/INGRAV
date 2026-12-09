"""Detection matching and accuracy metrics against optional ground truth."""

from __future__ import annotations

from dataclasses import dataclass

from ingrav.contracts.geometry import iou
from ingrav.contracts.types import PRect
from ingrav.foundation.detection.types import Detection


@dataclass(frozen=True, slots=True)
class GroundTruth:
    """One annotated object in full-frame pixels."""

    class_name: str
    box: PRect

    def __post_init__(self) -> None:
        if not self.class_name.strip():
            raise ValueError("ground-truth class_name must not be empty")
        if self.box.w <= 0 or self.box.h <= 0:
            raise ValueError("ground-truth box must have positive area")


@dataclass(frozen=True, slots=True)
class FrameMatch:
    """Match counts for one frame."""

    true_positives: int
    false_positives: int
    false_negatives: int
    iou_sum: float


@dataclass(frozen=True, slots=True)
class AccuracyReport:
    """Aggregated precision, recall and mean IoU."""

    true_positives: int
    false_positives: int
    false_negatives: int
    iou_sum: float
    frames: int
    iou_threshold: float

    @property
    def precision(self) -> float:
        denominator = self.true_positives + self.false_positives
        return self.true_positives / denominator if denominator else 0.0

    @property
    def recall(self) -> float:
        denominator = self.true_positives + self.false_negatives
        return self.true_positives / denominator if denominator else 0.0

    @property
    def f1(self) -> float:
        p = self.precision
        r = self.recall
        return 2 * p * r / (p + r) if p + r else 0.0

    @property
    def mean_iou(self) -> float:
        return self.iou_sum / self.true_positives if self.true_positives else 0.0

    def as_dict(self) -> dict[str, object]:
        """JSON-friendly representation."""
        return {
            "frames": self.frames,
            "iou_threshold": self.iou_threshold,
            "true_positives": self.true_positives,
            "false_positives": self.false_positives,
            "false_negatives": self.false_negatives,
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1": round(self.f1, 4),
            "mean_iou": round(self.mean_iou, 4),
        }


def match_frame(
    predictions: list[Detection] | tuple[Detection, ...],
    ground_truths: list[GroundTruth] | tuple[GroundTruth, ...],
    *,
    iou_threshold: float = 0.5,
) -> FrameMatch:
    """Greedily match predictions to ground truth by class and IoU.

    Each ground-truth object can be used once.  Predictions are considered in
    descending confidence order, which is the standard evaluation convention.
    """
    if not 0.0 < iou_threshold <= 1.0:
        raise ValueError("iou_threshold must be in (0, 1]")
    ordered = sorted(predictions, key=lambda item: item.conf, reverse=True)
    used: set[int] = set()
    true_positives = 0
    iou_sum = 0.0
    for prediction in ordered:
        best_index: int | None = None
        best_iou = 0.0
        for index, truth in enumerate(ground_truths):
            if index in used:
                continue
            if truth.class_name.strip().lower() != prediction.class_name.strip().lower():
                continue
            overlap = iou(prediction.box, truth.box)
            if overlap > best_iou:
                best_iou = overlap
                best_index = index
        if best_index is not None and best_iou >= iou_threshold:
            used.add(best_index)
            true_positives += 1
            iou_sum += best_iou
    false_positives = len(predictions) - true_positives
    false_negatives = len(ground_truths) - true_positives
    return FrameMatch(
        true_positives=true_positives,
        false_positives=max(false_positives, 0),
        false_negatives=max(false_negatives, 0),
        iou_sum=iou_sum,
    )


class AccuracyAccumulator:
    """Accumulate per-frame matches into an :class:`AccuracyReport`."""

    def __init__(self, *, iou_threshold: float = 0.5) -> None:
        if not 0.0 < iou_threshold <= 1.0:
            raise ValueError("iou_threshold must be in (0, 1]")
        self._iou_threshold = iou_threshold
        self._tp = 0
        self._fp = 0
        self._fn = 0
        self._iou_sum = 0.0
        self._frames = 0

    def add(
        self,
        predictions: list[Detection] | tuple[Detection, ...],
        ground_truths: list[GroundTruth] | tuple[GroundTruth, ...],
    ) -> None:
        """Match and accumulate one frame."""
        match = match_frame(predictions, ground_truths, iou_threshold=self._iou_threshold)
        self._tp += match.true_positives
        self._fp += match.false_positives
        self._fn += match.false_negatives
        self._iou_sum += match.iou_sum
        self._frames += 1

    def report(self) -> AccuracyReport:
        """Return the current aggregate."""
        return AccuracyReport(
            true_positives=self._tp,
            false_positives=self._fp,
            false_negatives=self._fn,
            iou_sum=self._iou_sum,
            frames=self._frames,
            iou_threshold=self._iou_threshold,
        )


def parse_ground_truth(
    values: list[dict[str, object]],
) -> list[GroundTruth]:
    """Parse ``[{"class": "truck", "box": [x0,y0,x1,y1]}, ...]``."""
    truths: list[GroundTruth] = []
    for item in values:
        class_name = str(item.get("class", "")).strip()
        box = item.get("box")
        if not class_name or not isinstance(box, (list, tuple)) or len(box) != 4:
            raise ValueError(f"invalid ground-truth entry: {item!r}")
        x0, y0, x1, y1 = (int(value) for value in box)
        truths.append(GroundTruth(class_name=class_name, box=PRect(x0, y0, x1, y1)))
    return truths
