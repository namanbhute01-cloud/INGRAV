"""A-13: pipeline and service with fake backends, degraded paths and retries."""

from __future__ import annotations

from datetime import timedelta

import numpy as np
import pytest

from anpr_core.aggregate.aggregator import ConsensusPolicy
from anpr_core.association import AssociationPolicy
from anpr_core.detect.fake import FakePlateDetector
from anpr_core.errors import DetectorError
from anpr_core.ocr.fake import FakePlateOcr
from anpr_core.pipeline import AnprPipeline
from anpr_core.preprocess.plate import PreprocessConfig
from anpr_core.quality.gate import QualityThresholds
from anpr_core.scheduler import SchedulePolicy
from anpr_core.search.region import SearchPolicy, search_region
from anpr_core.service import AnprService
from conftest import BASE_TS, STATE_CODES, frame, tracked_vehicle
from ingrav_contracts.types import FrameRef, PlateStatus, PRect, TrackedVehicle

FULL_ROI = PRect(0, 0, 1280, 720)


class SpyDetector(FakePlateDetector):
    def __init__(self) -> None:
        super().__init__()
        self.shapes: list[tuple[int, ...]] = []
        self.calls = 0

    def detect(self, image_bgr: np.ndarray, *, imgsz: int | None = None) -> list:
        self.calls += 1
        self.shapes.append(image_bgr.shape)
        return super().detect(image_bgr, imgsz=imgsz)


class FailingDetector(FakePlateDetector):
    def detect(self, image_bgr: np.ndarray, *, imgsz: int | None = None) -> list:
        raise DetectorError("scripted detector failure")


def _pipeline(
    *,
    detector: object | None = None,
    ocr: object | None = None,
    roi: PRect = FULL_ROI,
    search: SearchPolicy | None = None,
    schedule: SchedulePolicy | None = None,
    association: AssociationPolicy | None = None,
    quality: QualityThresholds | None = None,
    preprocess: PreprocessConfig | None = None,
) -> AnprPipeline:
    return AnprPipeline(
        detector or FakePlateDetector(),
        ocr or FakePlateOcr(),
        padded_roi=roi,
        state_codes=STATE_CODES,
        quality=quality,
        search=search,
        preprocess=preprocess,
        schedule=schedule
        or SchedulePolicy(detect_every_n_samples=1, ocr_min_interval_s=0.0, max_ocr_per_track=20),
        association=association,
    )  # type: ignore[arg-type]


def _service(
    pipeline: AnprPipeline,
    *,
    min_frames: int = 3,
    stop_after_confirmed_extra: int = 2,
) -> AnprService:
    return AnprService(
        pipeline,
        state_codes=STATE_CODES,
        consensus=ConsensusPolicy(
            min_frames=min_frames,
            min_agreement=0.60,
            min_weight=0.0,
            char_vote=False,
            stop_after_confirmed_extra=stop_after_confirmed_extra,
        ),
    )


def _frame(index: int, *, image: np.ndarray | None = None) -> FrameRef:
    return frame(
        frame_seq=index,
        ts=BASE_TS + timedelta(milliseconds=250 * index),
        image=image,
    )


def _vehicle(index: int, *, track_id: int = 1, box: PRect | None = None) -> TrackedVehicle:
    return tracked_vehicle(
        track_id=track_id,
        frame_seq=index,
        ts=BASE_TS + timedelta(milliseconds=250 * index),
        box=box,
    )


def test_fake_end_to_end_produces_a_plate_list() -> None:
    service = _service(_pipeline())
    statuses = []
    for index in range(5):
        readings = service.process(_frame(index), [_vehicle(index)])
        statuses.extend(reading.status for reading in readings)

    assert PlateStatus.PROVISIONAL in statuses
    assert PlateStatus.CONFIRMED in statuses
    final = service.finalise(1, fallback_ts=BASE_TS + timedelta(seconds=2))
    assert final.status is PlateStatus.CONFIRMED
    assert final.text_final == "MH12AB1234"
    assert final.valid_format == "standard"
    assert final.frames_used >= 3
    assert final.confidence == pytest.approx(0.9)
    assert service.stats.observations >= 3
    assert service.stats.ocr_calls >= 3


def test_unknown_format_text_survives_pipeline_and_service() -> None:
    service = _service(_pipeline(ocr=FakePlateOcr(text="WD9123A")))
    for index in range(3):
        service.process(_frame(index), [_vehicle(index)])

    final = service.finalise(1, fallback_ts=BASE_TS + timedelta(seconds=2))
    assert final.text_final == "WD9123A"
    assert final.valid_format == "none"
    assert final.status is PlateStatus.PROVISIONAL


def test_unreadable_pass_is_still_recorded() -> None:
    pipeline = _pipeline(detector=FakePlateDetector(empty=True))
    service = _service(pipeline)
    for index in range(2):
        assert service.process(_frame(index), [_vehicle(index)]) == ()

    final = service.finalise(1, fallback_ts=BASE_TS + timedelta(seconds=1))
    assert final.status is PlateStatus.UNREADABLE
    assert final.text_final is None
    assert final.valid_format == "none"
    assert final.frames_used == 0
    assert pipeline.stats.observations == 0

    # Finalising twice is safe and does not re-run the pipeline.
    assert service.finalise(1).status is PlateStatus.UNREADABLE


def test_detector_exception_is_degraded_and_counted() -> None:
    pipeline = _pipeline(detector=FailingDetector())
    service = _service(pipeline)
    for index in range(3):
        assert service.process(_frame(index), [_vehicle(index)]) == ()

    assert pipeline.stats.detector_errors == 3
    assert pipeline.stats.error_types == {"DetectorError": 3}
    assert pipeline.stats.detections_raw == 0
    final = service.finalise(1, fallback_ts=BASE_TS + timedelta(seconds=1))
    assert final.status is PlateStatus.UNREADABLE


def test_ocr_exception_is_degraded_and_counted() -> None:
    pipeline = _pipeline(ocr=FakePlateOcr(fail=True))
    service = _service(pipeline)
    readings = service.process(_frame(0), [_vehicle(0)])
    assert len(readings) == 1
    assert readings[0].status is PlateStatus.PROVISIONAL
    assert readings[0].text_final is None

    observations = pipeline.process(_frame(1), [_vehicle(1)])
    assert len(observations) == 1
    observation = observations[0]
    assert observation.text_raw == ""
    assert observation.text_norm == ""
    assert observation.ocr_confidence == 0.0
    assert observation.valid_format == "none"
    assert pipeline.stats.ocr_errors >= 1
    assert pipeline.stats.error_types["OcrError"] >= 1

    final = service.finalise(1, fallback_ts=BASE_TS + timedelta(seconds=1))
    assert final.status is PlateStatus.UNREADABLE


def test_flat_frame_is_rejected_by_the_quality_gate() -> None:
    flat = np.full((720, 1280, 3), 80, dtype=np.uint8)
    pipeline = _pipeline()
    service = _service(pipeline)
    assert service.process(_frame(0, image=flat), [_vehicle(0)]) == ()
    assert pipeline.stats.quality_rejected.get("blurry", 0) >= 1
    assert pipeline.stats.observations == 0


def test_detector_only_receives_the_search_region_array() -> None:
    spy = SpyDetector()
    roi = PRect(350, 250, 950, 710)
    pipeline = _pipeline(detector=spy, roi=roi)
    vehicle = _vehicle(0)
    pipeline.process(_frame(0), [vehicle])

    region = search_region(vehicle.box, roi, frame_w=1280, frame_h=720)
    assert region is not None
    assert spy.calls == 1
    assert spy.shapes == [(region.rect.h, region.rect.w, 3)]
    assert region.rect.x0 >= roi.x0 and region.rect.x1 <= roi.x1
    assert region.rect.y0 >= roi.y0 and region.rect.y1 <= roi.y1


def test_vehicle_outside_roi_is_never_inferred() -> None:
    spy = SpyDetector()
    pipeline = _pipeline(detector=spy, roi=PRect(0, 0, 300, 300))
    assert pipeline.process(_frame(0), [_vehicle(0)]) == []
    assert spy.calls == 0
    assert pipeline.stats.detection_calls == 0


def test_unassociated_plate_is_retried_for_one_second() -> None:
    detector = FakePlateDetector(boxes=[(0.02, 0.02, 0.32, 0.12)], confidence=0.9)
    pipeline = _pipeline(
        detector=detector,
        search=SearchPolicy(vehicle_pad_pct=0.5),
        association=AssociationPolicy(
            retry_window_s=1.0,
            nearest_tolerance_px=0.0,
            nearest_scale=0.0,
        ),
    )
    first_vehicle = _vehicle(0, track_id=1)
    assert pipeline.process(_frame(0), [first_vehicle]) == []
    assert pipeline.stats.unassociated == 0

    late_vehicle = _vehicle(1, track_id=2, box=PRect(150, 100, 500, 250))
    readings = pipeline.process(_frame(1), [first_vehicle, late_vehicle])
    assert any(reading.track_id == 2 for reading in readings)
    assert pipeline.stats.associated >= 1


def test_unassociated_plate_expires_and_is_counted() -> None:
    detector = FakePlateDetector(boxes=[(0.02, 0.02, 0.32, 0.12)], confidence=0.9)
    pipeline = _pipeline(
        detector=detector,
        search=SearchPolicy(vehicle_pad_pct=0.5),
        association=AssociationPolicy(
            retry_window_s=0.5,
            nearest_tolerance_px=0.0,
            nearest_scale=0.0,
        ),
    )
    pipeline.process(_frame(0), [_vehicle(0)])
    later = frame(
        frame_seq=10,
        ts=BASE_TS + timedelta(seconds=2),
        image=np.random.default_rng(10).integers(30, 220, (720, 1280, 3), dtype=np.uint8),
    )
    assert pipeline.process(later, []) == []
    assert pipeline.stats.unassociated == 1


def test_early_stop_after_extra_ocrs() -> None:
    pipeline = _pipeline()
    service = _service(pipeline, stop_after_confirmed_extra=1)
    total = 0
    for index in range(5):
        readings = service.process(_frame(index), [_vehicle(index)])
        total += len(readings)
        if index >= 4:
            assert readings == ()
    assert total == 4
    assert pipeline.stats.ocr_calls == 4
    assert pipeline.is_stopped(1)
    service.forget(1)
    assert not pipeline.is_stopped(1)


def test_pipeline_lifecycle_and_stats_snapshot() -> None:
    detector = FakePlateDetector()
    ocr = FakePlateOcr()
    pipeline = AnprPipeline(
        detector,
        ocr,
        padded_roi=FULL_ROI,
        state_codes=STATE_CODES,
        schedule=SchedulePolicy(ocr_min_interval_s=0.0),
        preprocess=PreprocessConfig(clahe=False),
    )
    pipeline.load()
    assert detector.loaded and ocr.loaded
    assert pipeline.detector_info["name"] == "fake"
    assert pipeline.ocr_info["name"] == "fake"

    pipeline.process(_frame(0), [tracked_vehicle(camera="cam-2")])
    assert pipeline.stats.frames_processed == 1
    assert pipeline.stats.vehicles_seen == 0
    snapshot = pipeline.stats.snapshot()
    assert snapshot["frames_processed"] == 1
    assert isinstance(snapshot["quality_rejected"], dict)

    pipeline.set_padded_roi(PRect(0, 0, 640, 480))
    assert pipeline.padded_roi == PRect(0, 0, 640, 480)
    pipeline.set_padded_roi(PRect(0, 0, 640, 480))  # idempotent
    assert pipeline.padded_roi == PRect(0, 0, 640, 480)

    pipeline.stop_track(3)
    assert pipeline.is_stopped(3)
    pipeline.forget_track(3)
    assert not pipeline.is_stopped(3)
    pipeline.reset_state()
    pipeline.unload()
    assert not detector.loaded and not ocr.loaded

    with pytest.raises(ValueError, match="padded_roi"):
        AnprPipeline(detector, ocr, padded_roi=PRect(0, 0, 0, 10))
    with pytest.raises(ValueError, match="track_id"):
        pipeline.stop_track(-1)
    with pytest.raises(ValueError, match="positive area"):
        pipeline.set_padded_roi(PRect(0, 0, 0, 10))


def test_service_reset_and_finalise_all() -> None:
    service = _service(_pipeline(), min_frames=1)
    service.process(
        _frame(0),
        [
            _vehicle(0, track_id=1),
            _vehicle(0, track_id=2, box=PRect(100, 100, 500, 400)),
        ],
    )
    readings = service.finalise_all(fallback_ts=BASE_TS + timedelta(seconds=1))
    assert {reading.track_id for reading in readings} == {1, 2}
    service.reset()
    assert service.aggregator.track_ids() == ()
