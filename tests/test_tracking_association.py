"""Cross-camera association rules and typed camera-topology config."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from ingrav.capabilities.tracking.association import (
    AssociationMode,
    AssociationPolicy,
    AssociationService,
    CameraTopology,
    CameraTransition,
    VehicleTracklet,
    edit_distance,
    normalize_plate,
)
from ingrav.runtime.config.settings import load_cameras_config
from ingrav.runtime.config.validate import ConfigError

BASE = datetime(2026, 12, 14, 10, 0, tzinfo=timezone.utc)


def _tracklet(
    name: str,
    camera: str,
    *,
    start: float = 0.0,
    duration: float = 4.0,
    vehicle_class: str = "truck",
    plate: str | None = None,
    plate_conf: float | None = None,
    class_conf: float | None = None,
) -> VehicleTracklet:
    return VehicleTracklet(
        tracklet_id=name,
        camera_id=camera,
        local_track_id=1,
        vehicle_class=vehicle_class,
        first_seen=BASE + timedelta(seconds=start),
        last_seen=BASE + timedelta(seconds=start + duration),
        plate_text=plate,
        plate_confidence=plate_conf,
        class_confidence=class_conf,
    )


def _topology() -> CameraTopology:
    return CameraTopology(
        transitions=(
            CameraTransition("C01", "C03", 10, 60),
            CameraTransition("C03", "C07", 10, 60),
            CameraTransition("C07", "C09", 10, 60),
        ),
        overlap_pairs=frozenset({frozenset(("C01", "C03")), frozenset(("C03", "C07"))}),
    )


def _service(
    mode: AssociationMode = AssociationMode.REVIEW_ONLY,
    **kwargs: float | int,
) -> AssociationService:
    return AssociationService(_topology(), AssociationPolicy(mode=mode, **kwargs))


def test_tracklet_rejects_naive_times_and_normalises_empty_plate() -> None:
    with pytest.raises(ValueError, match="timezone-aware"):
        VehicleTracklet(
            tracklet_id="t",
            camera_id="C01",
            local_track_id=1,
            vehicle_class="truck",
            first_seen=datetime(2026, 12, 14, 10, 0),
            last_seen=BASE,
        )

    normalized = _tracklet("t", "C01", plate="   ", plate_conf=0.9)
    assert normalized.plate_text is None
    assert normalized.plate_confidence is None


def test_tracklet_rejects_inverted_window_and_bad_confidence() -> None:
    with pytest.raises(ValueError, match="last_seen"):
        VehicleTracklet(
            tracklet_id="t",
            camera_id="C01",
            local_track_id=1,
            vehicle_class="truck",
            first_seen=BASE,
            last_seen=BASE - timedelta(seconds=1),
        )
    with pytest.raises(ValueError, match="plate_confidence"):
        _tracklet("t", "C01", plate="MH12AB1234", plate_conf=1.5)


def test_topology_lookup_and_duplicate_edges() -> None:
    topology = _topology()
    edge = topology.transition("C01", "C03")
    assert edge is not None and edge.min_travel_s == pytest.approx(10)
    assert topology.transition("C03", "C01") is None
    assert topology.overlaps("C03", "C01")
    assert not topology.overlaps("C01", "C07")
    assert topology.cameras() == frozenset({"C01", "C03", "C07", "C09"})
    with pytest.raises(ValueError, match="duplicate"):
        CameraTopology(transitions=(CameraTransition("C01", "C03", 1, 2),) * 2)


def test_plate_normalisation_is_comparison_only() -> None:
    assert normalize_plate(" mh-12 ab 1234 ") == "MH12AB1234"
    assert normalize_plate("   ") is None
    assert edit_distance("MH12AB1234", "MH12AB1235") == 1


def test_off_mode_produces_no_candidates() -> None:
    service = _service(AssociationMode.OFF)
    prior = _tracklet("a", "C01", plate="MH12AB1234", plate_conf=0.99)
    new = _tracklet("b", "C03", start=30, plate="MH12AB1234", plate_conf=0.99)
    assert service.suggest(new, [prior]) == ()


def test_review_only_returns_a_suggestion_and_never_auto_links() -> None:
    service = _service()
    prior = _tracklet("a", "C01", plate="MH12AB1234", plate_conf=0.99)
    new = _tracklet("b", "C03", start=30, plate="MH12AB1234", plate_conf=0.99)
    (candidate,) = service.suggest(new, [prior])
    assert candidate.prior is prior
    assert candidate.auto_linked is False
    assert "travel_window" in candidate.reasons
    assert "plate_exact" in candidate.reasons


def test_auto_strict_links_one_exact_confident_plate() -> None:
    service = _service(AssociationMode.AUTO_STRICT)
    prior = _tracklet("a", "C01", plate="MH12AB1234", plate_conf=0.90)
    new = _tracklet("b", "C03", start=30, plate="mh-12ab 1234", plate_conf=0.95)
    (candidate,) = service.suggest(new, [prior])
    assert candidate.auto_linked is True
    assert candidate.ambiguous is False
    assert candidate.travel_s == pytest.approx(26.0)
    assert "exact_plate_match" in candidate.reasons


def test_auto_strict_does_not_link_a_weak_plate() -> None:
    service = _service(AssociationMode.AUTO_STRICT)
    prior = _tracklet("a", "C01", plate="MH12AB1234", plate_conf=0.40)
    new = _tracklet("b", "C03", start=30, plate="MH12AB1234", plate_conf=0.95)
    (candidate,) = service.suggest(new, [prior])
    assert candidate.auto_linked is False
    assert "plate_low_confidence" in candidate.reasons


def test_overlapping_views_are_never_auto_linked() -> None:
    service = _service(AssociationMode.AUTO_STRICT)
    prior = _tracklet("a", "C01", start=0, duration=30, plate="MH12AB1234", plate_conf=0.99)
    new = _tracklet("b", "C03", start=10, duration=30, plate="MH12AB1234", plate_conf=0.99)
    (candidate,) = service.suggest(new, [prior])
    assert candidate.auto_linked is False
    assert candidate.travel_s is None
    assert "overlapping_views" in candidate.reasons


def test_same_camera_unknown_edge_and_reversed_time_are_rejected() -> None:
    service = _service()
    prior = _tracklet("a", "C01", duration=10)
    same_camera = _tracklet("b", "C01", start=20)
    assert service.suggest(same_camera, [prior]) == ()

    no_edge = _tracklet("c", "C09", start=20)
    assert service.suggest(no_edge, [prior]) == ()

    # C07 -> C09 is a real edge but the new tracklet predates the old one and
    # the views do not overlap, so time reversal must reject it.
    prior_c07 = _tracklet("d", "C07", duration=10)
    reversed_time = _tracklet("e", "C09", start=5)
    assert service.suggest(reversed_time, [prior_c07]) == ()


def test_travel_window_and_class_mismatch_are_rejected() -> None:
    service = _service()
    prior = _tracklet("a", "C01", duration=4)
    too_late = _tracklet("b", "C03", start=200)
    assert service.suggest(too_late, [prior]) == ()

    wrong_class = _tracklet("c", "C03", start=30, vehicle_class="bus")
    assert service.suggest(wrong_class, [prior]) == ()


def test_conflicting_strong_plate_is_rejected_but_weak_is_reviewed() -> None:
    service = _service(AssociationMode.AUTO_STRICT)
    prior = _tracklet("a", "C01", plate="MH12AB1234", plate_conf=0.95)
    conflict = _tracklet("b", "C03", start=30, plate="KA01XY9999", plate_conf=0.95)
    assert service.suggest(conflict, [prior]) == ()

    weak = _tracklet("c", "C03", start=30, plate="KA01XY9999", plate_conf=0.20)
    (candidate,) = service.suggest(weak, [prior])
    assert candidate.auto_linked is False
    assert candidate.ambiguous is True
    assert "plate_conflict_low_confidence" in candidate.reasons


def test_edit_distance_one_plate_is_ambiguous_and_never_auto_linked() -> None:
    service = _service(AssociationMode.AUTO_STRICT)
    prior = _tracklet("a", "C01", plate="MH12AB1234", plate_conf=0.99)
    new = _tracklet("b", "C03", start=30, plate="MH12AB1235", plate_conf=0.99)
    (candidate,) = service.suggest(new, [prior])
    assert candidate.ambiguous is True
    assert candidate.auto_linked is False
    assert "plate_ambiguous" in candidate.reasons


def test_close_ranked_candidates_block_auto_link() -> None:
    service = _service(AssociationMode.AUTO_STRICT)
    first = _tracklet("a", "C01", plate="MH12AB1234", plate_conf=0.90)
    second = _tracklet("b", "C01", start=0.1, plate="MH12AB1234", plate_conf=0.90)
    new = _tracklet("c", "C03", start=30, plate="MH12AB1234", plate_conf=0.90)
    candidates = service.suggest(new, [first, second])
    assert len(candidates) == 2
    assert all(candidate.auto_linked is False for candidate in candidates)
    assert all("ambiguous_rank" in candidate.reasons for candidate in candidates)


def test_no_plate_suggestion_is_ranked_without_inventing_one() -> None:
    service = _service()
    prior = _tracklet("a", "C01", class_conf=0.8)
    new = _tracklet("b", "C03", start=30, class_conf=0.9)
    (candidate,) = service.suggest(new, [prior])
    assert candidate.score == pytest.approx(0.9)
    assert candidate.reasons == ("travel_window",)


def test_duplicate_plate_history_blocks_auto_link() -> None:
    service = _service(AssociationMode.AUTO_STRICT)
    strong = _tracklet("a", "C01", plate="MH12AB1234", plate_conf=0.99)
    weaker = _tracklet("b", "C01", start=0.1, plate="MH12AB1234", plate_conf=0.61)
    new = _tracklet("c", "C03", start=30, plate="MH12AB1234", plate_conf=0.99)
    candidates = service.suggest(new, [strong, weaker])
    assert len(candidates) == 2
    assert candidates[0].score - candidates[1].score >= service.policy.ambiguity_margin
    assert all(candidate.auto_linked is False for candidate in candidates)
    assert all("ambiguous_plate_history" in candidate.reasons for candidate in candidates)


def test_candidate_count_is_capped() -> None:
    service = _service(max_candidates=2)
    history = [
        _tracklet(f"a{index}", "C01", start=index * 0.1, plate="MH12AB1234", plate_conf=0.9)
        for index in range(5)
    ]
    new = _tracklet("b", "C03", start=30, plate="MH12AB1234", plate_conf=0.9)
    assert len(service.suggest(new, history)) == 2


def _camera_yaml(topology: str) -> str:
    return f"""
cameras:
  - id: C01
    name: Gate Front
    role: gate_entry
    source: {{type: file, url: data/samples/sample.mp4}}
    default_roi: {{x: 0.1, y: 0.1, w: 0.5, h: 0.5}}
  - id: C03
    name: Side View
    role: side_view
    source: {{type: file, url: data/samples/sample.mp4}}
    default_roi: {{x: 0.1, y: 0.1, w: 0.5, h: 0.5}}
{topology}
"""


def test_shipped_topology_is_typed_and_review_only() -> None:
    repo = Path(__file__).resolve().parents[1]
    cameras = load_cameras_config(repo / "config" / "cameras.yaml")
    assert cameras.multicamera is not None
    assert cameras.multicamera.association_mode == "review_only"
    assert cameras.multicamera.visit_close_after_s == 21_600.0
    assert cameras.camera_network is not None
    assert [(edge.from_camera, edge.to_camera) for edge in cameras.camera_network.transitions] == [
        ("C01", "C03"),
        ("C03", "C07"),
        ("C07", "C09"),
    ]
    overlap = cameras.overlap_groups
    assert overlap is not None
    assert {frozenset(group.cameras) for group in overlap} == {
        frozenset(("C01", "C03")),
        frozenset(("C03", "C07")),
        frozenset(("C07", "C09")),
    }


@pytest.mark.parametrize(
    ("topology", "message"),
    [
        (
            """
camera_network:
  transitions:
    - {from: C01, to: C07, min_travel_s: 10, max_travel_s: 20}
""",
            "unknown camera",
        ),
        (
            """
camera_network:
  transitions:
    - {from: C01, to: C03, min_travel_s: 30, max_travel_s: 20}
""",
            "max_travel_s",
        ),
        (
            """
overlap_groups:
  - {cameras: [C01, C01]}
""",
            "must be unique",
        ),
        (
            """
multicamera: {association_mode: automatic}
""",
            "association_mode",
        ),
        (
            """
multicamera: {visit_close_after_s: -1}
""",
            "visit_close_after_s",
        ),
    ],
)
def test_topology_config_validation(tmp_path: Path, topology: str, message: str) -> None:
    path = tmp_path / "cameras.yaml"
    path.write_text(_camera_yaml(topology), encoding="utf-8")
    with pytest.raises(ConfigError, match=message):
        load_cameras_config(path)
