"""Tests for the runtime services introduced by the platform layout."""

from __future__ import annotations

import queue
import threading
import time

import pytest

from ingrav.runtime.health import HealthRegistry, aggregate_status
from ingrav.runtime.pipeline import LanePolicy, PipelineConfigError, PipelineGraph
from ingrav.runtime.queues import DropOldestQueue, LatestValue, LosslessQueue
from ingrav.runtime.registry import Registry, RegistryError
from ingrav.runtime.supervisor import Supervisor


def test_registry_rejects_duplicates_and_names_missing_items() -> None:
    registry: Registry[str] = Registry("backend")
    registry.register("fake", "fake-backend")
    assert registry.get("fake") == "fake-backend"
    assert registry.names() == ("fake",)
    with pytest.raises(RegistryError):
        registry.register("fake", "other")
    with pytest.raises(RegistryError, match="available: fake"):
        registry.get("missing")


def test_latest_value_keeps_only_the_newest_item() -> None:
    latest: LatestValue[int] = LatestValue()
    assert latest.get() is None
    assert latest.put(1) == 0
    assert latest.put(2) == 1
    assert latest.get() == 2
    assert latest.dropped == 1
    assert latest.put_count == 2
    latest.clear()
    assert latest.get() is None


def test_drop_oldest_queue_reports_drops() -> None:
    items: DropOldestQueue[int] = DropOldestQueue(2)
    assert items.put(1) is False
    assert items.put(2) is False
    assert items.put(3) is True
    assert items.get(timeout=0.1) == 2
    assert items.get(timeout=0.1) == 3
    assert items.dropped == 1
    with pytest.raises(queue.Empty):
        items.get(timeout=0.01)


def test_lossless_queue_blocks_instead_of_dropping() -> None:
    items: LosslessQueue[int] = LosslessQueue(1)
    items.put(1)
    with pytest.raises(queue.Full):
        items.put(2, timeout=0.01)
    assert items.qsize() == 1


def test_health_aggregation_never_hides_a_failure() -> None:
    assert aggregate_status({"camera": "ok", "storage": "ok"}) == "ok"
    assert aggregate_status({"camera": "reconnecting", "storage": "ok"}) == "degraded"
    assert aggregate_status({"camera": "ok", "storage": "failed"}) == "failed"

    registry = HealthRegistry()
    registry.set("camera", "ok")
    registry.set("storage", "failed", "disk full")
    snapshot = registry.snapshot()
    assert snapshot["status"] == "failed"
    assert snapshot["components"]["storage"]["detail"] == "disk full"


def test_pipeline_graph_orders_dependencies_and_rejects_cycles() -> None:
    graph = PipelineGraph.from_mapping(
        {
            "pipeline": {
                "stages": [
                    {"id": "store", "uses": "storage", "depends_on": ["zones"]},
                    {"id": "detect", "uses": "detection"},
                    {"id": "zones", "uses": "zone_events", "depends_on": ["track"]},
                    {"id": "track", "uses": "tracking", "depends_on": ["detect"]},
                ]
            }
        }
    )
    assert graph.order == ("detect", "track", "zones", "store")

    with pytest.raises(PipelineConfigError, match="cycle"):
        PipelineGraph.from_mapping(
            {
                "pipeline": {
                    "stages": [
                        {"id": "a", "uses": "x", "depends_on": ["b"]},
                        {"id": "b", "uses": "y", "depends_on": ["a"]},
                    ]
                }
            }
        )


def test_lane_policy_is_explicit_about_loss() -> None:
    assert LanePolicy("lossy", maxsize=2).drops_oldest is True
    assert LanePolicy("lossless", maxsize=128).blocks_producer is True
    with pytest.raises(ValueError):
        LanePolicy("lossy", maxsize=0)


def test_supervisor_restarts_a_worker_and_records_health() -> None:
    calls = 0
    finished = threading.Event()

    def worker(stop: threading.Event) -> None:
        nonlocal calls
        calls += 1
        if calls >= 2:
            finished.set()
            stop.set()

    supervisor = Supervisor(backoff_s=(0.01,))
    supervisor.add("test", worker)
    supervisor.start()
    assert finished.wait(2.0)
    supervisor.stop(timeout_s=2.0)
    health = supervisor.health()["test"]
    assert calls >= 2
    assert health["restarts"] >= 1
    assert health["state"] == "stopped"


def test_supervisor_reports_a_stalled_heartbeat() -> None:
    release = threading.Event()

    def worker(stop: threading.Event) -> None:
        release.wait(1.0)

    supervisor = Supervisor(backoff_s=(1.0,))
    supervisor.add("blocked", worker, restart=False)
    supervisor.start()
    supervisor.beat("blocked")
    assert supervisor.stalled(timeout_s=10.0) == ()
    time.sleep(0.01)
    assert supervisor.stalled(timeout_s=0.001) == ("blocked",)
    release.set()
    supervisor.stop(timeout_s=2.0)
