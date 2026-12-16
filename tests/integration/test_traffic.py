"""Runs under changing traffic: exact indexes, the closure invariant, honest predictions."""

from __future__ import annotations

import numpy as np
import pytest

from dispatch_sim.config import AreaBounds, ScenarioConfig, TrafficConfig
from dispatch_sim.engine import SimulationEngine
from dispatch_sim.geo.road import RoadGraph
from dispatch_sim.geo.road.graph import CLOSED
from dispatch_sim.traffic import TrafficSchedule, synthetic_schedule
from dispatch_sim.traffic.schedule import strongly_connected_without
from dispatch_sim.travel import TrafficTravelModel

pytestmark = pytest.mark.skipif("madison" not in RoadGraph.available(), reason="no graph")

BOUNDS = AreaBounds(min_lat=43.03, max_lat=43.12, min_lon=-89.48, max_lon=-89.30)


def _config(strategy: str = "batched", **traffic: object) -> ScenarioConfig:
    return ScenarioConfig(
        seed=11,
        duration_minutes=40,
        area_bounds=BOUNDS,
        num_dashers=60,
        arrival_rate_per_min=4,
        strategy=strategy,  # type: ignore[arg-type]
        travel_model="traffic",
        world="road",
        city="madison",
        traffic=TrafficConfig(**traffic),  # type: ignore[arg-type]
    )


def _assignments(config: ScenarioConfig) -> list[tuple[str, str | None]]:
    return [(o["id"], o["dasher_id"]) for o in SimulationEngine.from_config(config).run().orders]


def test_traffic_runs_are_deterministic() -> None:
    config = _config(closures_per_hour=20, incidents_per_hour=20)
    assert SimulationEngine.from_config(config).run().to_json() == (
        SimulationEngine.from_config(config).run().to_json()
    )


@pytest.mark.parametrize("strategy", ["h3_greedy", "hungarian_batch", "batched"])
def test_indexes_stay_exact_under_a_time_cost(
    strategy: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _config(strategy, closures_per_hour=20, incidents_per_hour=20)
    monkeypatch.setenv("DISPATCH_GEO_INDEX", "road")
    road = _assignments(config)
    monkeypatch.setenv("DISPATCH_GEO_INDEX", "h3")
    assert _assignments(config) == road


def test_greedy_index_matches_brute_force() -> None:
    config = _config("naive", closures_per_hour=20)
    assert _assignments(config) == _assignments(_config("h3_greedy", closures_per_hour=20))


def test_no_arc_is_entered_while_closed() -> None:
    engine = SimulationEngine.from_config(_config(closures_per_hour=400, incidents_per_hour=30))
    travel = engine.travel
    assert isinstance(travel, TrafficTravelModel)
    travel.audit = []
    result = engine.run()
    assert result.stats["metrics"]["traffic"]["reroutes"] > 0
    for arcs, entered in travel.audit:
        for arc, at in zip(arcs.tolist(), entered.tolist(), strict=True):
            assert travel.actual(travel.schedule.epoch_at(at))[arc] != CLOSED
    for epoch in range(travel.schedule.epochs):
        assert strongly_connected_without(travel.graph, travel.schedule.closed(epoch))
    # Nor is any forbidden turn ever driven, reroutes included.
    restrictions = travel.graph.turn_restrictions
    if restrictions is not None:
        forbidden = set(
            zip(restrictions.from_arc.tolist(), restrictions.to_arc.tolist(), strict=True)
        )
        for arcs, _ in travel.audit:
            assert not forbidden & set(zip(arcs[:-1].tolist(), arcs[1:].tolist(), strict=True))


def test_free_flow_predictions_are_exact() -> None:
    stats = SimulationEngine.from_config(_config(source="free-flow")).run().stats
    traffic = stats["metrics"]["traffic"]
    assert traffic["legs"] > 0
    assert traffic["eta_max_abs_error_s"] < 1e-6
    assert traffic["reroutes"] == 0


def test_synthetic_schedule_is_seeded_and_simulated() -> None:
    graph = RoadGraph.for_city("madison", metric="time")
    a = synthetic_schedule(graph, seed=3, duration_s=3600)
    b = synthetic_schedule(graph, seed=3, duration_s=3600)
    assert a.simulated and "simulated" in a.label
    assert np.array_equal(a.factor, b.factor) and (a.factor >= 1).all()
    assert all(np.array_equal(x[0], y[0]) for x, y in zip(a.overrides, b.overrides, strict=True))


def test_drive_matches_arc_by_arc_reference() -> None:
    graph = RoadGraph.for_city("madison", metric="time")
    schedule = synthetic_schedule(graph, seed=5, duration_s=1800, epoch_s=60, closures_per_hour=200)
    travel = TrafficTravelModel(graph=graph, schedule=schedule)
    rng = np.random.default_rng(0)
    for _ in range(30):
        source, target = (int(v) for v in rng.integers(0, len(graph), 2))
        _, arcs = travel.plan(source, target)
        start = float(rng.uniform(0, 1500))
        drive = travel.drive(arcs, start)
        at, blocked_at = start, None
        for i, arc in enumerate(arcs.tolist()):
            weight = int(travel.actual(schedule.epoch_at(at))[arc])
            if weight == CLOSED:
                blocked_at = i
                break
            at += weight / 100
        assert drive.blocked == (blocked_at is not None)
        assert len(drive.arcs) == (blocked_at if blocked_at is not None else len(arcs))
        assert drive.until == pytest.approx(at, abs=1e-6)


def test_config_records_are_unchanged_without_traffic() -> None:
    plain = ScenarioConfig(
        seed=1, duration_minutes=5, area_bounds=BOUNDS, num_dashers=1, arrival_rate_per_min=1
    )
    assert "traffic" not in plain.to_record()
    with pytest.raises(ValueError, match="only applies"):
        ScenarioConfig(**{**plain.model_dump(), "traffic": TrafficConfig()})
    assert _config(planning="free-flow").scenario_id().endswith("-traffic-synthetic-plan-free-flow")


def test_free_flow_schedule_has_one_epoch() -> None:
    schedule = TrafficSchedule.free_flow(4)
    assert schedule.epochs == 1
    assert schedule.weights(0, np.array([5, 6, 7, 8], dtype=np.uint32)).tolist() == [5, 6, 7, 8]
