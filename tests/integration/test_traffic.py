"""Runs under changing traffic: exact indexes, the closure invariant, honest predictions."""

from __future__ import annotations

import math
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from dispatch_sim.config import AreaBounds, ScenarioConfig, TrafficConfig
from dispatch_sim.engine import SimulationEngine
from dispatch_sim.geo.road import RoadGraph, native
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


def _reference_drive(
    travel: TrafficTravelModel, arcs: np.ndarray, start: float
) -> tuple[int | None, float]:
    """Arc by arc, as the model states it: a car moves at each epoch's speed, so at a
    boundary the unfinished fraction of the arc carries over at the next epoch's speed,
    rounded up to a centisecond. Entry is refused into an arc closed at that moment."""
    schedule = travel.schedule
    starts = [round(float(x) * 100) for x in schedule.starts]
    free = np.asarray(travel.graph.free_flow)
    t = math.ceil(round(start * 100, 6))
    for i, arc in enumerate(arcs.tolist()):
        e = schedule.epoch_at(t / 100)
        if travel.actual(e)[arc] == CLOSED:
            return i, t / 100
        left = Fraction(1)  # of the arc
        while True:
            speed_time = int(schedule.traversal(e, free)[arc])  # cs for the whole arc
            end = starts[e + 1] if e + 1 < len(starts) else None
            needed = left * speed_time
            if end is None or t + needed <= end:
                t += math.ceil(needed)
                break
            left -= Fraction(end - t, speed_time)
            t, e = end, e + 1
            # The integer rule: carry the leftover cs, rounded up, at the next speed.
            nxt = int(schedule.traversal(e, free)[arc])
            carried = math.ceil(left * nxt)
            left = Fraction(carried, nxt)
    return None, t / 100


def test_drive_matches_arc_by_arc_reference() -> None:
    graph = RoadGraph.for_city("madison", metric="time")
    schedule = synthetic_schedule(graph, seed=5, duration_s=1800, epoch_s=60, closures_per_hour=200)
    travel = TrafficTravelModel(graph=graph, schedule=schedule)
    rng = np.random.default_rng(0)
    blocked = 0
    for _ in range(40):
        source, target = (int(v) for v in rng.integers(0, len(graph), 2))
        _, arcs = travel.plan(source, target)
        start = float(rng.uniform(0, 1500))
        drive = travel.drive(arcs, start)
        blocked_at, until = _reference_drive(travel, arcs, start)
        blocked += blocked_at is not None
        assert drive.blocked == (blocked_at is not None)
        assert len(drive.arcs) == (blocked_at if blocked_at is not None else len(arcs))
        assert drive.until == until
    assert blocked  # the closure branch was exercised


def test_driving_is_fifo() -> None:
    """Setting off later never gets you there sooner, on any route, across any boundary."""
    graph = RoadGraph.for_city("madison", metric="time")
    schedule = synthetic_schedule(
        graph, seed=7, duration_s=3600, epoch_s=60, closures_per_hour=0, incidents_per_hour=60
    )
    travel = TrafficTravelModel(graph=graph, schedule=schedule)
    rng = np.random.default_rng(1)
    for _ in range(15):
        source, target = (int(v) for v in rng.integers(0, len(graph), 2))
        _, arcs = travel.plan(source, target)
        # One arc alone, and the whole route, departing every 13 s for 50 minutes.
        for route in (arcs[:1], arcs):
            arrivals = [travel.drive(route, t).until for t in np.arange(0.0, 3000.0, 13.0)]
            assert all(np.diff(arrivals) >= 0), "a later departure arrived earlier"


def test_a_closure_stops_entry_but_not_a_car_already_on_the_road() -> None:
    graph = RoadGraph.for_city("madison", metric="time")
    free = np.asarray(graph.free_flow)
    arc = int(np.argmax(free))  # the slowest arc: a closure is sure to start mid-way
    n = len(free)
    empty = (np.empty(0, dtype=np.int64), np.empty(0))
    shut = (np.array([arc]), np.array([math.inf]))
    schedule = TrafficSchedule(
        label="test",
        simulated=True,
        starts=np.array([0.0, 1.0]),
        group=np.zeros(n, dtype=np.int32),
        factor=np.array([[2.0], [1.0]]),
        overrides=(empty, shut),
    )
    travel = TrafficTravelModel(graph=graph, schedule=schedule)
    # On the arc before it closes: 1 s at half speed, the rest at full speed.
    drive = travel.drive(np.array([arc]), 0.0)
    assert not drive.blocked
    assert drive.until == (100 + math.ceil((2 * int(free[arc]) - 100) / 2)) / 100
    assert travel.drive(np.array([arc]), 1.0).blocked  # after: refused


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


@pytest.mark.skipif(not native.available(), reason="needs the native routing core")
def test_perfect_foresight_predicts_every_leg_exactly() -> None:
    """Oracle planning, FIFO driving and the same integer arithmetic: every predicted
    arrival is the actual one, through incidents and across epochs. (No closures: nobody
    foresees those, so they would force reroutes.)"""
    config = _config(planning="oracle", city_seed=3, closures_per_hour=0, incidents_per_hour=30)
    traffic = SimulationEngine.from_config(config).run().stats["metrics"]["traffic"]
    assert traffic["legs"] > 50
    assert traffic["eta_max_abs_error_s"] < 1e-6


@pytest.mark.skipif(not native.available(), reason="needs the native routing core")
@pytest.mark.parametrize("planning", ["profile", "blend"])
def test_forecast_planning_runs_are_deterministic(planning: str) -> None:
    config = _config(planning=planning, city_seed=3, closures_per_hour=20, incidents_per_hour=20)
    first = SimulationEngine.from_config(config).run()
    assert first.to_json() == SimulationEngine.from_config(config).run().to_json()
    assert first.stats["metrics"]["traffic"]["legs"] > 50


def test_forecasts_need_something_to_forecast_from() -> None:
    with pytest.raises(ValueError, match="city_seed"):
        TrafficConfig(planning="profile")
    with pytest.raises(ValueError, match="day"):
        TrafficConfig(source="recorded", recording="x", planning="blend")
    with pytest.raises(ValueError, match="nothing to forecast"):
        TrafficConfig(source="free-flow", planning="blend")
    TrafficConfig(planning="oracle")  # the oracle needs no history


def test_a_recorded_days_profile_never_sees_the_day_or_later(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dispatch_sim import engine
    from dispatch_sim.rng import RandomStreams
    from dispatch_sim.traffic import recorded

    graph = RoadGraph.for_city("madison", metric="time")
    dates = ["2023-04-04", "2023-04-11", "2023-04-18", "2023-04-25"]
    arrays: dict[str, np.ndarray] = {
        "starts": np.zeros(1),
        "group": np.ones(len(graph.free_flow), dtype=np.int32),
        "factor": np.array([[[1.0, 1.0 + d]] for d in range(4)]),
        "seen": np.ones((4, 2), dtype=bool),
        "dates": np.array(dates),
        "start_hour": np.array(15.0),
    }
    recorded.save_recording(tmp_path / "tue.npz", graph, arrays, {"local_start": "15:00"})
    monkeypatch.setattr(recorded, "recordings_dir", lambda: tmp_path)
    config = _config(source="recorded", recording="tue", day="2023-04-18", planning="blend")
    schedule, profile = engine._traffic_schedule(config, graph, RandomStreams(1))
    assert schedule.factor.tolist() == [[1.0, 3.0]]
    assert profile is not None and profile.factor.tolist() == [[1.0, 1.5]]  # days 0 and 1
    first = _config(source="recorded", recording="tue", day="2023-04-04", planning="profile")
    with pytest.raises(ValueError, match="no recorded day before"):
        engine._traffic_schedule(first, graph, RandomStreams(1))


@pytest.mark.skipif(not native.available(), reason="needs the native routing core")
def test_a_blended_forecast_starts_from_now_and_knows_only_closures_in_force() -> None:
    """At each epoch the forecast's first epoch is the traffic in force (within the 1 cs
    of rounding the blend's ratio allows), and its closures are exactly those now."""
    from dispatch_sim.traffic import synthetic_profile

    graph = RoadGraph.for_city("madison", metric="time")
    day = synthetic_schedule(
        graph, seed=9, city_seed=3, closures_per_hour=30, duration_s=3600, start_hour=16.0
    )
    profile = synthetic_profile(
        graph, city_seed=3, day_seeds=[1, 2], duration_s=3600, start_hour=16.0
    )
    travel = TrafficTravelModel(graph=graph, schedule=day, planning="blend", profile=profile)
    free = np.asarray(graph.free_flow)
    for epoch in range(day.epochs):
        travel.apply_epoch(epoch)
        assert travel._router is not None and travel._router.metric is not None
        metric = travel._router.metric
        live = day.traversal(epoch, free).astype(np.int64)
        assert np.abs(metric.times[epoch].astype(np.int64) - live).max() <= 1
        assert np.array_equal(np.flatnonzero(metric.closed), np.sort(day.closed(epoch)))
        # Dispatch costs stay on the live snapshot.
        assert np.array_equal(np.asarray(graph.weights), travel.actual(epoch))
