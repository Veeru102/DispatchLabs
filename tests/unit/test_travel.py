"""The travel-model contract, and that the engine actually goes through it."""

from __future__ import annotations

import math
import random

import pytest

from dispatch_sim.config import AreaBounds, ScenarioConfig
from dispatch_sim.engine import DEFAULT_DASHER_SPEED_MS, SimulationEngine
from dispatch_sim.geo.distance import haversine
from dispatch_sim.models import Location
from dispatch_sim.travel import (
    HaversineTravelModel,
    TravelModel,
    available_travel_models,
    build_travel_model,
)

BOUNDS = AreaBounds(min_lat=37.70, max_lat=37.82, min_lon=-122.52, max_lon=-122.36)


def _points(count: int, seed: int = 11) -> list[Location]:
    rng = random.Random(seed)
    return [
        Location(
            rng.uniform(BOUNDS.min_lat, BOUNDS.max_lat),
            rng.uniform(*sorted((BOUNDS.min_lon, BOUNDS.max_lon))),
        )
        for _ in range(count)
    ]


# -- the contract every model owes its callers -------------------------------------------


def test_haversine_model_agrees_with_the_free_function() -> None:
    """The model is a seam, not a reimplementation."""
    model = HaversineTravelModel()
    for a, b in zip(_points(40), _points(40, seed=12), strict=True):
        assert model.distance(a, b) == haversine(a, b)


def test_distance_is_non_negative_and_zero_on_identical_points() -> None:
    model = HaversineTravelModel()
    for point in _points(20):
        assert model.distance(point, point) == 0.0
    for a, b in zip(_points(20), _points(20, seed=13), strict=True):
        assert model.distance(a, b) >= 0.0


def test_lower_bound_never_exceeds_distance() -> None:
    """The property H3's stopping rule is a proof *given*.

    If ``lower_bound`` can come back larger than the real distance, the ring search stops
    while a nearer dasher is still unexplored and returns a second-best result — silently,
    since nothing downstream can tell.
    """
    model = HaversineTravelModel()
    for a, b in zip(_points(200), _points(200, seed=14), strict=True):
        assert model.lower_bound(a, b) <= model.distance(a, b)


def test_duration_is_distance_over_speed_and_monotonic() -> None:
    model = HaversineTravelModel(speed_ms=8.0)
    a, b = Location(37.75, -122.45), Location(37.79, -122.40)
    assert model.duration(a, b) == pytest.approx(model.distance(a, b) / 8.0)
    assert model.duration_for_distance(0.0) == 0.0
    assert model.duration_for_distance(100.0) < model.duration_for_distance(200.0)


def test_duration_for_distance_avoids_recomputing_the_distance() -> None:
    """The engine holds the leg length already; asking for it twice would be a second
    shortest-path search under a road model."""
    calls = 0

    class Counting(HaversineTravelModel):
        def distance(self, a: Location, b: Location) -> float:
            nonlocal calls
            calls += 1
            return super().distance(a, b)

    model = Counting()
    a, b = Location(37.75, -122.45), Location(37.79, -122.40)
    metres = model.distance(a, b)
    calls = 0
    model.duration_for_distance(metres)
    assert calls == 0


def test_path_endpoints_and_snap_are_identity_for_straight_line_travel() -> None:
    model = HaversineTravelModel()
    a, b = Location(37.75, -122.45), Location(37.79, -122.40)
    assert list(model.path(a, b)) == [a, b]
    assert model.snap(a) == a


def test_trip_and_route_distance_compose_out_of_legs() -> None:
    model = HaversineTravelModel()
    origin, pickup, dropoff = (
        Location(37.71, -122.50),
        Location(37.75, -122.45),
        Location(37.80, -122.40),
    )
    assert model.trip_distance(origin, pickup, dropoff) == pytest.approx(
        model.distance(origin, pickup) + model.distance(pickup, dropoff)
    )
    assert model.route_distance(origin, [pickup, dropoff]) == pytest.approx(
        model.trip_distance(origin, pickup, dropoff)
    )
    assert model.route_distance(origin, []) == 0.0


def test_speed_must_be_positive() -> None:
    for bad in (0.0, -1.0):
        with pytest.raises(ValueError, match="speed_ms must be positive"):
            HaversineTravelModel(speed_ms=bad)


# -- the registry ------------------------------------------------------------------------


def test_registry_builds_by_name_and_rejects_unknown() -> None:
    assert "haversine" in available_travel_models()
    model = build_travel_model("haversine", speed_ms=12.0)
    assert isinstance(model, HaversineTravelModel)
    assert model.speed_ms == 12.0
    with pytest.raises(ValueError, match="unknown travel model"):
        build_travel_model("teleport", speed_ms=10.0)


def test_each_build_returns_a_fresh_instance() -> None:
    """Same reasoning as build_strategy: nothing cached in one run may leak into the next."""
    first = build_travel_model("haversine", speed_ms=10.0)
    second = build_travel_model("haversine", speed_ms=10.0)
    assert first is not second


# -- the engine actually uses it ---------------------------------------------------------


class _DoubleDistance(TravelModel):
    """Straight-line distance, doubled. Not a plausible world — a detectable one."""

    name = "double"

    def distance(self, a: Location, b: Location) -> float:
        return 2.0 * haversine(a, b)

    def lower_bound(self, a: Location, b: Location) -> float:
        return haversine(a, b)


def test_engine_charges_travel_through_the_model() -> None:
    """Doubling the model's distance doubles the trip the engine actually charges for.

    Kept to a single order on purpose. Over a whole run the two arms legitimately diverge:
    doubling distance doubles travel *time*, so dashers free up later, so later orders match
    to different dashers. That divergence is correct behaviour and makes any run-level
    equality assertion false — which is exactly the mistake the first version of this test
    made.
    """
    config = ScenarioConfig(
        seed=42,
        duration_minutes=3.0,
        area_bounds=BOUNDS,
        num_dashers=40,
        arrival_rate_per_min=0.4,  # ~1 order in the window
        strategy="naive",
    )
    baseline = SimulationEngine.from_config(config).run()
    doubled = SimulationEngine.from_config(
        config, travel=_DoubleDistance(speed_ms=DEFAULT_DASHER_SPEED_MS)
    ).run()
    assert baseline.stats["metrics"]["total_trips"] == 1

    # Scaling every distance by a constant preserves the argmin, so the same dasher is
    # chosen and the comparison is like for like.
    assert baseline.orders[0]["dasher_id"] == doubled.orders[0]["dasher_id"]
    assert doubled.stats["metrics"]["total_deadhead"] == pytest.approx(
        2.0 * baseline.stats["metrics"]["total_deadhead"]
    )
    assert doubled.stats["metrics"]["total_fleet_distance"] == pytest.approx(
        2.0 * baseline.stats["metrics"]["total_fleet_distance"]
    )


def test_a_slower_world_completes_fewer_deliveries() -> None:
    config = ScenarioConfig(
        seed=42,
        duration_minutes=8.0,
        area_bounds=BOUNDS,
        num_dashers=80,
        arrival_rate_per_min=20.0,
        strategy="naive",
    )
    baseline = SimulationEngine.from_config(config).run()
    doubled = SimulationEngine.from_config(
        config, travel=_DoubleDistance(speed_ms=DEFAULT_DASHER_SPEED_MS)
    ).run()
    # Twice the distance at the same speed is twice the travel time, so fewer trips finish.
    assert doubled.stats["delivery_count"] < baseline.stats["delivery_count"]


def test_engine_rejects_a_speed_that_contradicts_its_model() -> None:
    config = ScenarioConfig(
        seed=1,
        duration_minutes=2.0,
        area_bounds=BOUNDS,
        num_dashers=5,
        arrival_rate_per_min=5.0,
        strategy="naive",
    )
    with pytest.raises(ValueError, match="contradicts travel model speed"):
        SimulationEngine.from_config(
            config, travel=HaversineTravelModel(speed_ms=5.0), dasher_speed_ms=10.0
        )


def test_strategy_and_engine_share_one_model_instance() -> None:
    """Selection and the travel charged for it must come from the same world."""
    config = ScenarioConfig(
        seed=3,
        duration_minutes=2.0,
        area_bounds=BOUNDS,
        num_dashers=20,
        arrival_rate_per_min=10.0,
        strategy="h3_greedy",
    )
    engine = SimulationEngine.from_config(config)
    assert engine.strategy is not None
    assert engine.strategy.travel is engine.travel
    assert engine.geo is not None
    assert engine.geo.travel is engine.travel  # type: ignore[union-attr]


def test_a_model_may_be_asymmetric() -> None:
    """One-way streets are real; nothing in the contract forbids them."""

    class OneWay(HaversineTravelModel):
        def distance(self, a: Location, b: Location) -> float:
            base = super().distance(a, b)
            return base if a.lon <= b.lon else base * 1.5

    model = OneWay()
    a, b = Location(37.75, -122.50), Location(37.75, -122.40)
    assert model.distance(a, b) != model.distance(b, a)
    assert math.isfinite(model.distance(a, b))
