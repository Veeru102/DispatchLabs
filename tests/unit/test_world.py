"""Worlds decide where things may be; travel models decide how far apart they are."""

from __future__ import annotations

import random

import pytest

from dispatch_sim.config import AreaBounds, ScenarioConfig
from dispatch_sim.dashers import spawn_dashers
from dispatch_sim.engine import SimulationEngine
from dispatch_sim.generator import OrderGenerator
from dispatch_sim.models import Location
from dispatch_sim.world import (
    DEFAULT_WORLD,
    UniformBoxWorld,
    World,
    available_worlds,
    build_world,
)

BOUNDS = AreaBounds(min_lat=37.70, max_lat=37.82, min_lon=-122.52, max_lon=-122.36)


def test_uniform_box_stays_inside_its_bounds() -> None:
    world = UniformBoxWorld(BOUNDS)
    rng = random.Random(5)
    for _ in range(500):
        point = world.sample(rng)
        assert BOUNDS.min_lat <= point.lat <= BOUNDS.max_lat
        assert BOUNDS.min_lon <= point.lon <= BOUNDS.max_lon


def test_sampling_is_a_pure_function_of_the_stream() -> None:
    world = UniformBoxWorld(BOUNDS)
    first = [world.sample(random.Random(9)) for _ in range(1)]
    second = [world.sample(random.Random(9)) for _ in range(1)]
    assert first == second


def test_uniform_box_reproduces_the_original_inline_draw() -> None:
    """The refactor moved this code; it must not have changed it.

    The old implementation drew ``rng.uniform(min_lat, max_lat)`` then
    ``rng.uniform(min_lon, max_lon)``, in that order, from the same stream. Any other order —
    or any extra draw — would renumber every order in every existing run.
    """
    world = UniformBoxWorld(BOUNDS)
    from_world = world.sample(random.Random(1234))

    rng = random.Random(1234)
    inline = Location(
        lat=rng.uniform(BOUNDS.min_lat, BOUNDS.max_lat),
        lon=rng.uniform(BOUNDS.min_lon, BOUNDS.max_lon),
    )
    assert from_world == inline


def test_pickup_and_dropoff_default_to_the_same_distribution() -> None:
    """They diverge only once a world models demand asymmetry; until then, one rule."""
    world = UniformBoxWorld(BOUNDS)
    assert world.sample_pickup(random.Random(3)) == world.sample(random.Random(3))
    assert world.sample_dropoff(random.Random(3)) == world.sample(random.Random(3))


def test_registry_builds_by_name_and_rejects_unknown() -> None:
    assert DEFAULT_WORLD in available_worlds()
    assert isinstance(build_world(DEFAULT_WORLD, bounds=BOUNDS), UniformBoxWorld)
    with pytest.raises(ValueError, match="unknown world"):
        build_world("mars", bounds=BOUNDS)


# -- the rest of the system goes through it ----------------------------------------------


class _FixedWorld(World):
    """Always the same point. Detectable, which is the only requirement."""

    name = "fixed"

    def __init__(self, point: Location) -> None:
        self.point = point

    def sample(self, rng: random.Random) -> Location:
        # Still consumes one draw, so the interleaved order stream keeps its shape.
        rng.random()
        return self.point


def test_spawn_dashers_places_through_the_world() -> None:
    point = Location(37.75, -122.45)
    dashers = spawn_dashers(10, BOUNDS, random.Random(1), _FixedWorld(point))
    assert [d.current_location for d in dashers] == [point] * 10


def test_generator_places_orders_through_the_world() -> None:
    point = Location(37.76, -122.44)
    generator = OrderGenerator(
        rate_per_sec=1.0,
        bounds=BOUNDS,
        rng=random.Random(2),
        horizon=30.0,
        world=_FixedWorld(point),
    )
    orders = generator.generate_all()
    assert orders
    for order in orders:
        assert order.pickup_location == point
        assert order.dropoff_location == point


def test_engine_gives_dashers_and_orders_the_same_world() -> None:
    """A scenario has one geography. Placing the fleet by different rules from the demand
    would put one of them somewhere the other cannot reach."""
    config = ScenarioConfig(
        seed=4,
        duration_minutes=2.0,
        area_bounds=BOUNDS,
        num_dashers=5,
        arrival_rate_per_min=30.0,
        strategy="naive",
    )
    point = Location(37.77, -122.43)
    engine = SimulationEngine.from_config(config, world=_FixedWorld(point))
    assert [d.current_location for d in engine.pool] == [point] * 5
    assert engine.generator is not None
    order = engine.generator.next_order()
    assert order is not None and order.pickup_location == point


def test_config_world_default_is_the_uniform_box() -> None:
    config = ScenarioConfig(
        seed=1,
        duration_minutes=1.0,
        area_bounds=BOUNDS,
        num_dashers=1,
        arrival_rate_per_min=1.0,
    )
    assert config.world == "uniform_box"
