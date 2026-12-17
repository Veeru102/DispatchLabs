"""Local delivery demand: each dropoff a short drive from its own pickup."""

from __future__ import annotations

import math
import random

import pytest

from dispatch_sim.config import AreaBounds, ScenarioConfig
from dispatch_sim.demand import LOCAL_DELIVERY_SIGMA_M, LocalDeliveryWorld, apply_demand
from dispatch_sim.engine import SimulationEngine
from dispatch_sim.geo.distance import haversine
from dispatch_sim.geo.road import RoadGraph
from dispatch_sim.world import RoadNetworkWorld, UniformBoxWorld

MADISON = AreaBounds(min_lat=43.03, max_lat=43.13, min_lon=-89.51, max_lon=-89.30)
#: Large enough that the Gaussian tail almost never reaches the edge and gets clamped.
WIDE = AreaBounds(min_lat=40.0, max_lat=46.0, min_lon=-92.0, max_lon=-86.0)

needs_graph = pytest.mark.skipif(
    "madison" not in RoadGraph.available(), reason="madison road graph not built"
)


class _Counting(random.Random):
    def __init__(self, seed: int) -> None:
        super().__init__(seed)
        self.calls = 0

    def random(self) -> float:
        self.calls += 1
        return super().random()


def test_delivery_distance_has_the_documented_spread() -> None:
    """Straight-line delivery distance is Rayleigh: mean sigma * sqrt(pi / 2)."""
    world = apply_demand(UniformBoxWorld(WIDE), "local", random.Random(0))
    rng = random.Random(1)
    distances = []
    for _ in range(4000):
        pickup = world.sample_pickup(rng)
        distances.append(haversine(pickup, world.sample_dropoff_for(rng, pickup)))
    expected = LOCAL_DELIVERY_SIGMA_M * math.sqrt(math.pi / 2)
    assert sum(distances) / len(distances) == pytest.approx(expected, rel=0.03)


def test_dropoffs_need_their_pickup() -> None:
    world = LocalDeliveryWorld(UniformBoxWorld(MADISON))
    with pytest.raises(TypeError, match="sample_dropoff_for"):
        world.sample_dropoff(random.Random(0))


def test_other_worlds_ignore_the_pickup() -> None:
    """The new hook must not move a single draw for the existing demand profiles."""
    world = UniformBoxWorld(MADISON)
    here = world.sample(random.Random(9))
    assert world.sample_dropoff_for(random.Random(3), here) == world.sample_dropoff(
        random.Random(3)
    )


@needs_graph
def test_road_dropoffs_are_junctions_and_draws_are_fixed() -> None:
    graph = RoadGraph.for_city("madison")
    world = apply_demand(RoadNetworkWorld(MADISON, graph=graph), "local", random.Random(0))
    rng = _Counting(4)
    for i in range(300):
        pickup = world.sample_pickup(rng)
        dropoff = world.sample_dropoff_for(rng, pickup)
        assert graph.location_of(graph.node_for(dropoff)) == dropoff
        assert rng.calls == 3 * (i + 1)  # one for the pickup junction, two for the offset


@needs_graph
def test_a_local_road_run_is_byte_deterministic_and_records_its_demand() -> None:
    config = ScenarioConfig(
        seed=3,
        duration_minutes=5.0,
        area_bounds=MADISON,
        num_dashers=60,
        arrival_rate_per_min=12.0,
        strategy="h3_greedy",
        travel_model="road",
        world="road",
        city="madison",
        demand="local",
    )
    first = SimulationEngine.from_config(config).run()
    second = SimulationEngine.from_config(config).run()
    assert first.to_json() == second.to_json()
    assert first.stats["demand"] == {"delivery_sigma_m": LOCAL_DELIVERY_SIGMA_M}
