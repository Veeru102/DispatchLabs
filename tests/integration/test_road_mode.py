"""Road mode end to end: the travel model, the world, and a run through the engine."""

from __future__ import annotations

import hashlib
import math
import random

import pytest

from dispatch_sim.config import AreaBounds, ScenarioConfig
from dispatch_sim.engine import SimulationEngine
from dispatch_sim.geo.distance import haversine
from dispatch_sim.geo.road import RoadGraph
from dispatch_sim.travel import RoadNetworkTravelModel, build_travel_model
from dispatch_sim.world import RoadNetworkWorld, build_world

pytestmark = pytest.mark.skipif(
    "madison" not in RoadGraph.available(),
    reason="madison road graph not built (python scripts/build_road_graph.py --city madison)",
)

MADISON = AreaBounds(min_lat=43.03, max_lat=43.13, min_lon=-89.51, max_lon=-89.30)


@pytest.fixture(scope="module")
def graph() -> RoadGraph:
    return RoadGraph.for_city("madison")


def _config(**overrides: object) -> ScenarioConfig:
    base: dict[str, object] = {
        "seed": 42,
        "duration_minutes": 8.0,
        "area_bounds": MADISON,
        "num_dashers": 80,
        "arrival_rate_per_min": 12.0,
        "strategy": "h3_greedy",
        "travel_model": "road",
        "world": "road",
        "city": "madison",
    }
    return ScenarioConfig(**{**base, **overrides})  # type: ignore[arg-type]


# -- the travel model ---------------------------------------------------------------------


def test_lower_bound_stays_straight_line(graph: RoadGraph) -> None:
    """The whole exactness argument for road mode lives in this one method.

    ``H3GeoIndex`` proves it can stop expanding by comparing against a bound on the
    *straight-line* distance to anything unexplored. Road distance is never shorter than the
    great-circle line, so leaving ``lower_bound`` as haversine keeps that proof valid while
    ``distance`` becomes a shortest-path search. Override it with the road distance and the
    bound stops being admissible.
    """
    model = RoadNetworkTravelModel(graph=graph)
    rng = random.Random(4)
    for _ in range(200):
        a = graph.location_of(rng.randrange(len(graph)))
        b = graph.location_of(rng.randrange(len(graph)))
        assert model.lower_bound(a, b) == haversine(a, b)
        assert model.lower_bound(a, b) <= model.distance(a, b)


def test_road_travel_is_slower_than_straight_line_travel(graph: RoadGraph) -> None:
    model = RoadNetworkTravelModel(graph=graph, speed_ms=10.0)
    a, b = graph.location_of(100), graph.location_of(len(graph) - 100)
    assert model.duration(a, b) == pytest.approx(model.distance(a, b) / 10.0)
    assert model.duration(a, b) > haversine(a, b) / 10.0


def test_path_is_a_polyline_not_two_endpoints(graph: RoadGraph) -> None:
    """Replay draws whatever this returns, so it has to be the road, not the crow's line."""
    model = RoadNetworkTravelModel(graph=graph)
    a, b = graph.location_of(100), graph.location_of(len(graph) - 100)
    path = list(model.path(a, b))
    assert len(path) > 2
    assert path[0] == a and path[-1] == b


def test_snap_returns_a_graph_position(graph: RoadGraph) -> None:
    model = RoadNetworkTravelModel(graph=graph)
    off_graph = MADISON.min_lat + 0.001, MADISON.min_lon + 0.001
    from dispatch_sim.models import Location

    snapped = model.snap(Location(*off_graph))
    assert graph.node_for(snapped) == graph.nearest_node(snapped)


def test_registry_builds_the_road_model(graph: RoadGraph) -> None:
    model = build_travel_model("road", speed_ms=9.0, graph=graph)
    assert isinstance(model, RoadNetworkTravelModel)
    assert model.speed_ms == 9.0


# -- the world ----------------------------------------------------------------------------


def test_every_sampled_position_is_on_the_graph(graph: RoadGraph) -> None:
    """The reason this world exists. Uniform points in Madison's box snap with a p95 offset
    of 1,513 m because the box contains two lakes; sampling the network makes it zero."""
    world = RoadNetworkWorld(MADISON, graph=graph)
    rng = random.Random(1)
    for _ in range(500):
        point = world.sample(rng)
        assert graph.location_of(graph.node_for(point)) == point


def test_sampling_is_reproducible(graph: RoadGraph) -> None:
    world = RoadNetworkWorld(MADISON, graph=graph)
    first = [world.sample(random.Random(7)) for _ in range(3)]
    second = [world.sample(random.Random(7)) for _ in range(3)]
    assert first == second


def test_sampling_consumes_exactly_one_draw(graph: RoadGraph) -> None:
    """The order generator interleaves position draws with arrival gaps in one stream, so a
    world that sometimes drew twice would shift every later order in the run."""
    world = RoadNetworkWorld(MADISON, graph=graph)
    rng = random.Random(3)
    world.sample(rng)
    after_one = rng.random()

    rng = random.Random(3)
    rng.random()
    assert rng.random() == after_one


def test_length_weighting_spreads_beyond_the_densest_junctions(graph: RoadGraph) -> None:
    world = RoadNetworkWorld(MADISON, graph=graph)
    rng = random.Random(2)
    picks = {graph.node_for(world.sample(rng)) for _ in range(2000)}
    assert len(picks) > 1000, "sampling should not collapse onto a handful of junctions"


def test_registry_builds_the_road_world(graph: RoadGraph) -> None:
    world = build_world("road", bounds=MADISON, graph=graph)
    assert isinstance(world, RoadNetworkWorld)


# -- through the engine -------------------------------------------------------------------


def test_a_road_run_is_byte_deterministic() -> None:
    first = SimulationEngine.from_config(_config()).run().to_json()
    second = SimulationEngine.from_config(_config()).run().to_json()
    assert hashlib.sha256(first.encode()).hexdigest() == hashlib.sha256(second.encode()).hexdigest()


def test_the_engine_shares_one_graph_between_model_and_world() -> None:
    """Two copies would double load time and memory, and a world sampling from one graph
    while the model routed on another would place entities the router has never seen."""
    engine = SimulationEngine.from_config(_config())
    assert engine.generator is not None
    assert isinstance(engine.travel, RoadNetworkTravelModel)
    assert engine.generator.world.graph is engine.travel.graph  # type: ignore[union-attr]


def test_road_and_straight_line_runs_share_their_geography() -> None:
    """The paired comparison the World/TravelModel split was built to make possible.

    Both arms place dashers and orders identically; only the cost of moving between them
    differs. Without that, every road-vs-straight-line number would also be a
    different-set-of-orders number.
    """
    road = SimulationEngine.from_config(_config()).run()
    straight = SimulationEngine.from_config(_config(travel_model="haversine")).run()

    assert [o["id"] for o in road.orders] == [o["id"] for o in straight.orders]
    assert [o["pickup_location"] for o in road.orders] == [
        o["pickup_location"] for o in straight.orders
    ]
    # Same geography, longer journeys: road travel cannot be cheaper per trip.
    road_m = road.stats["metrics"]
    straight_m = straight.stats["metrics"]
    assert road_m["total_deadhead"] / road_m["total_trips"] > (
        straight_m["total_deadhead"] / straight_m["total_trips"]
    )


def test_clustered_road_and_straight_line_runs_share_their_geography() -> None:
    """The same pairing must survive the demand layer: hotspots come from the seed and the
    world, not from the travel model, so both arms still place every order identically."""
    road = SimulationEngine.from_config(_config(demand="clustered")).run()
    straight = SimulationEngine.from_config(
        _config(demand="clustered", travel_model="haversine")
    ).run()
    assert [o["pickup_location"] for o in road.orders] == [
        o["pickup_location"] for o in straight.orders
    ]
    assert [o["dropoff_location"] for o in road.orders] == [
        o["dropoff_location"] for o in straight.orders
    ]
    assert road.stats["demand"] == straight.stats["demand"]


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_the_two_greedy_strategies_stay_byte_identical_on_a_directed_graph(seed: int) -> None:
    """The index is a lookup optimisation under road costs too, not a different policy.

    Straight-line travel is symmetric, so the straight-line version of this test cannot
    catch an index that measures pickup -> dasher instead of dasher -> pickup. Madison's
    one-way streets can: before the fix, a third of orders went to a different dasher.
    """
    config = _config(seed=seed, num_dashers=150, arrival_rate_per_min=15.0)
    naive = SimulationEngine.from_config(config.model_copy(update={"strategy": "naive"})).run()
    indexed = SimulationEngine.from_config(config).run()
    assert naive.orders == indexed.orders
    assert naive.dashers == indexed.dashers
    assert naive.events == indexed.events


def test_k_nearest_ranks_by_the_distance_the_engine_charges(graph: RoadGraph) -> None:
    """The batch solvers cost a pair with whatever ``k_nearest`` reports, so it must be the
    deadhead the engine will actually charge: road distance from the dasher to the pickup."""
    from dispatch_sim.geo.h3_index import H3GeoIndex
    from dispatch_sim.models import Dasher

    model = RoadNetworkTravelModel(graph=graph)
    rng = random.Random(17)
    for _ in range(15):
        dashers = [
            Dasher(id=f"d{i}", current_location=graph.location_of(rng.randrange(len(graph))))
            for i in range(rng.randint(5, 120))
        ]
        index = H3GeoIndex.for_scenario(MADISON, len(dashers), travel=model)
        for dasher in dashers:
            index.index_dasher(dasher)
        query = graph.location_of(rng.randrange(len(graph)))
        scan = sorted(model.distance(d.current_location, query) for d in dashers)
        got = [distance for _, distance in index.k_nearest(query, 12)]
        assert got == scan[:12]


def test_every_trip_the_engine_schedules_is_routable() -> None:
    """An unroutable leg would surface as an infinite travel time and an event scheduled at
    the end of the universe, so the graph's strong connectivity has to hold in practice."""
    result = SimulationEngine.from_config(_config()).run()
    for event in result.events:
        assert math.isfinite(event["time"])
    assert result.stats["metrics"]["total_trips"] > 0


def test_road_mode_requires_a_city() -> None:
    with pytest.raises(ValueError, match="requires `city`"):
        ScenarioConfig(
            seed=1,
            duration_minutes=5.0,
            area_bounds=MADISON,
            num_dashers=5,
            arrival_rate_per_min=5.0,
            travel_model="road",
        )
