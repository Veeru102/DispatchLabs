"""Clustered demand: deterministic, valid for the world it is drawn from, and clustered."""

from __future__ import annotations

import random

import pytest

from dispatch_sim.config import AreaBounds, ScenarioConfig
from dispatch_sim.demand import (
    ClusteredWorld,
    DemandProfile,
    apply_demand,
    concentration,
)
from dispatch_sim.engine import SimulationEngine
from dispatch_sim.geo.road import RoadGraph
from dispatch_sim.world import RoadNetworkWorld, UniformBoxWorld

MADISON = AreaBounds(min_lat=43.03, max_lat=43.13, min_lon=-89.51, max_lon=-89.30)

needs_graph = pytest.mark.skipif(
    "madison" not in RoadGraph.available(),
    reason="madison road graph not built (python scripts/build_road_graph.py --city madison)",
)


def _clustered(base: UniformBoxWorld | RoadNetworkWorld, seed: int = 1) -> ClusteredWorld:
    world = apply_demand(base, "clustered", random.Random(seed))
    assert isinstance(world, ClusteredWorld)
    return world


def _config(**overrides: object) -> ScenarioConfig:
    base: dict[str, object] = {
        "seed": 5,
        "duration_minutes": 6.0,
        "area_bounds": MADISON,
        "num_dashers": 60,
        "arrival_rate_per_min": 30.0,
        "strategy": "h3_greedy",
        "demand": "clustered",
    }
    return ScenarioConfig(**{**base, **overrides})  # type: ignore[arg-type]


# -- the layering ------------------------------------------------------------------------


def test_uniform_demand_returns_the_world_untouched() -> None:
    base = UniformBoxWorld(MADISON)
    assert apply_demand(base, "uniform", random.Random(0)) is base


def test_unknown_demand_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown demand"):
        apply_demand(UniformBoxWorld(MADISON), "bimodal", random.Random(0))


def test_dashers_are_never_clustered() -> None:
    """``sample`` — the spawn draw — is the base world's, so supply stays uniform."""
    world = _clustered(UniformBoxWorld(MADISON))
    rng_a, rng_b = random.Random(9), random.Random(9)
    assert [world.sample(rng_a) for _ in range(50)] == [world.base.sample(rng_b) for _ in range(50)]


# -- determinism -------------------------------------------------------------------------


def test_same_seed_same_hotspots() -> None:
    a = _clustered(UniformBoxWorld(MADISON), seed=3)
    b = _clustered(UniformBoxWorld(MADISON), seed=3)
    assert a.to_record() == b.to_record()
    assert a.to_record() != _clustered(UniformBoxWorld(MADISON), seed=4).to_record()


@pytest.mark.parametrize("kind", ["pickup", "dropoff"])
def test_every_sample_consumes_the_same_number_of_draws(kind: str) -> None:
    """The World contract: the generator interleaves location draws with arrival gaps in
    one stream, so a variable draw count would shift every later order in the run."""
    world = _clustered(UniformBoxWorld(MADISON))
    draw = world.sample_pickup if kind == "pickup" else world.sample_dropoff
    counts = set()
    for i in range(300):
        counting = _CountingRandom(i)
        draw(counting)
        counts.add(counting.calls)
    assert counts == {3}


class _CountingRandom(random.Random):
    def __init__(self, seed: int) -> None:
        super().__init__(seed)
        self.calls = 0

    def random(self) -> float:
        self.calls += 1
        return super().random()


def test_hotspots_depend_on_the_seed_alone() -> None:
    """Changing the fleet or the strategy must not move demand."""
    a = SimulationEngine.from_config(_config(num_dashers=10, strategy="naive")).run()
    b = SimulationEngine.from_config(_config(num_dashers=200, strategy="batched")).run()
    assert a.stats["demand"] == b.stats["demand"]
    assert [o["pickup_location"] for o in a.orders] == [o["pickup_location"] for o in b.orders]


def test_a_clustered_run_is_byte_deterministic() -> None:
    a = SimulationEngine.from_config(_config()).run().to_json()
    b = SimulationEngine.from_config(_config()).run().to_json()
    assert a == b
    assert '"demand":' in a


def test_uniform_runs_do_not_carry_a_demand_record() -> None:
    result = SimulationEngine.from_config(_config(demand="uniform")).run()
    assert "demand" not in result.stats


# -- validity ----------------------------------------------------------------------------


def test_box_samples_stay_inside_the_bounds_and_rarely_clamp() -> None:
    world = _clustered(UniformBoxWorld(MADISON))
    rng = random.Random(2)
    points = [world.sample_pickup(rng) for _ in range(4000)]
    assert all(MADISON.contains(p) for p in points)
    on_edge = sum(
        p.lat in (MADISON.min_lat, MADISON.max_lat) or p.lon in (MADISON.min_lon, MADISON.max_lon)
        for p in points
    )
    assert on_edge / len(points) < 0.01


@needs_graph
def test_road_samples_are_all_junctions() -> None:
    """Valid by construction: the sampler picks a junction, so nothing is ever snapped."""
    graph = RoadGraph.for_city("madison")
    world = _clustered(RoadNetworkWorld(MADISON, graph=graph))
    rng = random.Random(2)
    for _ in range(500):
        for p in (world.sample_pickup(rng), world.sample_dropoff(rng)):
            node = graph.node_for(p)
            assert graph.location_of(node) == p
    for h in world.pickup_hotspots + world.dropoff_clusters:
        assert graph.location_of(graph.node_for(h.centre)) == h.centre


@needs_graph
def test_road_samples_consume_one_draw() -> None:
    graph = RoadGraph.for_city("madison")
    world = _clustered(RoadNetworkWorld(MADISON, graph=graph))
    counting = _CountingRandom(0)
    world.sample_pickup(counting)
    world.sample_dropoff(counting)
    assert counting.calls == 2


# -- it is actually clustered ------------------------------------------------------------


@pytest.mark.parametrize(
    "make_base",
    [
        lambda: UniformBoxWorld(MADISON),
        pytest.param(
            lambda: RoadNetworkWorld(MADISON, graph=RoadGraph.for_city("madison")),
            marks=needs_graph,
        ),
    ],
    ids=["box", "road"],
)
def test_clustered_pickups_sit_far_closer_to_hotspots_than_uniform_ones(make_base) -> None:  # type: ignore[no-untyped-def]
    base = make_base()
    world = _clustered(base)
    rng = random.Random(7)
    clustered = [world.sample_pickup(rng) for _ in range(1500)]
    uniform = [base.sample(rng) for _ in range(1500)]
    near = concentration(clustered, world.pickup_hotspots)
    far = concentration(uniform, world.pickup_hotspots)
    assert near < far / 2, (near, far)


def test_pickups_are_tighter_than_dropoffs_by_default() -> None:
    profile = DemandProfile()
    assert profile.pickup_sigma_m < profile.dropoff_sigma_m
    assert profile.pickup_hotspots < profile.dropoff_clusters


def test_profile_rejects_nonsense() -> None:
    with pytest.raises(ValueError):
        DemandProfile(pickup_hotspots=0)
    with pytest.raises(ValueError):
        DemandProfile(background_fraction=1.5)
    with pytest.raises(ValueError):
        DemandProfile(pickup_sigma_m=float("inf"))


def test_scenario_id_names_clustered_demand_only_when_used() -> None:
    assert _config().scenario_id().endswith("-clustered")
    assert not _config(demand="uniform").scenario_id().endswith("-clustered")
