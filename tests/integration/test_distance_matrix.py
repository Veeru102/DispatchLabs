"""Batched distances are an optimisation, never a change in what the simulation decides.

``distance_matrix`` must agree with ``distance`` on every cell, under every router, and a
whole run that asks for its distances in tables must serialize byte for byte the same as one
that asks one pair at a time.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest

from dispatch_sim.batching.pairing import evaluate_pair, pair_orders
from dispatch_sim.config import AreaBounds, ScenarioConfig
from dispatch_sim.engine import SimulationEngine
from dispatch_sim.geo.road import RoadGraph, native
from dispatch_sim.models import Location, Order
from dispatch_sim.travel import DistanceTable, HaversineTravelModel, RoadNetworkTravelModel
from dispatch_sim.travel.base import TravelModel

GRAPH = Path("data/madison.roadgraph.npz")
MADISON = AreaBounds(min_lat=43.03, max_lat=43.13, min_lon=-89.51, max_lon=-89.30)
ROUTERS = ("scipy", "ch", "ch-fields", "ch-adaptive") if native.available() else ("scipy",)


def _points(graph: RoadGraph, count: int, seed: int) -> list[Location]:
    rng = np.random.default_rng(seed)
    nodes = rng.integers(0, len(graph), count)
    return [graph.location_of(int(v)) for v in nodes]


@pytest.mark.parametrize("router", ROUTERS)
def test_every_cell_matches_a_single_query(router: str) -> None:
    graph = RoadGraph(GRAPH, router=router)
    origins = _points(graph, 9, seed=1)
    destinations = _points(graph, 7, seed=2)
    origins += [destinations[0], origins[0]]  # a zero-length cell and a repeated row
    # Warm a field for one destination so ch-adaptive answers that column from the cache
    # and the others from the table: both halves of the mixed path are exercised.
    for o in origins[:40]:
        graph.distance(o, destinations[3])
    matrix = graph.distance_matrix(origins, destinations)
    assert matrix.shape == (len(origins), len(destinations))
    for i, o in enumerate(origins):
        for j, d in enumerate(destinations):
            assert matrix[i, j] == graph.distance(o, d), (router, i, j)


@pytest.mark.parametrize("router", ROUTERS)
def test_empty_sides_give_empty_matrices(router: str) -> None:
    graph = RoadGraph(GRAPH, router=router)
    points = _points(graph, 3, seed=3)
    assert graph.distance_matrix([], points).shape == (0, 3)
    assert graph.distance_matrix(points, []).shape == (3, 0)


def test_the_default_matrix_and_column_are_the_single_queries() -> None:
    model = HaversineTravelModel()
    a, b, c = Location(43.07, -89.40), Location(43.08, -89.38), Location(43.05, -89.45)
    assert model.distance_matrix([a, b], [c, a]) == [
        [model.distance(a, c), 0.0],
        [model.distance(b, c), model.distance(b, a)],
    ]
    assert model.distances_to(c, [a, b]) == [model.distance(a, c), model.distance(b, c)]
    assert model.distances_to(c, []) == []


def test_a_distance_table_answers_inside_its_points_and_falls_through_outside() -> None:
    graph = RoadGraph(GRAPH, router="scipy")
    model = RoadNetworkTravelModel(graph=graph)
    inside = _points(graph, 5, seed=4)
    table = DistanceTable(model, [*inside, inside[0]])  # duplicates are harmless
    outside = _points(graph, 1, seed=5)[0]
    for a in inside:
        for b in [*inside, outside]:
            assert table.distance(a, b) == model.distance(a, b)
    assert table.lower_bound(inside[0], outside) == model.lower_bound(inside[0], outside)
    assert table.name == model.name and table.has_routes


def test_pairing_with_a_table_matches_pairing_without() -> None:
    graph = RoadGraph(GRAPH, router="scipy")
    model = RoadNetworkTravelModel(graph=graph)
    points = _points(graph, 24, seed=6)
    orders = [
        Order(
            id=f"o{i:02d}",
            pickup_location=points[2 * i],
            dropoff_location=points[2 * i + 1],
            created_at=0.0,
        )
        for i in range(12)
    ]
    pairs, singles = pair_orders(orders, max_detour_m=4000.0, travel=model)
    # The same decision, evaluated one pair at a time against the raw model.
    for first, second, stops in pairs:
        direct = evaluate_pair(first, second, 4000.0, model)
        assert direct.accepted and direct.stops == stops
    assert {o.id for o in singles}.isdisjoint({o.id for p in pairs for o in p[:2]})


class _OneAtATime(RoadNetworkTravelModel):
    """The road model with batching switched off: every matrix is single queries."""

    def distance_matrix(
        self, origins: Sequence[Location], destinations: Sequence[Location]
    ) -> list[list[float]]:
        return TravelModel.distance_matrix(self, origins, destinations)

    def distances_to(self, destination: Location, origins: Sequence[Location]) -> list[float]:
        return TravelModel.distances_to(self, destination, origins)


def _digest(config: ScenarioConfig, travel: TravelModel, graph: RoadGraph) -> str:
    result = SimulationEngine.from_config(config, road_graph=graph, travel=travel).run()
    payload = {"run": result.to_dict(), "legs": result.route_legs}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


@pytest.mark.parametrize(
    ("strategy", "dashers", "seed"),
    [("h3_greedy", 150, 1), ("hungarian_batch", 300, 2), ("batched", 200, 3)],
)
@pytest.mark.parametrize("router", ROUTERS)
def test_a_run_with_tables_is_the_run_without(
    strategy: str, dashers: int, seed: int, router: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The H3 index is where ring candidates are ranked in tables; the road index asks for
    # no candidate distances at all.
    monkeypatch.setenv("DISPATCH_GEO_INDEX", "h3")
    config = ScenarioConfig(
        seed=seed,
        duration_minutes=8.0,
        area_bounds=MADISON,
        num_dashers=dashers,
        arrival_rate_per_min=15.0,
        strategy=strategy,  # type: ignore[arg-type]
        batch_window_seconds=5.0,
        travel_model="road",
        world="road",
        city="madison",
    )
    graph = RoadGraph(GRAPH, router=router)
    batched = _digest(config, RoadNetworkTravelModel(graph=graph), graph)
    if router in ("ch", "ch-adaptive"):
        assert graph.table_cells > 0  # the tables really were used
    graph.clear_cache()
    graph.reset_stats()
    single = _digest(config, _OneAtATime(graph=graph), graph)
    assert graph.table_cells == 0
    assert batched == single
