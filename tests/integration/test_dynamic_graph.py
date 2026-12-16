"""A graph whose weights change: every router and every road index follows exactly."""

from __future__ import annotations

import gc

import numpy as np
import pytest

from dispatch_sim.geo.road import RoadGraph, native
from dispatch_sim.geo.road.graph import CLOSED
from dispatch_sim.geo.road.nearest import RoadNearestIndex
from dispatch_sim.models import Dasher, Location
from dispatch_sim.traffic.schedule import strongly_connected_without

pytestmark = [
    pytest.mark.skipif("madison" not in RoadGraph.available(), reason="no graph"),
    pytest.mark.skipif(not native.available(), reason="needs the native core"),
]

ROUTERS = ("scipy", "ch", "ch-fields", "ch-adaptive")


def _metric(graph: RoadGraph, rng: np.random.Generator) -> np.ndarray:
    weights = np.array(graph.free_flow, copy=True)
    arcs = rng.choice(len(weights), 300, replace=False)
    weights[arcs] = weights[arcs] * rng.integers(1, 4, len(arcs))
    # Closures only where nobody is cut off, as every traffic schedule guarantees.
    closed: list[int] = []
    for arc in arcs[:20].tolist():
        if strongly_connected_without(graph, np.asarray([*closed, arc])):
            closed.append(arc)
    weights[closed] = CLOSED
    return weights


def test_every_router_follows_changes_of_metric() -> None:
    graphs = {r: RoadGraph.for_city("madison", router=r, metric="time") for r in ROUTERS}
    rng = np.random.default_rng(0)
    n = len(graphs["scipy"])
    points = [graphs["scipy"].location_of(int(v)) for v in rng.integers(0, n, 24)]
    sources, targets = points[:12], points[12:]
    for _ in range(3):
        weights = _metric(graphs["scipy"], rng)
        for graph in graphs.values():
            graph.set_weights(weights)
        truth = graphs["scipy"].distance_matrix(sources, targets)
        for name, graph in graphs.items():
            assert np.array_equal(graph.distance_matrix(sources, targets), truth), name
            pairwise = [[graph.distance(s, t) for t in targets] for s in sources]
            assert np.array_equal(np.array(pairwise), truth), name
    # Back to free flow: the answers are the free-flow ones again.
    fresh = RoadGraph.for_city("madison", router="ch", metric="time")
    for graph in graphs.values():
        graph.set_weights(np.asarray(graph.free_flow))
        assert np.array_equal(
            graph.distance_matrix(sources, targets), fresh.distance_matrix(sources, targets)
        )


def test_speed_bound_keeps_the_cost_floor_admissible() -> None:
    graph = RoadGraph.for_city("madison", router="ch", metric="time")
    rng = np.random.default_rng(1)
    graph.set_weights(_metric(graph, rng))
    from dispatch_sim.geo.distance import haversine

    for _ in range(50):
        a, b = (graph.location_of(int(v)) for v in rng.integers(0, len(graph), 2))
        assert graph.cost_floor(haversine(a, b)) <= graph.distance(a, b)


@pytest.mark.parametrize("backend", ["adaptive", "buckets", "expansion", "scipy"])
def test_road_index_stays_exact(backend: str) -> None:
    router = "scipy" if backend == "scipy" else "ch"
    graph = RoadGraph.for_city("madison", router=router, metric="time")
    index = RoadNearestIndex(graph, backend)
    rng = np.random.default_rng(2)
    dashers = [
        Dasher(id=f"d{i}", current_location=graph.location_of(int(v)))
        for i, v in enumerate(rng.integers(0, len(graph), 40))
    ]
    for dasher in dashers:
        index.index_dasher(dasher)
    queries = [graph.location_of(int(v)) for v in rng.integers(0, len(graph), 6)]
    for _ in range(3):
        graph.set_weights(_metric(graph, rng))
        for q in queries:
            brute = sorted((graph.distance(d.current_location, q), d.id) for d in dashers)[:5]
            assert index.k_nearest(q, 5) == [(i, c) for c, i in brute]


def test_listeners_are_held_weakly() -> None:
    graph = RoadGraph.for_city("madison", router="ch", metric="time")
    calls: list[int] = []

    class Listener:
        def changed(self, arcs: np.ndarray) -> None:
            calls.append(len(arcs))

    listener = Listener()
    graph.add_listener(listener.changed)
    rng = np.random.default_rng(3)
    graph.set_weights(_metric(graph, rng))
    assert len(calls) == 1
    del listener
    gc.collect()
    graph.set_weights(_metric(graph, rng))
    assert len(calls) == 1


def test_a_static_graph_refuses_new_weights() -> None:
    graph = RoadGraph.for_city("madison", router="ch")
    with pytest.raises(RuntimeError, match="static"):
        graph.set_weights(np.asarray(graph.weights))
    assert graph.cost_floor(123.0) == 123.0
    assert isinstance(graph.location_of(0), Location)
