"""The road graph, and the properties road mode's correctness rests on."""

from __future__ import annotations

import itertools
import math
import random

import numpy as np
import pytest

from dispatch_sim.geo.distance import haversine
from dispatch_sim.geo.road import RoadGraph, UnreachableError
from dispatch_sim.models import Location

pytestmark = pytest.mark.skipif(
    not (RoadGraph.available() and "madison" in RoadGraph.available()),
    reason="madison road graph not built (python scripts/build_road_graph.py --city madison)",
)


@pytest.fixture(scope="module")
def graph() -> RoadGraph:
    return RoadGraph.for_city("madison")


def _nodes(graph: RoadGraph, count: int, seed: int = 5) -> list[Location]:
    rng = random.Random(seed)
    return [graph.location_of(rng.randrange(len(graph))) for _ in range(count)]


def test_graph_loads_with_expected_shape(graph: RoadGraph) -> None:
    # The public street network only: ~6.5k junctions. Driveways and parking aisles, which
    # the build excludes, would more than treble it.
    assert len(graph) > 5_000
    assert graph.edge_count > len(graph)
    assert graph.city == "madison"
    assert "OpenStreetMap" in graph.attribution


def test_every_junction_reaches_every_other(graph: RoadGraph) -> None:
    """The build keeps only the largest *strongly* connected component.

    Weak connectivity would not be enough: a node you can drive into but not out of would
    strand any dasher placed on it for the whole run, and the symptom would look like a
    matching bug rather than a graph one.
    """
    points = _nodes(graph, 40)
    target = points[0]
    for origin in points[1:]:
        assert math.isfinite(graph.distance(origin, target))
        assert math.isfinite(graph.distance(target, origin))


def test_road_distance_is_never_shorter_than_the_straight_line(graph: RoadGraph) -> None:
    """The admissibility property. H3's stopping proof depends on it directly.

    ``min_distance_outside_disk(k)`` bounds the *straight-line* distance to anything outside
    the searched disk. The ring search stays exact under road costs only because a road path
    can never undercut the great-circle line, so a candidate beating that bound in road
    metres still beats everything unexplored.
    """
    a_points, b_points = _nodes(graph, 300, seed=1), _nodes(graph, 300, seed=2)
    for a, b in zip(a_points, b_points, strict=True):
        road = graph.distance(a, b)
        if math.isfinite(road):
            # Exact, no slack: weights are rounded up from the stored coordinates.
            assert road >= haversine(a, b), f"{road} < {haversine(a, b)}"


def test_no_edge_is_shorter_than_the_straight_line_between_its_ends(graph: RoadGraph) -> None:
    """The same property at the source, on every edge rather than a sample of paths.

    Before integer weights it failed on a third of Madison's edges, by up to 0.67 m: edge
    lengths were measured on float64 coordinates and the coordinates then stored as float32.
    Every path is a sum of edges, so this is what makes the path-level property hold.
    """
    offsets, heads, lengths = graph.arc_offsets(), graph.arc_heads(), graph.lengths_cm
    for u in range(len(graph)):
        here = graph.location_of(u)
        for i in range(int(offsets[u]), int(offsets[u + 1])):
            metres = float(lengths[i]) / 100.0
            assert metres >= haversine(here, graph.location_of(int(heads[i])))


def test_distance_to_self_is_zero(graph: RoadGraph) -> None:
    for point in _nodes(graph, 20):
        assert graph.distance(point, point) == 0.0


def test_one_way_streets_make_distance_asymmetric(graph: RoadGraph) -> None:
    a_points, b_points = _nodes(graph, 80, seed=3), _nodes(graph, 80, seed=4)
    asymmetric = sum(
        1
        for a, b in zip(a_points, b_points, strict=True)
        if abs(graph.distance(a, b) - graph.distance(b, a)) > 1.0
    )
    assert asymmetric > 0, "a network with one-way streets must produce asymmetric distances"


def test_routing_is_deterministic_across_instances(graph: RoadGraph) -> None:
    other = RoadGraph.for_city("madison")
    a_points, b_points = _nodes(graph, 30, seed=6), _nodes(graph, 30, seed=7)
    for a, b in zip(a_points, b_points, strict=True):
        assert graph.distance(a, b) == other.distance(a, b)
        assert graph.path_geometry(a, b) == other.path_geometry(a, b)


def test_the_cache_changes_speed_and_not_answers(graph: RoadGraph) -> None:
    cold = RoadGraph.for_city("madison", cache_fields=1)
    a_points, b_points = _nodes(graph, 25, seed=8), _nodes(graph, 25, seed=9)
    for a, b in zip(a_points, b_points, strict=True):
        assert cold.distance(a, b) == pytest.approx(graph.distance(a, b))


def test_distances_to_agrees_with_pairwise(graph: RoadGraph) -> None:
    """The batched query is an optimisation, so it must not be a different answer."""
    origins = _nodes(graph, 40, seed=10)
    target = _nodes(graph, 1, seed=11)[0]
    batched = graph.distances_to(target, origins)
    for origin, value in zip(origins, batched, strict=True):
        assert value == pytest.approx(graph.distance(origin, target))


def test_route_geometry_starts_and_ends_where_asked(graph: RoadGraph) -> None:
    a_points, b_points = _nodes(graph, 25, seed=12), _nodes(graph, 25, seed=13)
    for a, b in zip(a_points, b_points, strict=True):
        geometry = graph.path_geometry(a, b)
        assert len(geometry) >= 2
        assert haversine(geometry[0], a) < 1.0
        assert haversine(geometry[-1], b) < 1.0


def test_route_geometry_length_matches_the_routed_distance(graph: RoadGraph) -> None:
    """What is drawn must be what was charged for, or replay lies about the simulation."""
    a_points, b_points = _nodes(graph, 20, seed=14), _nodes(graph, 20, seed=15)
    for a, b in zip(a_points, b_points, strict=True):
        routed = graph.distance(a, b)
        geometry = graph.path_geometry(a, b)
        walked = sum(haversine(p, q) for p, q in itertools.pairwise(geometry))
        # Shape points are stored as float32, so the walk accumulates a little rounding.
        assert walked == pytest.approx(routed, rel=0.005)


def test_geometry_is_json_serializable_as_plain_floats(graph: RoadGraph) -> None:
    import json

    a, b = _nodes(graph, 2, seed=16)
    geometry = graph.path_geometry(a, b)
    payload = json.dumps([[p.lat, p.lon] for p in geometry])
    assert json.loads(payload)[0] == [geometry[0].lat, geometry[0].lon]


def test_outgoing_length_is_positive_everywhere(graph: RoadGraph) -> None:
    """The sampler weights by this; a zero would make a junction unreachable to it."""
    lengths = graph.outgoing_length()
    assert len(lengths) == len(graph)
    assert (lengths > 0).all()


def test_node_for_snaps_a_point_that_is_not_on_the_graph(graph: RoadGraph) -> None:
    on_graph = graph.location_of(1234)
    assert graph.node_for(on_graph) == 1234
    nudged = Location(on_graph.lat + 1e-5, on_graph.lon + 1e-5)
    assert graph.node_for(nudged) == graph.nearest_node(nudged)


def test_missing_city_explains_how_to_build_it() -> None:
    with pytest.raises(FileNotFoundError, match="build_road_graph"):
        RoadGraph.for_city("atlantis")


def test_unreachable_raises_rather_than_returning_infinity(graph: RoadGraph) -> None:
    """An infinity would propagate into a travel time and schedule an event at the end of
    the universe; a raise stops the run where the problem is."""
    marooned = RoadGraph.for_city("madison")
    # Junction 0's route target: its arrival node if a restriction runs through it.
    marooned._backward[marooned.target_node(0)] = np.full(len(marooned), np.inf)
    with pytest.raises(UnreachableError):
        marooned.distance(marooned.location_of(5), marooned.location_of(0))
