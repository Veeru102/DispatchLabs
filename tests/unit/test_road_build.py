"""The OSM -> graph build, on a hand-made extract where every rule has a case.

The layout (north up; ``=`` two-way, ``>`` one-way, ``:`` excluded way)::

        6 <---- 12 <-.          6, 12 at 43.002
        |            |  one-way 5 -> 12 -> 6
    1 = 2 = 3 = 4 =  5 ( loop 5-50-51-5 )      main street at 43.000
    ^   :   |   :
    13  30  7   31                             13, 7 at 42.998; 30, 31 dead-end stubs
    `-------'   one-way, tagged oneway=-1 on 1 -> 13 -> 7, so driven 7 -> 13 -> 1

    2 : 30 is a driveway and 4 : 31 a busway; neither may become a road. A residential way
    6 -> 44 -> 7 leaves the bounding box at 44 and comes back; it must not become a 6 -> 7
    chord.
"""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("osmium")

from dispatch_sim.geo.distance import haversine
from dispatch_sim.geo.road import RoadGraph
from dispatch_sim.geo.road import build as B
from dispatch_sim.models import Location

BOUNDS = (42.99, -89.01, 43.01, -88.99)

NODES = {
    1: (43.000, -89.004),
    2: (43.000, -89.002),
    3: (43.000, -89.000),
    4: (43.000, -88.998),
    5: (43.000, -88.996),
    6: (43.002, -89.000),
    7: (42.998, -89.000),
    12: (43.002, -88.996),
    13: (42.998, -89.004),
    30: (42.999, -89.002),
    31: (42.999, -88.998),
    44: (42.999, -89.020),  # outside BOUNDS
    50: (43.0005, -88.9955),
    51: (42.9995, -88.9955),
    60: (43.005, -89.005),
    61: (43.006, -89.005),
}

WAYS: list[tuple[list[int], dict[str, str]]] = [
    ([1, 2, 3, 4, 5], {"highway": "residential"}),
    ([6, 3, 7], {"highway": "tertiary", "maxspeed": "25 mph"}),
    ([5, 12, 6], {"highway": "residential", "oneway": "yes"}),
    ([1, 13, 7], {"highway": "residential", "oneway": "-1"}),
    ([2, 30], {"highway": "service", "service": "driveway"}),
    ([4, 31], {"highway": "busway"}),
    ([6, 44, 7], {"highway": "residential"}),
    ([5, 50, 51, 5], {"highway": "residential"}),
    ([60, 61], {"highway": "motorway"}),  # no oneway tag: one-way by default
]

JUNCTIONS = {1, 3, 5, 6, 7}
EXPECTED_EDGES = {
    (1, 3), (3, 1), (3, 5), (5, 3), (3, 6), (6, 3), (3, 7), (7, 3),
    (5, 6),  # one-way via 12
    (7, 1),  # oneway=-1 via 13
}  # fmt: skip


def _write_extract(path: Path) -> Path:
    lines = ['<?xml version="1.0" encoding="UTF-8"?>', '<osm version="0.6">']
    for node_id, (lat, lon) in NODES.items():
        lines.append(f'<node id="{node_id}" version="1" lat="{lat}" lon="{lon}"/>')
    for way_id, (refs, tags) in enumerate(WAYS, start=100):
        lines.append(f'<way id="{way_id}" version="1">')
        lines.extend(f'<nd ref="{r}"/>' for r in refs)
        lines.extend(f'<tag k="{k}" v="{v}"/>' for k, v in tags.items())
        lines.append("</way>")
    lines.append("</osm>")
    path.write_text("\n".join(lines))
    return path


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> tuple[RoadGraph, B.BuildStats]:
    directory = tmp_path_factory.mktemp("build")
    extract = _write_extract(directory / "testville.osm")
    B.GRAPH_SOURCES["testville"] = B.GraphSource(BOUNDS, (("file://", "testville.osm"),))
    try:
        stats = B.build_graph("testville", [extract], directory / "testville.roadgraph.npz")
    finally:
        del B.GRAPH_SOURCES["testville"]
    return RoadGraph(directory / "testville.roadgraph.npz"), stats


def _osm_id(graph: RoadGraph, junction: int) -> int:
    lat, lon = float(graph.lat[junction]), float(graph.lon[junction])
    (hit,) = [n for n, (a, b) in NODES.items() if abs(a - lat) < 1e-5 and abs(b - lon) < 1e-5]
    return hit


def _edges(graph: RoadGraph) -> set[tuple[int, int]]:
    csr = graph._csr
    return {
        (_osm_id(graph, u), _osm_id(graph, int(v)))
        for u in range(len(graph))
        for v in csr.indices[csr.indptr[u] : csr.indptr[u + 1]]
    }


def test_only_real_junctions_survive_contraction(built: tuple[RoadGraph, B.BuildStats]) -> None:
    """2 and 4 stay shape points: the driveway and the busway must not make them forks."""
    graph, _ = built
    assert {_osm_id(graph, j) for j in range(len(graph))} == JUNCTIONS


def test_edges_follow_one_way_rules_and_never_jump_the_boundary(
    built: tuple[RoadGraph, B.BuildStats],
) -> None:
    graph, _ = built
    edges = _edges(graph)
    assert edges == EXPECTED_EDGES
    assert (6, 7) not in edges and (7, 6) not in edges  # the out-of-bounds chord
    assert (1, 7) not in edges  # oneway=-1 runs against the way's node order
    assert (6, 5) not in edges


def test_geometry_carries_the_shape_points(built: tuple[RoadGraph, B.BuildStats]) -> None:
    graph, _ = built
    path = graph.path_geometry(Location(*NODES[1]), Location(*NODES[5]))
    assert [(round(p.lat, 4), round(p.lon, 4)) for p in path] == [NODES[i] for i in (1, 2, 3, 4, 5)]


def test_weights_are_integer_centimetres_rounded_up(built: tuple[RoadGraph, B.BuildStats]) -> None:
    graph, _ = built
    csr = graph._csr
    assert np.array_equal(csr.data, np.round(csr.data))
    for u in range(len(graph)):
        for i in range(int(csr.indptr[u]), int(csr.indptr[u + 1])):
            v = int(csr.indices[i])
            metres = float(csr.data[i]) / B.WEIGHT_SCALE
            assert metres >= haversine(graph.location_of(u), graph.location_of(v))
    # 1 -> 3 is two straight segments; the weight is their sum, rounded up by under 1 cm.
    shape = [Location(*map(float, np.float32(NODES[i]))) for i in (1, 2, 3)]
    exact = sum(haversine(a, b) for a, b in itertools.pairwise(shape))
    routed = graph.distance(Location(*NODES[1]), Location(*NODES[3]))
    assert exact < routed <= exact + 0.01


def test_one_way_streets_make_routes_asymmetric(built: tuple[RoadGraph, B.BuildStats]) -> None:
    graph, _ = built
    five, six = Location(*NODES[5]), Location(*NODES[6])
    # 5 -> 6 takes the one-way short cut; 6 -> 5 must go back round through 3.
    assert graph.distance(five, six) < graph.distance(six, five)


def test_loop_roads_are_dropped_and_reported(built: tuple[RoadGraph, B.BuildStats]) -> None:
    _, stats = built
    assert stats.dropped_loop_metres > 0


def test_maxspeed_sets_the_travel_time(tmp_path: Path) -> None:
    extract = _write_extract(tmp_path / "t.osm")
    B.GRAPH_SOURCES["t"] = B.GraphSource(BOUNDS, (("file://", "t.osm"),))
    try:
        B.build_graph("t", [extract], tmp_path / "t.npz")
    finally:
        del B.GRAPH_SOURCES["t"]
    blob = np.load(tmp_path / "t.npz")
    graph = RoadGraph(tmp_path / "t.npz")
    for u in range(len(graph)):
        for i in range(int(blob["indptr"][u]), int(blob["indptr"][u + 1])):
            v = int(blob["indices"][i])
            if {_osm_id(graph, u), _osm_id(graph, v)} == {3, 6}:
                metres = blob["weight_cm"][i] / 100
                seconds = blob["duration_cs"][i] / 100
                assert metres / seconds == pytest.approx(25 * 1.609344 / 3.6, rel=1e-3)


def test_motorways_are_one_way_unless_tagged_otherwise(tmp_path: Path) -> None:
    ways, _ = B.parse_extracts([_write_extract(tmp_path / "t.osm")])
    refs = [
        ways.refs[ways.offsets[i] : ways.offsets[i + 1]].tolist() for i in range(len(ways.oneway))
    ]
    oneway = dict(zip(map(tuple, refs), ways.oneway.tolist(), strict=True))
    assert oneway[(60, 61)] is True
    assert oneway[(1, 2, 3, 4, 5)] is False
    assert len(refs) == len(WAYS) - 2  # the driveway and the busway are not roads


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("50", 50.0),
        ("25 mph", 40.2336),
        ("30 km/h", 30.0),
        ("signals", None),
        ("", None),
        (None, None),
    ],
)
def test_parse_maxspeed(value: str | None, expected: float | None) -> None:
    got = B.parse_maxspeed(value)
    assert got == (pytest.approx(expected) if expected is not None else None)


def test_an_old_format_artifact_is_refused(tmp_path: Path) -> None:
    np.savez(tmp_path / "old.npz", lat=np.zeros(1), meta=np.array(["x", "", "", "", ""]))
    with pytest.raises(ValueError, match="Rebuild"):
        RoadGraph(tmp_path / "old.npz")
