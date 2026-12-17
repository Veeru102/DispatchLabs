"""Turn restrictions from OSM onto a built graph, on a hand-made extract.

A crossroads at 1 with four arms (north 2, east 3, south 4, west 5), every way split at the
centre as OSM asks, and a ring road far enough out that through the centre is the short way
between any two arms::

            9 ----- 2 ----- 6
            |       |       |
            5 ----- 1 ----- 3
            |       |       |
            8 ----- 4 ----- 7

One relation per rule: a no-left-turn and an only-straight-on that apply, one via a way that
applies (from the south arm along the east arm, no left onto the ring towards 6), and five
that must not (lorries only, cars exempted, time-conditional, a via way that does not meet
its to-way, via a point off the graph).
"""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("osmium")

from dispatch_sim.geo.road import RoadGraph, turns
from dispatch_sim.geo.road import build as B
from dispatch_sim.models import Location

BOUNDS = (42.99, -89.01, 43.01, -88.99)
D = 0.002
NODES = {
    1: (43.0, -89.0),
    2: (43.0 + D, -89.0),
    3: (43.0, -89.0 + D),
    4: (43.0 - D, -89.0),
    5: (43.0, -89.0 - D),
    6: (43.0 + 2 * D, -89.0 + 2 * D),
    7: (43.0 - 2 * D, -89.0 + 2 * D),
    8: (43.0 - 2 * D, -89.0 - 2 * D),
    9: (43.0 + 2 * D, -89.0 - 2 * D),
}
ROAD = {"highway": "residential"}
WAYS = {
    200: [2, 1],  # north arm
    201: [1, 3],  # east arm
    202: [4, 1],  # south arm
    203: [1, 5],  # west arm
    210: [2, 6, 3],
    211: [3, 7, 4],
    212: [4, 8, 5],
    213: [5, 9, 2],
}
# (id, tags, from way, via (type, ref), to way)
RELATIONS = [
    (300, {"restriction": "no_left_turn"}, 200, ("node", 1), 201),  # north -> east: a left
    (301, {"restriction": "only_straight_on"}, 203, ("node", 1), 201),  # from west: east only
    (302, {"restriction:hgv": "no_right_turn"}, 202, ("node", 1), 201),
    (303, {"restriction": "no_right_turn", "except": "motorcar"}, 202, ("node", 1), 201),
    (304, {"restriction:conditional": "no_left_turn @ (Mo-Fr 07:00-09:00)"}, 202, ("node", 1), 203),
    (305, {"restriction": "no_u_turn"}, 200, ("way", 201), 200),
    (306, {"restriction": "no_left_turn"}, 210, ("node", 6), 210),
    (307, {"restriction": "no_left_turn"}, 202, ("way", 201), 210),
]


def _write(path: Path) -> Path:
    lines = ['<?xml version="1.0" encoding="UTF-8"?>', '<osm version="0.6">']
    lines += [f'<node id="{i}" version="1" lat="{a}" lon="{b}"/>' for i, (a, b) in NODES.items()]
    for way_id, refs in WAYS.items():
        lines.append(f'<way id="{way_id}" version="1">')
        lines += [f'<nd ref="{r}"/>' for r in refs]
        lines += [f'<tag k="{k}" v="{v}"/>' for k, v in ROAD.items()]
        lines.append("</way>")
    for rel_id, tags, frm, (via_type, via), to in RELATIONS:
        lines.append(f'<relation id="{rel_id}" version="1">')
        lines.append(f'<member type="way" ref="{frm}" role="from"/>')
        lines.append(f'<member type="{via_type}" ref="{via}" role="via"/>')
        lines.append(f'<member type="way" ref="{to}" role="to"/>')
        lines += [f'<tag k="{k}" v="{v}"/>' for k, v in {"type": "restriction", **tags}.items()]
        lines.append("</relation>")
    lines.append("</osm>")
    path.write_text("\n".join(lines))
    return path


@pytest.fixture(scope="module")
def crossroads(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    directory = tmp_path_factory.mktemp("turns")
    extract = _write(directory / "cross.osm")
    B.GRAPH_SOURCES["cross"] = B.GraphSource(BOUNDS, (("file://", "cross.osm"),))
    try:
        B.build_graph("cross", [extract], directory / "cross.roadgraph.npz")
    finally:
        del B.GRAPH_SOURCES["cross"]
    return directory / "cross.roadgraph.npz", extract


def _osm(graph: RoadGraph, junction: int) -> int:
    lat, lon = float(graph.lat[junction]), float(graph.lon[junction])
    (hit,) = [n for n, (a, b) in NODES.items() if abs(a - lat) < 1e-5 and abs(b - lon) < 1e-5]
    return hit


def _turns(graph: RoadGraph, r: turns.TurnRestrictions) -> set[tuple[int, int, int]]:
    tails, heads = graph.arc_tails(), graph.arc_heads()
    out = set()
    for a, b in zip(r.from_arc.tolist(), r.to_arc.tolist(), strict=True):
        assert heads[a] == tails[b]
        out.add(
            (_osm(graph, int(tails[a])), _osm(graph, int(heads[a])), _osm(graph, int(heads[b])))
        )
    return out


def test_only_the_restrictions_that_bind_a_car_are_matched(crossroads: tuple[Path, Path]) -> None:
    path, extract = crossroads
    graph = RoadGraph(path, turn_restrictions=False)
    r = turns.match_osm(graph, [extract])
    # North->east is the left turn; from the west, everything but straight on (U-turn too).
    assert _turns(graph, r) == {(2, 1, 3), (5, 1, 2), (5, 1, 4), (5, 1, 5)}
    tails, heads = graph.arc_tails(), graph.arc_heads()
    walks = {
        (_osm(graph, int(tails[q[0]])), *(_osm(graph, int(heads[a])) for a in q))
        for q in r.sequences
    }
    # 6 is a bend, not a junction: the ring's arc out of 3 runs through it to 2.
    assert walks == {(4, 1, 3, 2)}
    assert r.info["osm"] == {
        "relations": 8,
        "matched": 2,
        "matched via a way": 1,
        "skipped: other vehicles only": 1,
        "skipped: car exempted": 1,
        "skipped: conditional": 1,
        "via way: does not join from and to at its ends": 1,
        "not on the graph": 1,
    }
    assert r.info["dropped_for_connectivity"] == 0


def test_routes_obey_them_and_ignore_them_only_when_asked(crossroads: tuple[Path, Path]) -> None:
    path, extract = crossroads
    free = RoadGraph(path, turn_restrictions=False)
    turns.save(
        turns.turns_path(path),
        turns.match_osm(free, [extract]),
        free.arc_offsets(),
        free.arc_heads(),
    )
    try:
        graph = RoadGraph(path)
        assert graph.turn_restrictions is not None and graph.routing.expanded
        north, east = Location(*NODES[2]), Location(*NODES[3])
        # Ignoring the restriction: left at the centre. Obeying it: right, turn round at the
        # west junction, and back across the centre, straight on, which is all the west allows
        # (711 m, against 867 m round the ring).
        assert [_osm(free, j) for j in free.route(north, east)[1]] == [2, 1, 3]
        assert [_osm(graph, j) for j in graph.route(north, east)[1]] == [2, 1, 5, 1, 3]
        assert graph.distance(north, east) > free.distance(north, east)
        # A dasher who *stops* at the centre may leave by any road, the east arm included.
        assert [_osm(graph, j) for j in graph.route(Location(*NODES[1]), east)[1]] == [1, 3]
        # And the centre is still a destination, whichever way you come.
        assert graph.distance(Location(*NODES[5]), Location(*NODES[1])) == free.distance(
            Location(*NODES[5]), Location(*NODES[1])
        )
        assert graph.stats()["turn_restrictions"] == 5  # four turns, one sequence
    finally:
        turns.turns_path(path).unlink()
