"""How often today's routes break a turn restriction that runs through a way.

Phase 4 applied every restriction whose ``via`` is a node and counted, without applying, those
whose ``via`` is a way: "from road A, along the short link B, you may not turn onto C", most of
them U-turns across a divided road's median. Whether applying them is worth a second kind of
graph expansion depends on how often a route actually makes such a manoeuvre, so this matches
each one to the arc sequence it forbids (an arc into the link, the arcs along it, an arc out)
and counts the routes the current router, which obeys the node restrictions, produces that
contain one.

    python scripts/measure_via_way_restrictions.py --city chicago_metro --metric time

Prints JSON; ``docs/corrections.md`` (C9) quotes it.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from measure_turn_restrictions import _trips

from dispatch_sim.geo.road import RoadGraph, turns
from dispatch_sim.geo.road.build import download

Coord = tuple[float, float]


def _relations(extracts: list[Path], counts: Counter[str]) -> list[tuple[str, int, list[int], int]]:
    import osmium

    out = []
    for path in extracts:
        for r in turns._objects(path, osmium.osm.RELATION):
            if r.tags.get("type") != "restriction":
                continue
            via = [m for m in r.members if m.role == "via"]
            if not via or any(m.type != "w" for m in via):
                continue
            counts["via-way relations"] += 1
            kind, why = turns._kind(r.tags)
            if kind is None:
                counts[f"skipped: {why}"] += 1
                continue
            frm = [m.ref for m in r.members if m.role == "from" and m.type == "w"]
            to = [m.ref for m in r.members if m.role == "to" and m.type == "w"]
            if len(frm) != 1 or len(to) != 1:
                counts["skipped: several from or to ways"] += 1
                continue
            out.append((kind, frm[0], [m.ref for m in via], to[0]))
    return out


def _sequences(
    graph: RoadGraph, extracts: list[Path], counts: Counter[str]
) -> set[tuple[int, ...]]:
    """Every forbidden arc sequence on ``graph``: entry arc, arcs along the via ways, exit."""
    import osmium

    relations = _relations(extracts, counts)
    ways = {w for _, f, vs, t in relations for w in (f, t, *vs)}
    way_nodes: dict[int, list[int]] = {}
    for path in extracts:
        for w in turns._objects(path, osmium.osm.WAY):
            if w.id in ways:
                way_nodes[w.id] = [n.ref for n in w.nodes]
    wanted = {n for ns in way_nodes.values() for n in ns}
    where: dict[int, Coord] = {}
    for path in extracts:
        for n in turns._objects(path, osmium.osm.NODE):
            if n.id in wanted and n.location.valid():
                where[n.id] = (float(np.float32(n.location.lat)), float(np.float32(n.location.lon)))

    lat32 = graph.lat.astype(np.float32).astype(np.float64).tolist()
    lon32 = graph.lon.astype(np.float32).astype(np.float64).tolist()
    junction = {c: i for i, c in enumerate(zip(lat32, lon32, strict=True))}
    first, last = graph.arc_steps()
    offsets, heads = graph.arc_offsets(), graph.arc_heads()
    order = np.argsort(heads, kind="stable")
    in_offsets = np.searchsorted(heads[order], np.arange(len(graph) + 1))

    def out_of(v: int) -> list[int]:
        return list(range(int(offsets[v]), int(offsets[v + 1])))

    def into(v: int) -> list[int]:
        return [int(a) for a in order[in_offsets[v] : in_offsets[v + 1]]]

    def chain(node_ids: list[int]) -> list[int] | None:
        """The arcs along a node sequence, junction to junction, or None if it leaves the graph."""
        found_coords = [where.get(n) for n in node_ids]
        coords = [c for c in found_coords if c is not None]
        if len(coords) != len(found_coords):
            return None
        stops = [i for i, c in enumerate(coords) if c in junction]
        if not stops or stops[0] != 0 or stops[-1] != len(coords) - 1:
            return None
        arcs: list[int] = []
        for a, b in itertools.pairwise(stops):
            u, v, step = junction[coords[a]], junction[coords[b]], coords[a + 1]
            found = [e for e in out_of(u) if int(heads[e]) == v and first[e] == step]
            if len(found) != 1:
                return None
            arcs.append(found[0])
        return arcs

    def neighbours(way: int, node: int) -> set[Coord]:
        ns = way_nodes.get(way, [])
        return {
            c
            for i, n in enumerate(ns)
            if n == node
            for j in (i - 1, i + 1)
            if 0 <= j < len(ns) and (c := where.get(ns[j])) is not None
        }

    forbidden: set[tuple[int, ...]] = set()
    for kind, from_way, vias, to_way in relations:
        if len(vias) != 1:
            counts["skipped: several via ways"] += 1
            continue
        nodes = way_nodes.get(vias[0])
        f_nodes, t_nodes = set(way_nodes.get(from_way, [])), set(way_nodes.get(to_way, []))
        if not nodes:
            counts["not in the extract"] += 1
            continue
        # The via way runs from where the from way meets it to where the to way does.
        if nodes[0] in f_nodes and nodes[-1] in t_nodes:
            via = nodes
        elif nodes[-1] in f_nodes and nodes[0] in t_nodes:
            via = nodes[::-1]
        else:
            counts["via way does not join from and to at its ends"] += 1
            continue
        middle = chain(via)
        start, end = where.get(via[0]), where.get(via[-1])
        if middle is None or start not in junction or end not in junction:
            counts["not on the graph"] += 1
            continue
        c1, c2 = junction[start], junction[end]
        entering = [a for a in into(c1) if last[a] in neighbours(from_way, via[0])]
        leaving = [b for b in out_of(c2) if first[b] in neighbours(to_way, via[-1])]
        if not entering or not leaving:
            counts["no matching arcs"] += 1
            continue
        counts["matched"] += 1
        banned = leaving if kind.startswith("no_") else [b for b in out_of(c2) if b not in leaving]
        forbidden.update((a, *middle, b) for a in entering for b in banned)
    return forbidden


def _contains(arcs: list[int], sequences: dict[int, list[tuple[int, ...]]]) -> bool:
    for i, a in enumerate(arcs):
        for seq in sequences.get(a, ()):
            if tuple(arcs[i : i + len(seq)]) == seq:
                return True
    return False


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    p.add_argument("--city", default="chicago_metro")
    p.add_argument("--local", type=int, default=2000)
    p.add_argument("--long", type=int, default=300)
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--metric", choices=("distance", "time"), default="distance")
    p.add_argument("--cache-dir", type=Path, default=Path(".osm-cache"))
    args = p.parse_args(argv)

    graph = RoadGraph.for_city(args.city, router="ch", metric=args.metric, customizable=False)
    if graph.turn_restrictions is None:
        print(f"no turn restrictions for {args.city}; build them first", file=sys.stderr)
        return 1
    counts: Counter[str] = Counter()
    forbidden = _sequences(graph, download(args.city, args.cache_dir), counts)
    by_first: dict[int, list[tuple[int, ...]]] = {}
    for seq in forbidden:
        by_first.setdefault(seq[0], []).append(seq)

    out: dict[str, Any] = {
        "city": args.city,
        "metric": args.metric,
        "osm": dict(sorted(counts.items())),
        "forbidden_sequences": len(forbidden),
    }
    rng = np.random.default_rng(args.seed)
    for name, count, local in (("local", args.local, True), ("long", args.long, False)):
        trips = _trips(graph, count, local, rng)
        breaking = sum(_contains(graph.route_edges(s, t)[1].tolist(), by_first) for s, t in trips)
        out[name] = {"trips": len(trips), "breaking_a_via_way_restriction": breaking / len(trips)}
    print(json.dumps(out, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
