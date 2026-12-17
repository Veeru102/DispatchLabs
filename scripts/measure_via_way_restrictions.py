"""How often routes break a turn restriction that runs through a way.

A via-way restriction says "from road A, along the short link B, you may not turn onto C";
most are U-turns across a divided road's median. Phase 4 applied only restrictions via a
node. This matches every via-way restriction to the arc sequences it forbids (an arc into the
link, the arcs along it, an arc out; ``turns.match_osm``) and counts the routes the router
produces that contain one. Before Phase 5 applied them (commit ``3ffae81``) the count was
0.2-2.3% of routes depending on graph and trip length; now that the routing graph honours
them it must be zero.

    python scripts/measure_via_way_restrictions.py --city chicago_metro --metric time

Prints JSON; ``docs/corrections.md`` (C9) quotes it.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from measure_turn_restrictions import _trips

from dispatch_sim.geo.road import RoadGraph, turns
from dispatch_sim.geo.road.build import download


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
    matched = turns.match_osm(graph, download(args.city, args.cache_dir))
    forbidden = set(matched.sequences)
    applied = graph.turn_restrictions.sequences
    by_first: dict[int, list[tuple[int, ...]]] = {}
    for seq in forbidden:
        by_first.setdefault(seq[0], []).append(seq)

    out: dict[str, Any] = {
        "city": args.city,
        "metric": args.metric,
        "osm": matched.info["osm"],
        "forbidden_sequences": len(forbidden),
        "applied_by_the_router": len(applied),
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
