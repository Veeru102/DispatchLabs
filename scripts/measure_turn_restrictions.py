"""What obeying turn restrictions changes: route legality, route length, router cost.

The same random trips are routed twice on one graph, ignoring the restrictions and obeying
them. Prints JSON; ``docs/corrections.md`` (C9) quotes it. Needs ``data/<city>.turns.npz``
(``scripts/build_turn_restrictions.py``) and the native routing core.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from typing import Any

import numpy as np

from dispatch_sim.geo.road import RoadGraph, native


def _trips(graph: RoadGraph, count: int, local: bool, rng: np.random.Generator) -> list[Any]:
    """Dispatch-length trips (1-6 km apart in a straight line) or uniformly random ones."""
    lat, lon = graph.lat, graph.lon
    out: list[tuple[int, int]] = []
    while len(out) < count:
        s = int(rng.integers(len(graph)))
        if not local:
            out.append((s, int(rng.integers(len(graph)))))
            continue
        km = np.hypot(
            (lat - lat[s]) * 111.2, (lon - lon[s]) * 111.2 * math.cos(math.radians(lat[s]))
        )
        near = np.flatnonzero((km > 1.0) & (km < 6.0))
        if len(near):
            out.append((s, int(near[rng.integers(len(near))])))
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--city", default="chicago_metro")
    p.add_argument("--local", type=int, default=2000)
    p.add_argument("--long", type=int, default=300)
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--metric", choices=("distance", "time"), default="distance")
    args = p.parse_args(argv)

    # Static hierarchies under either metric: this measures routes, not a changing metric.
    kwargs: dict[str, Any] = {"router": "ch", "metric": args.metric, "customizable": False}
    free = RoadGraph.for_city(args.city, turn_restrictions=False, **kwargs)
    legal = RoadGraph.for_city(args.city, **kwargs)
    restrictions = legal.turn_restrictions
    if restrictions is None:
        print(f"no turn restrictions for {args.city}; build them first", file=sys.stderr)
        return 1
    forbidden = set(zip(restrictions.from_arc.tolist(), restrictions.to_arc.tolist(), strict=True))
    out: dict[str, Any] = {
        "city": args.city,
        "metric": args.metric,
        "junctions": len(legal),
        "routing_nodes": legal.routing.nodes,
        "arcs": legal.edge_count,
        "routing_arcs": len(legal.routing.heads),
        "forbidden_turns": len(restrictions),
        "restrictions": restrictions.info,
    }
    dn = native.module()
    for graph, key in ((free, "ignored"), (legal, "obeyed")):
        # Built fresh, not loaded: the cost of preprocessing each graph from scratch.
        started = time.perf_counter()
        hierarchy = dn.ContractionHierarchy.build(graph.native_graph())
        out[f"hierarchy_{key}"] = {
            "build_seconds": time.perf_counter() - started,
            "memory_mb": hierarchy.memory_bytes / 2**20,
        }
    rng = np.random.default_rng(args.seed)
    for name, count, local in (("local", args.local, True), ("long", args.long, False)):
        trips = _trips(free, count, local, rng)
        illegal = 0
        longer: list[float] = []
        for s, t in trips:
            cost, arcs = free.route_edges(s, t)
            if forbidden & set(zip(arcs[:-1].tolist(), arcs[1:].tolist(), strict=True)):
                illegal += 1
            legal_cost, legal_arcs = legal.route_edges(s, t)
            assert not forbidden & set(
                zip(legal_arcs[:-1].tolist(), legal_arcs[1:].tolist(), strict=True)
            )
            longer.append(legal_cost / cost - 1 if cost else 0.0)
        extra = np.array(longer)
        sources = np.array([s for s, _ in trips], dtype=np.uint32)
        targets = np.array([t for _, t in trips], dtype=np.uint32)
        timings = {}
        for graph, key in ((free, "ignored"), (legal, "obeyed")):
            _, ns = graph._native_query().time_distances(
                sources, graph.target_nodes(targets).astype(np.uint32)
            )
            timings[key] = float(np.median(np.asarray(ns))) / 1e3
        out[name] = {
            "trips": len(trips),
            "with_a_forbidden_turn_when_ignored": illegal / len(trips),
            "longer_when_obeyed_share": float((extra > 1e-12).mean()),
            "extra_cost_mean_pct": float(100 * extra.mean()),
            "extra_cost_p95_pct": float(100 * np.percentile(extra, 95)),
            "extra_cost_max_pct": float(100 * extra.max()),
            "query_p50_us": timings,
        }
    print(json.dumps(out, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
