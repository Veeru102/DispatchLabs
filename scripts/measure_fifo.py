"""How far from FIFO the old traffic rule was, and what the FIFO rule changes.

Old rule: an arc takes the time of the epoch it is entered in. Wherever an arc is faster in
the next epoch than in this one (``T_next < T_this``), a car entering just before the
boundary leaves after one entering just after, by up to ``T_this - T_next``. New rule
(:mod:`dispatch_sim.traffic.td`): speed changes mid-arc, so nobody is overtaken.

Prints JSON; ``docs/corrections.md`` (C10) quotes it. Synthetic (simulated) schedule, no
closures, so the two rules differ only in the arithmetic.
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from dispatch_sim.geo.road import RoadGraph
from dispatch_sim.traffic import synthetic_schedule
from dispatch_sim.travel import TrafficTravelModel


def _old_rule(travel: TrafficTravelModel, arcs: np.ndarray, start: float) -> float:
    at = start
    free = np.asarray(travel.graph.free_flow)
    for arc in arcs.tolist():
        at += int(travel.schedule.traversal(travel.schedule.epoch_at(at), free)[arc]) / 100
    return at


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--city", default="chicago_metro")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--hours", type=float, default=3.0)
    p.add_argument("--start-hour", type=float, default=15.0)
    p.add_argument("--routes", type=int, default=300)
    args = p.parse_args(argv)

    graph = RoadGraph.for_city(args.city, metric="time")
    schedule = synthetic_schedule(
        graph,
        seed=args.seed,
        duration_s=args.hours * 3600,
        start_hour=args.start_hour,
        closures_per_hour=0,
    )
    free = np.asarray(graph.free_flow)
    times = np.stack([schedule.traversal(e, free) for e in range(schedule.epochs)]).astype(np.int64)
    overtake = np.maximum(times[:-1] - times[1:], 0)  # per (boundary, arc), cs
    travel = TrafficTravelModel(graph=graph, schedule=schedule)
    rng = np.random.default_rng(args.seed)
    gaps: list[float] = []
    minutes: list[float] = []
    for _ in range(args.routes):
        s, t = (int(v) for v in rng.integers(0, len(graph), 2))
        _, arcs = travel.plan(s, t)
        start = float(rng.uniform(0, args.hours * 3600 * 0.5))
        new = travel.drive(arcs, start).until
        gaps.append(_old_rule(travel, arcs, start) - new)
        minutes.append((new - start) / 60)
    g = np.abs(np.array(gaps))
    out = {
        "city": args.city,
        "schedule": schedule.label,
        "epochs": schedule.epochs,
        "arcs": len(free),
        "boundary_arc_pairs_not_fifo_share": float((overtake > 0).mean()),
        "arcs_not_fifo_at_some_boundary_share": float((overtake > 0).any(axis=0).mean()),
        "overtake_max_s": float(overtake.max()) / 100,
        "overtake_mean_s_where_positive": float(overtake[overtake > 0].mean()) / 100,
        "routes": args.routes,
        "route_minutes_median": float(np.median(minutes)),
        "old_minus_new_arrival_mean_s": float(np.mean(gaps)),
        "route_arrival_change_mean_s": float(g.mean()),
        "route_arrival_change_p95_s": float(np.percentile(g, 95)),
        "route_arrival_change_max_s": float(g.max()),
    }
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
