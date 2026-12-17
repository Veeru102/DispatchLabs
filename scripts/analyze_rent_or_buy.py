"""Did the adaptive router's fields pay for themselves on a recorded trace?

Replays a trace saved by ``bench_routing.py`` point-to-point on the hierarchy, records how many
nodes each query settles, then runs the same rent-or-buy rule ``RoadGraph(router="ch-adaptive")``
uses and asks, for every field it would buy, how much point-to-point work that field saved
afterwards. A field saving less than its price was a loss in hindsight.

    python scripts/analyze_rent_or_buy.py chicago_metro \\
        runs/routing/native/chicago_metro/trace_hungarian_batch_3000.npz
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from dispatch_sim.benchmark.routing.workloads import Workload
from dispatch_sim.geo.road import RoadGraph
from dispatch_sim.geo.road.graph import RentOrBuy


def main() -> None:
    p = argparse.ArgumentParser(description="Did the adaptive router's fields pay for themselves?")
    p.add_argument("city")
    p.add_argument("trace", type=Path)
    args = p.parse_args()

    workload = Workload.load(args.trace)
    graph = RoadGraph.for_city(args.city, router="ch")
    query = graph._native_query()
    settled = np.empty(len(workload.sources), dtype=np.int64)
    for i, (s, t) in enumerate(
        zip(workload.sources.tolist(), workload.targets.tolist(), strict=True)
    ):
        query.distance(s, t)
        settled[i] = query.settled

    rent = RentOrBuy(len(graph))
    saved: dict[int, int] = {}  # target -> settled nodes its field saved after purchase
    for i, t in enumerate(workload.targets.tolist()):
        if t in saved:
            saved[t] += int(settled[i])
        elif rent.pay(t, int(settled[i])):
            saved[t] = 0
    payoff = np.array(list(saved.values()), dtype=np.int64)

    print(f"{args.trace.name}: {len(settled):,} queries")
    print(f"settled per query: p50 {np.median(settled):,.0f}, mean {settled.mean():,.0f}")
    print(f"field price: {rent.price:,.0f} settled nodes; fields bought: {len(payoff):,}")
    if len(payoff):
        print(
            f"saved per field: p50 {np.median(payoff):,.0f}, mean {payoff.mean():,.0f}; "
            f"bought at a loss: {(payoff < rent.price).mean():.0%}"
        )


if __name__ == "__main__":
    main()
