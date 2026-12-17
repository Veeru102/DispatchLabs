"""Show that querying a customizable hierarchy while it is re-customized gives wrong answers.

Corrections C11. Before Phase 5 the native bindings released the GIL around both queries and
customization, and a query read the very arrays a customization was rewriting, with nothing
in between. This script queries from several threads while one thread switches the metric
between weights w and exactly 2w. A correct answer is then d or 2d for that pair, never
anything else; any other value is a query that read half of one metric and half of the other.

    python scripts/reproduce_cch_race.py --city chicago_metro --seconds 10

Run it against a build from before the fix to see torn answers; after the fix the old API
is still unsynchronized by design (one CustomizableCH is single-writer, single-reader), and
the script is how corrections.md's numbers were measured. The fixed path is
``dispatch_native.RoutingService``.
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dispatch_sim.geo.road import RoadGraph, native


def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--city", default="chicago_metro")
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--readers", type=int, default=4)
    parser.add_argument("--queries", type=int, default=2_000)
    parser.add_argument(
        "--no-writer", action="store_true", help="control: readers only, which must agree"
    )
    args = parser.parse_args()

    dn = native.module()
    graph = RoadGraph(Path("data") / f"{args.city}.roadgraph.npz", router="scipy")
    weights = np.asarray(graph.routing_weights, dtype=np.uint32)
    cch = graph.customizable_hierarchy(weights)
    rng = np.random.default_rng(1)
    sources = rng.integers(0, len(graph), args.queries).astype(np.uint32)
    targets = graph.target_nodes(rng.integers(0, len(graph), args.queries)).astype(np.uint32)
    expected = np.asarray(dn.CHQuery(cch.hierarchy).time_distances(sources, targets)[0])
    doubled = weights.astype(np.uint64) * 2
    assert doubled.max() < 2**32 - 1

    stop = threading.Event()
    counts = {"queries": 0, "torn": 0, "customizations": 0}
    lock = threading.Lock()

    def reader() -> None:
        query = dn.CHQuery(cch.hierarchy)  # one query object per thread, as documented
        while not stop.is_set():
            got = np.asarray(query.time_distances(sources, targets)[0])
            torn = int(np.count_nonzero((got != expected) & (got != 2 * expected)))
            with lock:
                counts["queries"] += len(got)
                counts["torn"] += torn

    def writer() -> None:
        metrics = [doubled.astype(np.uint32), weights]
        i = 0
        while not stop.is_set():
            cch.customize(metrics[i % 2])
            i += 1
        counts["customizations"] = i

    threads = [threading.Thread(target=reader) for _ in range(args.readers)]
    if not args.no_writer:
        threads.append(threading.Thread(target=writer))
    for t in threads:
        t.start()
    time.sleep(args.seconds)
    stop.set()
    for t in threads:
        t.join()
    share = counts["torn"] / max(1, counts["queries"])
    print(
        f"{args.city}: {counts['queries']:,} answers during {counts['customizations']:,} "
        f"customizations, {counts['torn']:,} neither d nor 2d ({share:.2%})"
    )
    return 1 if counts["torn"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
