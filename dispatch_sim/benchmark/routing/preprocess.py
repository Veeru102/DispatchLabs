"""Preprocessing cost, measured in a process of its own.

Peak memory can only be read as a process's high-water mark, and the benchmark process has
long since loaded graphs and filled caches, so each build runs in a fresh interpreter that
loads the graph, records its peak resident set, builds, and records it again. The difference
is what the build itself needed on top of the graph.

The graph built on is the one the router routes on: with turn restrictions, the expanded
graph, and the hierarchy is saved where the router looks for it.

``python -m dispatch_sim.benchmark.routing.preprocess --graph data/x.roadgraph.npz`` prints one
JSON object; :func:`measure` runs that and parses it.
"""

from __future__ import annotations

import argparse
import json
import resource
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from dispatch_sim.geo.road import RoadGraph, native


def _peak_rss() -> int:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(peak if sys.platform == "darwin" else peak * 1024)


def run(graph_path: Path, engine: str, witness_limit: int, save: bool) -> dict[str, Any]:
    road = RoadGraph(graph_path, router="scipy")
    graph = road.native_graph()
    baseline = _peak_rss()
    started = time.perf_counter()
    if engine == "ch":
        ch = native.module().ContractionHierarchy.build(graph, witness_settle_limit=witness_limit)
        seconds = time.perf_counter() - started
        peak = _peak_rss()
        record: dict[str, Any] = {**ch.stats, "memory_bytes": ch.memory_bytes}
        if save:
            out = road.hierarchy_cache_path()
            ch.save(str(out))
            record["file_bytes"] = out.stat().st_size
    elif engine == "routingkit-ch":
        from dispatch_native._routingkit import RoutingKitCH

        rk = RoutingKitCH(graph, max_pop_count=witness_limit)
        seconds = time.perf_counter() - started
        peak = _peak_rss()
        record = {"upward_arcs": rk.upward_arcs, "memory_bytes": rk.memory_bytes}
    else:
        raise ValueError(f"unknown engine {engine!r}")
    return {
        "engine": engine,
        "witness_limit": witness_limit,
        "seconds": seconds,
        "baseline_rss_bytes": baseline,
        "peak_rss_bytes": peak,
        "build_rss_bytes": max(0, peak - baseline),
        **record,
    }


def measure(
    graph_path: Path,
    engine: str,
    *,
    witness_limit: int = native.DEFAULT_WITNESS_LIMIT,
    save: bool = False,
) -> dict[str, Any]:
    command = [
        sys.executable,
        "-m",
        __name__,
        "--graph",
        str(graph_path),
        "--engine",
        engine,
        "--witness-limit",
        str(witness_limit),
    ]
    if save:
        command.append("--save")
    done = subprocess.run(command, capture_output=True, text=True, check=True)
    result: dict[str, Any] = json.loads(done.stdout.strip().splitlines()[-1])
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph", type=Path, required=True)
    parser.add_argument("--engine", choices=("ch", "routingkit-ch"), default="ch")
    parser.add_argument("--witness-limit", type=int, default=native.DEFAULT_WITNESS_LIMIT)
    parser.add_argument("--save", action="store_true", help="write the hierarchy next to the graph")
    args = parser.parse_args(argv)
    print(json.dumps(run(args.graph, args.engine, args.witness_limit, args.save)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
