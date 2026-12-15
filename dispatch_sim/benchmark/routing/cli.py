"""``python scripts/bench_routing.py`` — the routing benchmark: microbenchmarks, simulation
traces and end-to-end runs, written up as ``docs/routing_baseline.md``."""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from dispatch_sim.benchmark.routing.backends import build_backend
from dispatch_sim.benchmark.routing.e2e import measure as measure_e2e
from dispatch_sim.benchmark.routing.measure import environment, prepare, run_workload
from dispatch_sim.benchmark.routing.report import write_report
from dispatch_sim.benchmark.routing.suite import PROFILES, GraphPlan, scenario
from dispatch_sim.benchmark.routing.workloads import (
    Workload,
    dijkstra_rank,
    kind_counts,
    random_pairs,
    record_trace,
    reference_distances,
)
from dispatch_sim.geo.road import DATA_DIR, RoadGraph


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="bench-routing", description=__doc__)
    p.add_argument("--profile", choices=sorted(PROFILES), default="full")
    p.add_argument("--graphs", nargs="*", help="only these graphs (default: the profile's)")
    p.add_argument("--data-dir", type=Path, default=DATA_DIR)
    p.add_argument("--out", type=Path, default=Path("runs/routing"), help="raw results dir")
    p.add_argument("--docs", type=Path, default=Path("docs/routing_baseline.md"))
    p.add_argument("--no-e2e", action="store_true", help="skip end-to-end simulation runs")
    p.add_argument("--quiet", action="store_true")
    return p


def _rss_bytes() -> int:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(peak if sys.platform == "darwin" else peak * 1024)


def _graph_record(graph: RoadGraph, path: Path, load_seconds: float) -> dict[str, Any]:
    csr = graph._csr
    build_stats = path.with_suffix("").with_suffix(".buildstats.json")
    return {
        "graph": graph.city,
        "junctions": len(graph),
        "edges": graph.edge_count,
        "artifact_mb": path.stat().st_size / 1e6,
        "load_seconds": load_seconds,
        "csr_mb": (csr.data.nbytes + csr.indices.nbytes + csr.indptr.nbytes) / 1e6,
        "build": json.loads(build_stats.read_text()) if build_stats.exists() else None,
    }


def run_graph(plan: GraphPlan, data_dir: Path, out: Path, *, e2e: bool, log: Any) -> dict[str, Any]:
    path = data_dir / f"{plan.graph}.roadgraph.npz"
    started = time.perf_counter()
    graph = RoadGraph(path)
    record = _graph_record(graph, path, time.perf_counter() - started)
    log(f"[{plan.graph}] {len(graph):,} junctions, {graph.edge_count:,} edges")

    workloads: list[Workload] = [
        random_pairs(graph, plan.random_pairs, seed=1),
        dijkstra_rank(graph, plan.rank_sources, seed=2),
    ]
    traces: list[Workload] = []
    for spec in plan.traces:
        started = time.perf_counter()
        trace = record_trace(scenario(plan.graph, spec), graph)
        trace.meta["record_seconds"] = time.perf_counter() - started
        trace.save(out / plan.graph / f"{trace.name.replace(':', '_')}.npz")
        traces.append(trace)
        log(f"[{plan.graph}] recorded {trace.name}: {len(trace):,} queries")

    measurements: list[dict[str, Any]] = []
    workload_info: list[dict[str, Any]] = []
    rank_latency: dict[str, dict[int, float]] = {}
    for workload in [*workloads, *traces]:
        is_trace = workload.kinds is not None
        started = time.perf_counter()
        reference = reference_distances(graph, workload.sources, workload.targets)
        workload_info.append(
            {
                "name": workload.name,
                "description": workload.description,
                "queries": len(workload),
                "distinct_sources": len(np.unique(workload.sources)),
                "distinct_targets": len(np.unique(workload.targets)),
                "median_distance_m": float(np.median(reference[reference > 0]) / 100)
                if (reference > 0).any()
                else 0.0,
                "kinds": kind_counts(workload),
                "reference_seconds": time.perf_counter() - started,
                "meta": workload.meta,
            }
        )
        if (reference < 0).any():
            raise RuntimeError(f"{workload.name}: unreachable pairs in a strongly connected graph")
        names = plan.trace_backends if is_trace else ("null", *plan.synthetic_backends)
        for name in names:
            backend = build_backend(name, graph)
            prep_s, prep_peak = prepare(backend)
            measurement, latency = run_workload(
                backend, workload, reference, prepare_seconds=prep_s, prepare_peak_bytes=prep_peak
            )
            measurements.append({"graph": plan.graph, **measurement.to_dict()})
            log(
                f"[{plan.graph}] {workload.name:<28} {name:<18} "
                f"p50 {measurement.latency.p50_us:9.1f}us  "
                f"p99 {measurement.latency.p99_us:9.1f}us  "
                f"mismatches {measurement.mismatches}"
            )
            if measurement.mismatches:
                raise RuntimeError(f"{name} disagrees with the reference on {workload.name}")
            if workload.rank_log2 is not None and name != "null":
                rank_latency[name] = {
                    int(r): float(np.median(latency[workload.rank_log2 == r]) / 1e3)
                    for r in np.unique(workload.rank_log2)
                }

    end_to_end: list[dict[str, Any]] = []
    if e2e and plan.e2e_spec is not None:
        for strategy, dashers in plan.e2e:
            config = scenario(plan.graph, plan.e2e_spec, strategy=strategy, dashers=dashers)
            result = measure_e2e(config, graph, repeats=plan.e2e_repeats)
            end_to_end.append(result.to_dict())
            log(
                f"[{plan.graph}] e2e {strategy:<16} {dashers:>5} dashers: "
                f"{result.wall_seconds:7.2f}s, routing {result.routing_share:.0%}"
            )

    return {
        **record,
        "notes": list(plan.notes),
        "workloads": workload_info,
        "measurements": measurements,
        "rank_latency_us": rank_latency,
        "end_to_end": end_to_end,
        "peak_rss_mb": _rss_bytes() / 1e6,
    }


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    def log(message: str) -> None:
        if not args.quiet:
            print(message, flush=True)

    plans = PROFILES[args.profile]
    if args.graphs:
        plans = tuple(p for p in plans if p.graph in args.graphs)
    available = set(RoadGraph.available(args.data_dir))
    results: dict[str, Any] = {
        "profile": args.profile,
        "generated": time.strftime("%Y-%m-%d"),
        "environment": environment(),
        "graphs": [],
        "skipped": [],
    }
    started = time.perf_counter()
    for plan in plans:
        if plan.graph not in available:
            results["skipped"].append(plan.graph)
            log(
                f"[{plan.graph}] not built; skipping "
                f"(python scripts/build_road_graph.py --city {plan.graph})"
            )
            continue
        results["graphs"].append(
            run_graph(plan, args.data_dir, args.out, e2e=not args.no_e2e, log=log)
        )
    results["seconds"] = time.perf_counter() - started

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results.json").write_text(json.dumps(results, indent=2))
    write_report(results, args.docs)
    log(f"wrote {args.docs} and {args.out / 'results.json'} in {results['seconds']:.0f}s")
    return 0
