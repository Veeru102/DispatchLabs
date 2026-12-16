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

from dispatch_sim.benchmark.routing import preprocess
from dispatch_sim.benchmark.routing.backends import backend_available, build_backend
from dispatch_sim.benchmark.routing.e2e import measure as measure_e2e
from dispatch_sim.benchmark.routing.measure import environment, prepare, run_repeated
from dispatch_sim.benchmark.routing.report import write_report
from dispatch_sim.benchmark.routing.suite import PROFILE_DOCS, PROFILES, GraphPlan, scenario
from dispatch_sim.benchmark.routing.tables import measure_tables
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
    p.add_argument("--out", type=Path, help="raw results dir (default: runs/routing/<profile>)")
    p.add_argument("--docs", type=Path, help="report path (default: the profile's)")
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


def _witness_sweep(graph: RoadGraph, limits: tuple[int, ...], log: Any) -> list[dict[str, Any]]:
    """Build at each witness limit and query 2,000 random pairs: the preprocessing trade-off."""
    from dispatch_sim.geo.road import native

    dn = native.module()
    ng = native.native_graph(graph._csr.indptr, graph._csr.indices, graph._weight_cm)
    rng = np.random.default_rng(7)
    s = rng.integers(0, len(graph), 2000).astype(np.uint32)
    t = rng.integers(0, len(graph), 2000).astype(np.uint32)
    rows: list[dict[str, Any]] = []
    answers: np.ndarray | None = None
    for limit in limits:
        ch = dn.ContractionHierarchy.build(ng, witness_settle_limit=limit)
        query = dn.CHQuery(ch)
        passes = [query.time_distances(s, t) for _ in range(3)]
        dist = np.asarray(passes[0][0])
        if answers is None:
            answers = dist
        elif not np.array_equal(answers, dist):
            raise RuntimeError(f"witness limit {limit} changed an answer")
        ns = np.min([np.asarray(p[1]) for p in passes], axis=0)
        rows.append(
            {
                **ch.stats,
                "memory_bytes": ch.memory_bytes,
                "p50_us": float(np.median(ns) / 1e3),
                "p99_us": float(np.percentile(ns, 99) / 1e3),
            }
        )
        log(
            f"[{graph.city}] witness limit {limit:>5}: build {ch.stats['seconds']:.1f}s, "
            f"p50 {rows[-1]['p50_us']:.1f}us"
        )
    return rows


def run_graph(plan: GraphPlan, data_dir: Path, out: Path, *, e2e: bool, log: Any) -> dict[str, Any]:
    path = data_dir / f"{plan.graph}.roadgraph.npz"
    started = time.perf_counter()
    graph = RoadGraph(path, router="scipy")
    record = _graph_record(graph, path, time.perf_counter() - started)
    log(f"[{plan.graph}] {len(graph):,} junctions, {graph.edge_count:,} edges")

    # Preprocessing first, each engine in a fresh process; ours saves its hierarchy, which
    # every later "ch" backend loads instead of rebuilding.
    preprocessing: list[dict[str, Any]] = []
    for engine in plan.preprocess:
        if not backend_available(engine):
            log(f"[{plan.graph}] {engine} not available; preprocessing skipped")
            continue
        built = preprocess.measure(path, engine, save=engine == "ch")
        preprocessing.append(built)
        log(
            f"[{plan.graph}] preprocess {engine}: {built['seconds']:.1f}s, "
            f"+{built['build_rss_bytes'] / 1e6:,.0f} MB"
        )
    sweep = _witness_sweep(graph, plan.witness_sweep, log) if plan.witness_sweep else []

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

    prepared: dict[str, tuple[Any, float, int]] = {}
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
            if not backend_available(name):
                continue
            # Built and prepared once per graph: RoutingKit has no file format we use, and
            # rebuilding it per workload would cost minutes on the larger graphs.
            if name not in prepared:
                backend = build_backend(name, graph)
                prepared[name] = (backend, *prepare(backend))
            backend, prep_s, prep_peak = prepared[name]
            # scipy backends cost a full search per miss; one pass of those is plenty, and
            # three would triple the longest part of the run for no change in the result.
            repeats = 1 if name.startswith("scipy") else plan.repeats
            measurement, latency = run_repeated(
                backend,
                workload,
                reference,
                repeats=repeats,
                prepare_seconds=prep_s,
                prepare_peak_bytes=prep_peak,
                native_timing=plan.native_timing and not is_trace,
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

    tables: list[dict[str, Any]] = []
    if plan.tables and backend_available("ch"):

        def ready(name: str) -> Any:
            if name not in prepared:
                backend = build_backend(name, graph)
                prepared[name] = (backend, *prepare(backend))
            return prepared[name][0]

        ch_backend = ready("ch")
        rk_backend = ready("routingkit-ch") if backend_available("routingkit-ch") else None
        tables = [
            r.to_dict() for r in measure_tables(graph, plan.tables, ch_backend, rk_backend, log=log)
        ]

    end_to_end: list[dict[str, Any]] = []
    if e2e and plan.e2e_spec is not None:
        routed = {"scipy": graph}
        for router in plan.e2e_routers:
            if router != "scipy" and not backend_available("ch"):
                continue
            routed.setdefault(router, RoadGraph(path, router=router))
        for strategy, dashers in plan.e2e:
            config = scenario(plan.graph, plan.e2e_spec, strategy=strategy, dashers=dashers)
            digests = set()
            for router, routed_graph in routed.items():
                result = measure_e2e(config, routed_graph, repeats=plan.e2e_repeats)
                end_to_end.append(result.to_dict())
                digests.add(result.digest)
                log(
                    f"[{plan.graph}] e2e {strategy:<16} {dashers:>5} dashers {router:<12}: "
                    f"{result.wall_seconds:7.2f}s, routing {result.routing_share:.0%}"
                )
            if len(digests) != 1:
                raise RuntimeError(f"routers disagree on {strategy} with {dashers} dashers")

    return {
        **record,
        "notes": list(plan.notes),
        "workloads": workload_info,
        "measurements": measurements,
        "rank_latency_us": rank_latency,
        "end_to_end": end_to_end,
        "preprocessing": preprocessing,
        "witness_sweep": sweep,
        "tables": tables,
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
    docs = args.docs or PROFILE_DOCS[args.profile]
    args.out = args.out or Path("runs/routing") / args.profile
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
    write_report(results, docs)
    log(f"wrote {docs} and {args.out / 'results.json'} in {results['seconds']:.0f}s")
    return 0
